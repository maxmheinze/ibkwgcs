"""Second camera (October games, optional): its 4K fisheye as one fixed, straightened view of the
whole rink, frame by frame on the game video's timeline (frame N = frame N of the game video), with
the game sound. For shot tagging on the second camera (players drawn from their rink positions).
Port of altview.py.

Projection: a flat (rectilinear) view onto a vertical plane parallel to the rink's long side, so
straight lines stay straight; the scale along the back boards is constant (~53 px/m at 6400 wide).
max_tan cuts the stretched front corners. Color grade: the game's alt.grade. Lens + pose per
recording piece from alt_pose, time mapping from alt_sync. Writes alt4k and altview (the view:
project() maps rink meters to its pixels). Game frames the extra camera did not record are black."""
import subprocess

import cv2
import numpy as np

from ..core import ffmpeg


def pose(pc):
    R = cv2.Rodrigues(np.array(pc["rvec"], float))[0]
    t = np.array(pc["tvec"], float)
    return R, t, -R.T @ t          # world -> camera, camera center (world, m)


def plane(P, C):
    """world points (N x 3) -> (x / depth, down / depth); depth along +y (across the rink)"""
    d = np.asarray(P, float) - C
    return d[:, 0] / d[:, 1], -d[:, 2] / d[:, 1]


def project(view, P, piece=0):
    """rink meters (N x 3, z up) -> view pixels (N x 2)"""
    C = np.array(view["pieces"][piece]["C"])
    a, y = plane(P, C)
    W, H = view["size"]
    return np.c_[W / 2 + view["fc"] * (a - view["a0"]), H / 2 + view["fc"] * (y - view["y0"])]


def load(game):
    return game.read_json("altview")


def make_view(cam, W, max_tan=2.1, margin=0.02, rink=(40.0, 20.0)):
    """width W covers the rink (boards) from end to end, at most +-max_tan; the height only what is
    needed: 3.5 m above the back boards down to the front boards"""
    C = pose(cam["pieces"][0])[2]
    L_, W_ = rink
    xs = np.linspace(-0.5, L_ + 0.5, 83)
    a, _ = plane(np.array([[x, y, 0.0] for x in xs for y in (-0.6, W_ + 0.5)]), C)
    _, y_top = plane(np.array([[x, W_ + 0.5, 3.5] for x in xs]), C)
    _, y_bot = plane(np.array([[x, -0.6, 0.0] for x in xs]), C)
    a_lo, a_hi = max(-max_tan, a.min() - margin), min(max_tan, a.max() + margin)
    fc = W / (a_hi - a_lo)
    y_lo, y_hi = y_top.min() - margin, y_bot.max() + margin
    H = int(np.ceil((y_hi - y_lo) * fc / 16)) * 16
    return {"projection": "plane", "size": [W, H], "fc": float(fc), "a0": float((a_lo + a_hi) / 2),
            "y0": float((y_lo + y_hi) / 2)}


def maps(view, cam, pc):
    W, H = view["size"]
    R, t, C = pose(pc)
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    a = view["a0"] + (u - W / 2) / view["fc"]
    y = view["y0"] + (v - H / 2) / view["fc"]
    d = np.stack([a, np.ones_like(a), -y], -1).reshape(-1, 3) @ R.T       # camera coords
    from ..video.altcam import K_of
    K = K_of(cam)
    q, _ = cv2.fisheye.projectPoints(d.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, np.array(cam["k"], float))
    q = q.reshape(H, W, 2).astype(np.float32)
    q[(d[:, 2] <= 1e-6).reshape(H, W)] = -1
    return cv2.convertMaps(q[..., 0], q[..., 1], cv2.CV_16SC2)


def build_view(game, width=6400, max_tan=2.1):
    """the view (size, projection, pieces with camera center and game frames covered)"""
    from ..core.settings import game_fps
    alt = game.read_json("alt_sync")
    cam = game.read_json("alt_pose")
    fps = game_fps(game)
    n_main = ffmpeg.probe(game.path("video"))["frames"]
    from ..core.geometry import dims
    D = dims(game)
    view = make_view(cam, width, max_tan, rink=(D.L, D.W))
    g = (game.settings().get("alt") or {}).get("grade")
    if g:
        view["grade"] = [float(v) for v in g]
    pieces = []
    for pa, pc in zip(alt["pieces"], cam["pieces"]):
        m0 = pa["alt_start"] * pa["scale"] + pa["offset_scaled"]
        m1 = pa["alt_end"] * pa["scale"] + pa["offset_scaled"]
        n0, n1 = max(0, int(np.ceil(m0 * fps + 1))), min(n_main, int(np.floor(m1 * fps - 1)))
        pieces.append({"C": pose(pc)[2].round(4).tolist(), "frames": [n0, n1]})
    view.update(pieces=pieces, fps=fps, frames=n_main,
                note="frame N = frame N of the game video; project(): gcs.render.altview")
    return view


def adopt(game, video, log=print):
    """an already straightened video (old altview.py, same lens / pose / width) for this game:
    linked, its view written"""
    view = build_view(game, ffmpeg.probe(video)["width"])
    if ffmpeg.probe(video)["height"] != view["size"][1]:
        raise ValueError(f"{video}: height {ffmpeg.probe(video)['height']}, the view needs {view['size'][1]}")
    game.link("alt4k", video)
    game.write_json("altview", view)
    log(f"straightened extra camera: {video} (linked)")
    return view


def run(game, width=6400, max_tan=2.1, quality="web", start=0.0, duration=None, dest=None, test_frame=None,
        log=print, **_):
    """the whole game (or start / duration seconds for a test) -> alt4k + altview;
    test_frame: one game frame as a picture (returned), nothing written"""
    from .camera import AltRig
    alt = game.read_json("alt_sync")
    cam = game.read_json("alt_pose")
    rig = AltRig(game)
    main_video = game.path("video")
    src = game.path("alt_video")
    view = build_view(game, width, max_tan)
    fps, n_main, pieces = view["fps"], view["frames"], view["pieces"]
    W, H = view["size"]
    f_from = int(round(start * fps))
    f_to = n_main if duration is None else min(n_main, f_from + int(round(duration * fps)))
    if test_frame is not None:
        f_from, f_to = int(test_frame), int(test_frame) + 1
    f_to = min(f_to, max(pc["frames"][1] for pc in pieces))
    out = dest or game.path("alt4k")
    black = np.zeros((H, W, 3), np.uint8)
    fsz = cam["size"][0] * cam["size"][1] * 3
    w = None if test_frame is not None else ffmpeg.Writer(out, W, H, fps, codec="hevc", quality=quality)
    n = f_from
    try:
        if w:
            w.__enter__()
        for pa, pc, pv in zip(alt["pieces"], cam["pieces"], pieces):
            a0, a1 = max(pv["frames"][0], n), min(pv["frames"][1], f_to)
            if a1 <= a0:
                continue
            while n < a0:          # not recorded: black
                w.write(black)
                n += 1
            m1, m2 = maps(view, cam, pc)
            # second-camera seconds of the first frame, a little earlier; output timestamps = game seconds
            ss = max(0.0, (a0 / fps - pa["offset_scaled"]) / pa["scale"] - 1.0)
            expr = f"(PTS-STARTPTS)*{pa['scale']!r}+{ss * pa['scale'] + pa['offset_scaled']!r}/TB"
            cmd = [ffmpeg.binary("ffmpeg"), "-v", "error", "-nostdin"]
            if ffmpeg.hwaccel():
                cmd += ["-hwaccel", ffmpeg.hwaccel()]
            cmd += ["-ss", f"{ss:.4f}", "-i", str(src), "-map", "0:v:0",
                    "-vf", f"setpts={expr},fps={fps:g}:start_time={a0 / fps!r}", "-fps_mode", "passthrough",
                    "-frames:v", str(a1 - a0), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
            rd = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
            img = None
            try:
                while n < a1:
                    buf = rd.stdout.read(fsz)
                    if len(buf) == fsz:
                        img = np.frombuffer(buf, np.uint8).reshape(cam["size"][1], cam["size"][0], 3)
                    frame = black if img is None else rig.graded(
                        cv2.remap(img, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT))
                    if test_frame is not None:
                        return frame
                    w.write(frame)
                    n += 1
                    if (n - f_from) % 1500 == 0:
                        log(f"  frame {n}/{f_to}")
            finally:
                rd.kill()
                rd.wait()
    finally:
        if w:
            w.__exit__(None, None, None)
    if test_frame is not None:
        return None
    ffmpeg.copy_audio(out, main_video, [(f_from, n)], fps)
    if dest is None and duration is None and not start:
        game.write_json("altview", view)
    log(f"straightened extra camera: {n - f_from} frames, {W}x{H}")
    return view
