"""Low copy (0.5.0): a small copy of the game video for the low data mode, so clips, slow motion,
tactics overlays and the framing of every format (16:9, 9:16, 1:1, 4:5) can be set up on a
computer without the game's videos. It travels with the game folder (low/, about 150 MB).

  low/strip.mp4    the playing strip only: from just below the front boards up to where a 3 m
                   object at the end boards would reach; outside the rink (with a margin) the
                   pixels are replaced by the still, so they cost nothing. 12.5 fps, 2/3 of the
                   size of a 4K game video (1440p), AV1 crf 35 (decided 2026-12-23: the ball
                   stays sharp; crf 50+ smears it)
  low/still.avif   one picture of the whole game video, for the proportions around the strip
  low/lowcopy.json the geometry: strip rectangle and scale, mask polygon (game-video pixels)

Shown together (still, strip scaled back into its rectangle) they give the game video's own
coordinates, so the editors' framing math works unchanged. Browsers that play AV1 play the strip
itself; for the others the Studio makes a playable HEVC copy in the cache (play_copy, ~300 MB).
"""
import json
import os
import re
import subprocess
import threading
from pathlib import Path

import cv2
import numpy as np

from ..core import ffmpeg

FPS = 12.5
CRF = 35
GOP = 360                 # a keyframe about every 30 s (seeking happens in the playable copy)
HIGH_M = 3.0              # the strip's top: a 3 m object at the end boards
MARGIN = 30               # px (4K) around the rink in the mask
BELOW = 15                # px below the front boards
PLAY_GOP = 12             # playable copy: a keyframe about every second for scrubbing
_lock = threading.Lock()
_making = {}              # game dir -> "play" while the playable copy is made


# ---------------------------------------------------------------------------- geometry

def _rink(game):
    key = "rink_precise" if game.exists("rink_precise") else "rink"
    r = game.read_json(key)
    return np.array(r["H_m_to_px"], float), key


def _size(game):
    """(L, W) m of the rink file in use"""
    key = "rink_precise" if game.exists("rink_precise") else "rink"
    return tuple(float(v) for v in (game.read_json(key).get("rink_size_m") or (40.0, 20.0)))


def _to_px(H, xm, ym):
    p = H @ np.array([xm, ym, 1.0])
    return p[:2] / p[2]


def height_scale(game, H):
    """px per meter of height at a floor point (game-video px): from the players' box heights
    (median box / 1.7 m, fitted as a plane over the foot position); without tracks: the floor's
    own scale along the rink length there"""
    if game.exists("tracks"):
        try:
            import pandas as pd
            t = pd.read_csv(game.path("tracks"), usecols=["x1", "y1", "x2", "y2", "conf", "x_m", "y_m"],
                            nrows=400_000)
            Lr, Wr = _size(game)
            t = t[(t.conf > 0.5) & t.x_m.between(0.5, Lr - 0.5) & t.y_m.between(0.5, Wr - 0.5)]
            if len(t) > 2000:
                t = t.assign(bx=(t.x_m // 5).astype(int), by=(t.y_m // 4).astype(int),
                             h=t.y2 - t.y1, u=(t.x1 + t.x2) / 2, v=t.y2)
                b = t.groupby(["bx", "by"]).agg(h=("h", "median"), u=("u", "median"), v=("v", "median"),
                                                n=("h", "size"))
                b = b[b.n >= 30]
                if len(b) >= 6:
                    A = np.c_[np.ones(len(b)), b.u, b.v]
                    coef, *_ = np.linalg.lstsq(A, b.h / 1.7, rcond=None)
                    return lambda p: float(max(5.0, coef[0] + coef[1] * p[0] + coef[2] * p[1])), "players"
        except Exception:      # noqa: BLE001 (any trouble: the floor scale below)
            pass

    def floor(p):
        m = game_px_to_m(H, p)
        a, b = _to_px(H, m[0] - 0.5, m[1]), _to_px(H, m[0] + 0.5, m[1])
        return float(np.hypot(*(b - a)))
    return floor, "floor"


def game_px_to_m(H, p):
    q = np.linalg.inv(H) @ np.array([p[0], p[1], 1.0])
    return q[:2] / q[2]


def geometry(game):
    """strip rectangle, output size and mask polygon (game-video px) from the rink calibration"""
    info = game.probe("video")
    W, Hh = info["width"], info["height"]
    H, src = _rink(game)
    s, how = height_scale(game, H)
    Lr, Wr = _size(game)
    k = W / 3840.0                              # margins are given for 4K
    mg, below = MARGIN * k, BELOW * k
    from ..core.settings import main_camera
    if main_camera(game)["place"] == "behind":
        # camera behind a goal: the rink outline at the floor and raised by HIGH_M, its hull, a margin
        ring = [(x, y) for x in np.linspace(0, Lr, 9) for y in (0.0, Wr)] + \
               [(x, y) for y in np.linspace(0, Wr, 5) for x in (0.0, Lr)]
        pts = []
        for x, y in ring:
            q = _to_px(H, x, y)
            pts += [(q[0], q[1] + below), (q[0], q[1] - HIGH_M * s(q) - 10 * k)]
        hull = cv2.convexHull(np.array(pts, np.float32)).reshape(-1, 2)
        c = hull.mean(0)
        poly = [tuple(c + (p_ - c) * (1 + mg / max(1.0, float(np.hypot(*(p_ - c)))))) for p_ in hull]
    else:
        bl, bm, br = (_to_px(H, x, Wr) for x in (0, Lr / 2, Lr))
        fl, fm, fr = (_to_px(H, x, 0) for x in (0, Lr / 2, Lr))
        up = lambda p: p[1] - HIGH_M * s(p) - 10 * k
        poly = [(bl[0] - mg, up(bl)), (bm[0], up(bm)), (br[0] + mg, up(br)),
                (fr[0] + mg, fr[1] - HIGH_M * s(fr)), (fr[0] + mg, fr[1] + below),
                (fm[0], fm[1] + below), (fl[0] - mg, fl[1] + below), (fl[0] - mg, fl[1] - HIGH_M * s(fl))]
    poly = [(float(np.clip(x, 0, W - 1)), float(np.clip(y, 0, Hh - 1))) for x, y in poly]
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    x0, x1 = int(np.floor(min(xs))) // 2 * 2, min(W, int(np.ceil(max(xs))) + 1) // 2 * 2
    y0, y1 = int(np.floor(min(ys))) // 2 * 2, min(Hh, int(np.ceil(max(ys))) + 1) // 2 * 2
    scale = min(1.0, 1440.0 / Hh)               # 1440p-equivalent: 2/3 of 4K, full size below that
    ow, oh = int(round((x1 - x0) * scale / 2)) * 2, int(round((y1 - y0) * scale / 2)) * 2
    return {"video": [W, Hh], "rect": [x0, y0, x1 - x0, y1 - y0], "size": [ow, oh], "fps": FPS, "crf": CRF,
            "poly": [[round(x, 1), round(y, 1)] for x, y in poly], "rink": src, "heights": how}


# ---------------------------------------------------------------------------- making it

def _still_time(game):
    """the middle of the first period (people on the rink, the hall lit as during play)"""
    try:
        p0 = game.read_json("periods")["periods"][0]
        return (p0["start_frame"] + p0["end_frame"]) / 2 / game.probe("video")["fps"]
    except Exception:      # noqa: BLE001
        return game.probe("video")["duration"] / 2


def _encode_still(img_path, out):
    """AVIF (aom, else SVT), JPEG as the last resort; returns the file written"""
    enc = ffmpeg.encoders()
    for name, opts in (("libaom-av1", ["-crf", "40", "-cpu-used", "6", "-still-picture", "1"]),
                       ("libsvtav1", ["-crf", "40", "-preset", "8"])):
        if name in enc:
            try:
                ffmpeg.run(["-i", str(img_path), "-frames:v", "1", "-c:v", name] + opts + ["-pix_fmt", "yuv420p",
                                                                                         str(out)])
                return out
            except subprocess.CalledProcessError:
                continue
    jpg = out.with_suffix(".jpg")
    ffmpeg.run(["-i", str(img_path), "-frames:v", "1", "-q:v", "4", str(jpg)])
    return jpg


def _run_progress(args, total_s, log):
    cmd = [ffmpeg.binary("ffmpeg"), "-hide_banner", "-nostdin", "-y", "-v", "error", "-progress", "pipe:1"] + args
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    last = -1
    for ln in p.stdout:
        m = re.match(r"out_time_us=(\d+)", ln)
        if m and total_s:
            pc = int(int(m.group(1)) / 1e6 / total_s * 100)
            if pc // 10 > last:
                last = pc // 10
                log(f"  {min(pc, 100)} %")
    err = p.stderr.read()
    if p.wait():
        raise RuntimeError(f"ffmpeg failed: {err.strip()[-400:]}")


def make(game, log=print, test=None, **_):
    """the low copy of this game (step lowcopy). test: (start s, length s) for a short try"""
    if "libsvtav1" not in ffmpeg.encoders():
        raise RuntimeError("this ffmpeg has no AV1 encoder (libsvtav1): install the Studio's ffmpeg")
    g = geometry(game)
    x0, y0, w, h = g["rect"]
    out_dir = game.path("lowcopy").parent
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"strip {w}x{h} at ({x0}, {y0}) -> {g['size'][0]}x{g['size'][1]}, {FPS:g} fps, AV1 crf {CRF} "
        f"(heights from the {g['heights']}, rink from {g['rink']})")
    tmpd = game.cache("lowcopy_work")
    full = tmpd / "still.png"
    img = ffmpeg.frame(game.path("video"), int(_still_time(game) * game.probe("video")["fps"]))
    cv2.imwrite(str(full), img)
    still = _encode_still(full, out_dir / "still.avif")
    hole = np.zeros((h, w, 4), np.uint8)               # the still outside the rink, transparent inside
    hole[:, :, :3] = img[y0:y0 + h, x0:x0 + w]
    alpha = np.full((h, w), 255, np.uint8)
    pts = np.round(np.array(g["poly"]) - [x0, y0]).astype(np.int32)
    cv2.fillPoly(alpha, [pts], 0)
    hole[:, :, 3] = alpha
    cv2.imwrite(str(tmpd / "hole.png"), hole)
    fc = (f"[0:v]crop={w}:{h}:{x0}:{y0}[s];[s][1:v]overlay=0:0[m];"
          f"[m]fps={FPS:g},scale={g['size'][0]}:{g['size'][1]}:flags=lanczos,format=yuv420p[o]")
    out = game.path("lowcopy")
    tmp = out.with_name(out.stem + ".part" + out.suffix)
    hw = ffmpeg.hwaccel()
    pre = (["-hwaccel", hw] if hw else []) + (["-ss", f"{test[0]:.2f}", "-t", f"{test[1]:.2f}"] if test else [])
    total = test[1] if test else game.probe("video")["duration"]
    _run_progress(pre + ["-i", str(game.path("video")), "-i", str(tmpd / "hole.png"), "-an",
                         "-filter_complex", fc, "-map", "[o]", "-c:v", "libsvtav1", "-preset", "6",
                         "-crf", str(CRF), "-g", str(GOP), "-movflags", "+faststart", str(tmp)], total, log)
    os.replace(tmp, out)
    g["still"] = still.name
    g["test"] = list(test) if test else None
    game.path("lowcopy_geom").write_text(json.dumps(g, indent=1), encoding="utf-8")
    for f in (full, tmpd / "hole.png"):
        f.unlink(missing_ok=True)
    for k in ("lowcopy_play", "lowcopy_still_jpg"):     # made again from the new copy when needed
        if game.exists(k):
            game.path(k).unlink()
    log(f"low copy: {out.stat().st_size / 1e6:.0f} MB + still {still.stat().st_size / 1e3:.0f} KB -> {out_dir}")


# ---------------------------------------------------------------------------- playing it

def info(game):
    """what the editors need: geometry, whether the playable copy is ready / being made"""
    if not (game.exists("lowcopy") and game.exists("lowcopy_geom")):
        return None
    g = game.read_json("lowcopy_geom")
    return {**g, "ready": game.exists("lowcopy_play") and game.exists("lowcopy_still_jpg"),
            "still_ready": game.exists("lowcopy_still_jpg"),
            "making": str(game.dir) in _making, "error": _making.get("err:" + str(game.dir))}


def play_copy(game, log=print, still_only=False):
    """the still as JPEG and (not still_only) the strip as HEVC for browsers without AV1, in the
    cache (libx265 crf 31: SSIM 0.98 against the low copy; videotoolbox / H.264 as fallbacks)"""
    key = str(game.dir)
    with _lock:
        if key in _making:
            return
        _making[key] = "play"
        _making.pop("err:" + key, None)
    try:
        g = game.read_json("lowcopy_geom")
        jpg = game.path("lowcopy_still_jpg")
        jpg.parent.mkdir(parents=True, exist_ok=True)
        if not jpg.exists():
            ffmpeg.run(["-i", str(game.path("lowcopy").parent / g.get("still", "still.avif")), "-frames:v", "1",
                        "-q:v", "3", str(jpg)])
        out = game.path("lowcopy_play")
        if not out.exists() and not still_only:
            tmp = out.with_name(out.stem + ".part" + out.suffix)
            enc = ffmpeg.encoders()
            if "libx265" in enc:
                v = ["-c:v", "libx265", "-preset", "fast", "-crf", "31", "-tag:v", "hvc1",
                     "-x265-params", f"keyint={PLAY_GOP}:min-keyint={PLAY_GOP}:log-level=error"]
            elif "hevc_videotoolbox" in enc:
                v = ["-c:v", "hevc_videotoolbox", "-q:v", "58", "-tag:v", "hvc1", "-g", str(PLAY_GOP)]
            else:
                v = ffmpeg.encode_args("h264", "web") + ["-g", str(PLAY_GOP)]
            ffmpeg.run(["-i", str(game.path("lowcopy")), "-an"] + v + ["-pix_fmt", "yuv420p", "-movflags", "+faststart",
                                                                      str(tmp)])
            os.replace(tmp, out)
        log("low copy ready to play")
    except Exception as e:      # noqa: BLE001
        _making["err:" + key] = str(e)[-300:]
    finally:
        _making.pop(key, None)


def play_copy_bg(game, still_only=False):
    threading.Thread(target=play_copy, args=(game,), kwargs={"still_only": still_only}, daemon=True).start()
