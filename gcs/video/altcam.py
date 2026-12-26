"""Second camera of a game (as for the October games; optional, never a default). Ports of
altcam_sync.py, altcam_detect.py and altcam_fit.py; the pose refinement from the rink markings
(altcam_calibrate.py) is a GUI tool (gcs/ui/tools_more.py, fit_markings below).

  alt_merge   the extra camera's clips (settings alt.sources, in recording order) joined
              without re-encoding -> alt_video
  alt_sync    time mapping per recording piece from the sound (clips without a gap between them
              form one piece: one continuous recording, one camera pose) -> alt_sync
  alt_detect  people on sample frames of the second camera (YOLO), drawn from the running clock
              at frames with player positions -> alt_samples
  alt_fit     fisheye lens (shared) + pose per piece from the players' known rink positions, and
              the time mapping refined (clock drift, sub-second offset) -> alt_pose, alt_sync;
              check pictures (rink lines + players over one frame per piece) -> alt_check

The time mapping: game-video seconds = second-camera seconds * scale + offset_scaled, per piece."""
import json
import os
import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..core import ffmpeg

RATE = 4000
LENS0 = [1500.0, 0.155, 0.137, -0.094, 0.004]     # start: the Action 6 profile


def camera_model(path):
    """(brand, model) of the camera that recorded a file, from its metadata (encoder tag
    "DJI OsmoAction4", GoPro firmware / handler names, make / model tags); (None, None) if unknown.
    Borrowed cameras' owners may not know the model (#40)."""
    import json as _json
    import subprocess
    try:
        out = subprocess.run([ffmpeg.binary("ffprobe"), "-v", "error", "-show_entries",
                              "format_tags:stream_tags", "-of", "json", str(path)],
                             capture_output=True, text=True, timeout=30).stdout
        d = _json.loads(out or "{}")
    except (OSError, ValueError, subprocess.SubprocessError):
        return None, None
    tags = dict((d.get("format") or {}).get("tags") or {})
    for st in d.get("streams") or []:
        for k, v in (st.get("tags") or {}).items():
            tags.setdefault(k, v)
    low = {k.lower(): str(v) for k, v in tags.items()}
    text = " ".join(low.values())
    import re as _re
    m = _re.search(r"DJI\s*(Osmo\s*Action\s*\d+(?:\s*Pro)?|OsmoAction\s*\d+(?:\s*Pro)?|Osmo\s*Pocket\s*\d*)", text, _re.I)
    if m:
        name = _re.sub(r"(?i)osmo\s*action", "Osmo Action ", m.group(1))
        return "DJI", _re.sub(r"\s+", " ", name).strip()
    fw = low.get("firmware", "")
    gp = {"H19": "HERO8", "HD7": "HERO7", "H20": "HERO9", "H21": "HERO10", "H22": "HERO11", "H23": "HERO12",
          "H24": "HERO13", "HD6": "HERO6", "HD5": "HERO5"}
    if fw[:3] in gp or "gopro" in text.lower():
        return "GoPro", gp.get(fw[:3])
    if low.get("make") or low.get("com.apple.quicktime.make"):
        return low.get("make") or low.get("com.apple.quicktime.make"), low.get("model") or low.get("com.apple.quicktime.model")
    return None, None


def start_lens(game):
    """start lens (f, k1-k4 at the second camera's size): the chosen profile (Game settings >
    Second camera > lens) or one matching the file's camera model, else the Action 6 start"""
    from . import lens as L
    st = game.settings().get("alt") or {}
    info = ffmpeg.probe(game.path("alt_video"))
    pid = st.get("lens")
    prof = None
    if pid:
        try:
            prof = L.get(pid, game.config)
        except L.LensError:
            prof = None
    if prof is None:
        brand, model = camera_model(game.path("alt_video"))
        if model:
            cands = [p for p in L.profiles(game.config) if p.get("brand", "").lower() == (brand or "").lower()
                     and p.get("model", "").lower() == model.lower()]
            if cands:
                ar = info["width"] / info["height"]
                prof = min(cands, key=lambda p: abs(p["w"] / p["h"] - ar) + (0 if "wide" in str(p.get("lens", "")).lower() else 0.5))
    if prof is None:
        return list(LENS0)
    K, D = L.model(prof, info["width"], info["height"])
    return [float(K[0, 0]), *[float(v) for v in np.ravel(D)[:4]]]


def sources(game):
    files = [str(f) for f in ((game.settings().get("alt") or {}).get("sources") or [])]
    if not files:
        raise ValueError("choose the extra camera's files first (Game settings › Extra cameras)")
    return files


# ---------------------------------------------------------------- merge
def merge(game, log=print, **_):
    files = sources(game)
    out = game.path("alt_video")
    out.parent.mkdir(parents=True, exist_ok=True)
    if len(files) == 1:
        game.link("alt_video", files[0])
        log(f"extra camera: {files[0]} (linked, not copied)")
        return
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as fh:
        for f in files:
            fh.write("file '" + str(Path(f).resolve()).replace("'", "'\\''") + "'\n")
        lst = fh.name
    try:
        tmp = out.with_name(out.stem + ".part" + out.suffix)
        ffmpeg.run(["-f", "concat", "-safe", "0", "-i", lst, "-map", "0:v:0", "-map", "0:a:0?", "-c", "copy",
                    "-movflags", "+faststart", str(tmp)])
        os.replace(tmp, out)
    finally:
        os.remove(lst)
    log(f"merged {len(files)} extra-camera files -> {out}")


# ---------------------------------------------------------------- sync (sound)
def probe_clip(path):
    """(duration s, creation time (epoch s) or None, encoder)"""
    import subprocess
    out = subprocess.run([ffmpeg.binary("ffprobe"), "-v", "error", "-show_entries",
                          "format=duration:format_tags=creation_time,encoder", "-of", "json", str(path)],
                         capture_output=True, text=True).stdout
    f = json.loads(out)["format"]
    tags = f.get("tags", {})
    ct = tags.get("creation_time")
    t = datetime.fromisoformat(ct.replace("Z", "+00:00")).timestamp() if ct else None
    return float(f["duration"]), t, tags.get("encoder", "")


def envelope(path):
    """log sound energy per 10 ms, standardised"""
    import subprocess
    raw = subprocess.run([ffmpeg.binary("ffmpeg"), "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1",
                          "-ar", str(RATE), "-f", "f32le", "-"], capture_output=True).stdout
    x = np.frombuffer(raw, np.float32)
    if not len(x):
        raise ValueError(f"{Path(path).name} has no sound: the sync needs the camera sound of both videos")
    n = RATE // 100
    x = x[:len(x) // n * n].reshape(-1, n)
    e = np.log(np.mean(x.astype(np.float64) ** 2, 1) + 1e-9)
    return (e - e.mean()) / e.std()


def sync(game, gap=2.0, log=print, **_):
    from scipy.signal import fftconvolve
    files = sources(game)
    em = envelope(game.path("video"))
    info = [probe_clip(f) for f in files]
    starts = np.r_[0.0, np.cumsum([d for d, _, _ in info])]
    pieces, cur = [], [0]
    for i in range(1, len(info)):
        d0, t0, _ = info[i - 1]
        _, t1, _ = info[i]
        if t0 is not None and t1 is not None and abs(t0 + d0 - t1) <= gap:
            cur.append(i)
        else:
            pieces.append(cur)
            cur = [i]
    pieces.append(cur)
    out = {"source": game.path("alt_video").name, "camera": info[0][2], "files": [Path(f).name for f in files],
           "note": "game-video seconds = second-camera seconds * scale + offset_scaled within each piece "
                   "(sound sync; the fit refines it from the players)", "pieces": []}
    for pc in pieces:
        a, b = starts[pc[0]], starts[pc[-1] + 1]
        best = None
        for i in pc:      # each clip separately; the clearest correlation wins
            ea = envelope(files[i])
            c = fftconvolve(em, ea[::-1], mode="full")
            n = np.convolve(np.ones(len(em)), np.ones(len(ea)), mode="full")
            cn = np.where(n >= 3000, c / np.maximum(n, 1), 0)       # >= 30 s overlap
            k = int(np.argmax(cn))
            off = (k - (len(ea) - 1)) / 100 - starts[i]
            log(f"{Path(files[i]).name}: offset {off:+.2f} s, correlation {cn[k]:.3f}")
            if best is None or cn[k] > best[1]:
                best = (off, cn[k])
        out["pieces"].append({"alt_start": round(a, 3), "alt_end": round(b, 3), "offset": round(best[0], 3),
                              "scale": 1.0, "offset_scaled": round(best[0], 3)})
    game.write_json("alt_sync", out)
    log(f"time mapping: {len(pieces)} recording piece(s)")


# ---------------------------------------------------------------- detect (samples)
def detect(game, per_piece=120, log=print, **_):
    from ..core import hw
    from ..core.settings import game_fps
    from ..track.detect import load_model
    alt = game.read_json("alt_sync")
    mfps = game_fps(game)
    src = game.path("alt_video")
    afps = ffmpeg.fps(src)
    clock = game.read_json("clock")
    run_ = [(q_[0], q_[1]) for q in clock["periods"] for q_ in q["running"]]
    have = set(pd.read_csv(game.path("players"), usecols=["frame"]).frame.unique())
    model = load_model(game)
    dev = hw.device()
    half = hw.half_ok(dev)
    rng = np.random.default_rng(0)
    rows = []
    for pi, pc in enumerate(alt["pieces"]):
        lo = (pc["alt_start"] * pc["scale"] + pc["offset_scaled"]) * mfps
        hi = (pc["alt_end"] * pc["scale"] + pc["offset_scaled"]) * mfps
        cand = [f for a, b in run_ for f in range(max(a, int(lo) + 1), min(b, int(hi) - 1), int(mfps / 2))
                if f in have]
        if not cand:
            log(f"piece {pi}: no running game time with player positions in it; skipped")
            continue
        pick = sorted(rng.choice(cand, size=min(per_piece, len(cand)), replace=False))
        for j, mf in enumerate(pick):
            t = (mf / mfps - pc["offset_scaled"]) / pc["scale"]
            t = round(t * afps) / afps
            try:
                im = ffmpeg.frame(src, int(round(t * afps)))
            except IndexError:
                continue
            r = model.predict(im, imgsz=2560, half=half, device=dev, classes=[0], conf=0.25, verbose=False)[0]
            for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                rows.append((pi, t, x1, y1, x2, y2, float(c)))
            if j % 20 == 0:
                log(f"piece {pi}: {j + 1}/{len(pick)}")
    p = game.path("alt_samples")
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["piece", "alt_t", "x1", "y1", "x2", "y2", "conf"]).to_csv(p, index=False)
    log(f"{len(rows)} people on {len({(r[0], r[1]) for r in rows})} sample frames")


# ---------------------------------------------------------------- fit (lens, poses, time mapping)
def pose_init(C, yaw, pitch):
    """camera at C (m) looking along +y (across the rink), turned by yaw, pitched down"""
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    fwd = np.array([sy * cp, cy * cp, -sp])
    right = np.array([cy, -sy, 0.0])
    R = np.array([right, np.cross(fwd, right), fwd])
    return np.r_[cv2.Rodrigues(R)[0].ravel(), -R @ np.asarray(C, float)]


# start-pose grids per camera role (#40: the first grid only covered a camera at the near boards)
ROLE_GRID = {
    "side_near": dict(x=(14, 20, 26), y=(-2, -5, -9, -14), z=(1.5, 3, 6, 9), yaw=(-10, 0, 10), pitch=(0, 8, 16, 24)),
    "side_far": dict(x=(14, 20, 26), y=(22, 25, 29, 34), z=(1.5, 3, 6, 9), yaw=(170, 180, 190), pitch=(0, 8, 16, 24)),
    "behind_right": dict(x=(41, 42, 43.5, 46), y=(8, 10, 12), z=(0.8, 1.3, 2.0, 3.0), yaw=(-100, -90, -80), pitch=(0, 4, 8, 12)),
    "behind_left": dict(x=(-1, -2, -3.5, -6), y=(8, 10, 12), z=(0.8, 1.3, 2.0, 3.0), yaw=(80, 90, 100), pitch=(0, 4, 8, 12)),
}
def role_grid(role, D=None):
    """the start-pose grid of a role on this rink (the grids above are for 40 x 20 m: moved with the
    rink's ends / sides)"""
    from ..core.geometry import LARGE
    D = D or LARGE
    g = dict(ROLE_GRID.get(role, ROLE_GRID["side_near"]))
    if D.large:
        return g
    if role.startswith("side"):
        g["x"] = tuple(round(D.L * f, 2) for f in (0.35, 0.5, 0.65))
        if role == "side_far":
            g["y"] = tuple(D.W + v - 20.0 for v in g["y"])
    else:
        g["y"] = (D.GY - 2, D.GY, D.GY + 2)
        if role == "behind_right":
            g["x"] = tuple(D.L + v - 40.0 for v in g["x"])
    return g


ROLES = {"side_near": "beside the rink, our side", "side_far": "beside the rink, far side",
         "behind_right": "behind the right goal", "behind_left": "behind the left goal"}

# #42d: markings a camera can click besides the fixed points: any point on a line (the fit uses its
# distance to the line). Two entries per line, so a line can get clicks at both ends.
_L, _W = 40.0, 20.0


def lines_of(D=None):
    from ..core.geometry import LARGE
    D = D or LARGE
    L_, W_ = D.L, D.W
    a0, ay0, a1, ay1 = D.area(True)
    return [("front boards", (0, 0), (L_, 0)), ("back boards", (0, W_), (L_, W_)),
            ("left end boards", (0, 0), (0, W_)), ("right end boards", (L_, 0), (L_, W_)),
            ("center line", (L_ / 2, 0), (L_ / 2, W_)),
            ("left crease, center-side line", (a1, ay0), (a1, ay1)),
            ("right crease, center-side line", (L_ - a1, ay0), (L_ - a1, ay1))]


LINES = lines_of()


def marking_list(D=None):
    """every clickable marking: (name, x_m, y_m, line or None); points first (their indices are the
    saved ones), then the line entries"""
    from ..core.geometry import LARGE
    from ..data.rink_fit import points
    out = [(n, x, y, None) for n, x, y in points(D or LARGE)]
    for name, a, b in lines_of(D):
        for k in (1, 2):
            out.append((f"{name}: any point ({k})", (a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a, b)))
    return out


def role_order(role, D=None):
    """indices of marking_list() in the order worth clicking from this camera position (#42d): behind
    a goal its crease, goalkeeper area, face-off dots, corners and the boards beside it first"""
    M = marking_list(D)
    near = {"behind_right": "right", "behind_left": "left"}.get(role)
    if not near:
        if role == "side_far":         # the far camera sees the back face-off dots / boards closest
            key = lambda i: (0 if "back" in M[i][0] else 1, i)   # noqa: E731
            pts = sorted([i for i, m in enumerate(M) if m[3] is None], key=key)
        else:
            pts = [i for i, m in enumerate(M) if m[3] is None]
        return pts + [i for i, m in enumerate(M) if m[3] is not None]
    far = "left" if near == "right" else "right"
    side = f"{near} end boards"
    pri = [lambda n: n.startswith(f"{near} crease") and "any point" not in n,
           lambda n: n.startswith(f"{near} goalkeeper area"),
           lambda n: n.startswith(f"{near} face-off"),
           lambda n: n.startswith(f"board corner") and near in n,
           lambda n: n.startswith(side) or n.startswith(f"{near} crease, center-side line"),
           lambda n: n.startswith(("front boards", "back boards")),
           lambda n: n.startswith("center"),
           lambda n: far not in n]
    out = []
    for f in pri:
        out += [i for i, m in enumerate(M) if i not in out and f(m[0])]
    return out + [i for i in range(len(M)) if i not in out]


def fit(game, keep_poses=False, log=print, **_):
    from scipy.optimize import least_squares

    from ..core.settings import game_fps
    alt = game.read_json("alt_sync")
    mfps = game_fps(game)
    s = pd.read_csv(game.path("alt_samples"))
    s["fx"], s["fy"] = (s.x1 + s.x2) / 2, s.y2
    pl = pd.read_csv(game.path("players"), usecols=["frame", "team", "x_m", "y_m"]).dropna()
    byf = dict(tuple(pl.groupby("frame")))
    info = ffmpeg.probe(game.path("alt_video"))
    W, H = info["width"], info["height"]
    npc = len(alt["pieces"])
    samples = [(pi, t, d[["fx", "fy"]].to_numpy()) for (pi, t), d in s.groupby(["piece", "alt_t"])]
    scale = alt["pieces"][0].get("scale", 1.0)
    offs = [pc.get("offset_scaled", pc["offset"]) for pc in alt["pieces"]]

    def frames_with(scale, offs, shift=0):
        out = []
        for pi, t, det in samples:
            w = byf.get(int(round((t * scale + offs[pi]) * mfps)) + shift)
            if w is not None and len(w) >= 4:
                out.append((pi, np.c_[w.x_m, w.y_m, np.zeros(len(w))], det))
        return out

    c0 = (game.read_json("alt_pose").get("c") if keep_poses and game.exists("alt_pose") else None) or [0.0, 0.0]

    def project(P, pose, lens):
        K = np.array([[lens[0], 0, W / 2 + c0[0]], [0, lens[0], H / 2 + c0[1]], [0, 0, 1.0]])
        o, _ = cv2.fisheye.projectPoints(P.reshape(-1, 1, 3), pose[:3], pose[3:], K, np.asarray(lens[1:], float))
        return o.reshape(-1, 2)

    def nearest(pr, det):
        d = np.linalg.norm(pr[:, None] - det[None], axis=2)
        j = d.argmin(1)
        return j, d[np.arange(len(pr)), j]

    def mean_err(frames, poses, lens, pi=None):
        e = [np.minimum(nearest(project(P, poses[p], lens), D)[1], 60) for p, P, D in frames if pi is None or p == pi]
        return float(np.mean(np.concatenate(e))) if e else np.inf

    def icp(frames, x, gates=(150, 80, 40, 25, 18)):
        for gate in gates:
            pairs = []
            for p, P, D in frames:
                j, dd = nearest(project(P, x[5 + 6 * p:11 + 6 * p], x[:5]), D)
                ok = dd < gate
                if ok.any():
                    pairs.append((p, P[ok], D[j[ok]]))

            def res(x):
                return np.concatenate([(project(P, x[5 + 6 * p:11 + 6 * p], x[:5]) - Dm).ravel() for p, P, Dm in pairs])
            x = least_squares(res, x, loss="soft_l1", f_scale=8.0, x_scale="jac").x
            e = np.linalg.norm(res(x).reshape(-1, 2), axis=1)
            log(f"  gate {gate:3d} px: {len(e)} pairs, median {np.median(e):.1f} px, 90 % {np.percentile(e, 90):.1f} px")
        return x

    frames = frames_with(scale, offs)
    log(f"{len(frames)} sample frames, {sum(len(f[1]) for f in frames)} player positions")
    if not frames:
        raise ValueError("no sample frame lines up with player positions: check the time mapping (sound sync)")
    if keep_poses and game.exists("alt_pose"):
        old = game.read_json("alt_pose")
        lens = [old["f"], *old["k"]]
        poses = [np.r_[q["rvec"], q["tvec"]] for q in old["pieces"]]
    else:
        lens, poses = start_lens(game), []
        role = ((game.settings().get("alt") or {}).get("role")) or "side_near"
        from ..core.geometry import dims
        grid = role_grid(role, dims(game))
        log(f"camera position: {ROLES.get(role, role)}")
        for pi in range(npc):
            best = min(((mean_err(frames, {pi: pose_init((x, y, z), np.deg2rad(yw), np.deg2rad(pt))}, lens, pi),
                         (x, y, z, yw, pt))
                        for x in grid["x"] for y in grid["y"] for z in grid["z"]
                        for yw in grid["yaw"] for pt in grid["pitch"]), key=lambda r: r[0])
            log(f"piece {pi}: start at {best[1][:3]} m, yaw {best[1][3]}, pitch {best[1][4]}")
            poses.append(pose_init(best[1][:3], np.deg2rad(best[1][3]), np.deg2rad(best[1][4])))
    x = np.r_[lens, np.concatenate(poses)]
    for it in range(3):
        log(f"fit {it + 1} (time mapping: scale {scale:.7f}, offsets {np.round(offs, 3)})")
        x = icp(frames, x)
        lens = x[:5]
        poses = [x[5 + 6 * p:11 + 6 * p] for p in range(npc)]
        rows = []
        for pi in range(npc):
            ts = sorted({t for p, t, _ in samples if p == pi})
            for chunk in np.array_split(ts, 6):
                sub = [q for q in samples if q[0] == pi and q[1] in set(chunk)]
                errs = []
                for sh in range(-30, 31):
                    fr = []
                    for p, t, det in sub:
                        w = byf.get(int(round((t * scale + offs[p]) * mfps)) + sh)
                        if w is not None and len(w) >= 4:
                            fr.append((p, np.c_[w.x_m, w.y_m, np.zeros(len(w))], det))
                    errs.append(mean_err(fr, poses, lens))
                k = int(np.argmin(errs))
                if 0 < k < 60:      # parabola through the minimum: sub-frame shift
                    a, b, c = errs[k - 1], errs[k], errs[k + 1]
                    k = k + 0.5 * (a - c) / max(a - 2 * b + c, 1e-9)
                rows.append((pi, float(np.mean(chunk)), (k - 30) / mfps))
        A = np.array([[1.0 if r[0] == p else 0.0 for p in range(npc)] + [r[1]] for r in rows])
        y = np.array([r[2] for r in rows])
        sol = np.linalg.lstsq(A, y, rcond=None)[0]        # shift (s) = a_p + b * t
        log("  time shift per chunk (s): " + str([round(r[2], 3) for r in rows]))
        if np.abs(y).max() < 0.5 / mfps:
            break
        offs = [o + a for o, a in zip(offs, sol[:-1])]
        scale = scale + sol[-1]
        frames = frames_with(scale, offs)
    log(f"final fit (time mapping: scale {scale:.7f}, offsets {np.round(offs, 3)})")
    x = icp(frames, x)
    for pi, pc in enumerate(alt["pieces"]):
        pc["scale"], pc["offset_scaled"] = float(scale), float(offs[pi])
    game.write_json("alt_sync", alt)
    out = {"size": [W, H], "f": float(x[0]), "k": [float(v) for v in x[1:5]], "c": [float(v) for v in c0], "pieces": []}
    for p in range(npc):
        pose = x[5 + 6 * p:11 + 6 * p]
        R = cv2.Rodrigues(pose[:3])[0]
        out["pieces"].append({"rvec": pose[:3].tolist(), "tvec": pose[3:].tolist(),
                              "camera_m": (-R.T @ pose[3:]).round(2).tolist()})
        log(f"piece {p}: camera at {out['pieces'][-1]['camera_m']} m")
    log(f"lens: f {x[0]:.1f} px, k {np.round(x[1:5], 4)}")
    game.write_json("alt_pose", out)
    check_images(game, alt, out, pl, mfps, log)


def K_of(cam, f=None, c=None):
    """the second camera's matrix: focal length f (default cam["f"]) and optical center = picture
    center + cam["c"] (px; #42e, fitted from the rink markings; [0, 0] when unknown)"""
    W, H = cam["size"]
    f = cam["f"] if f is None else f
    cx, cy = (cam.get("c") or [0.0, 0.0]) if c is None else c
    return np.array([[f, 0, W / 2 + cx], [0, f, H / 2 + cy], [0, 0, 1.0]])


def mono_penalty(k, deg=95.0, n=40, w=50.0):
    """>0 where the fisheye curve theta_d(theta) would turn back (folded edges, #42a)"""
    th = np.linspace(0.05, np.deg2rad(deg), n)
    td = th * (1 + k[0] * th**2 + k[1] * th**4 + k[2] * th**6 + k[3] * th**8)
    return w * np.minimum(np.diff(td), 0) / 0.01


def in_front(cam_or_pose, P, max_deg=85.0):
    """mask: floor points P (N x 2/3) less than max_deg off the lens axis (lines behind or beside
    the camera are not drawn, #42c)"""
    pose = cam_or_pose
    R = cv2.Rodrigues(np.asarray(pose[:3], float))[0]
    P = np.asarray(P, float)
    if P.shape[1] == 2:
        P = np.c_[P, np.zeros(len(P))]
    Xc = P @ R.T + np.asarray(pose[3:], float)
    return np.degrees(np.arccos(np.clip(Xc[:, 2] / np.linalg.norm(Xc, axis=1), -1, 1))) < max_deg


def draw_lines(im, lines, rv, tv, K, D, color=(255, 0, 255), width=3, n=30):
    """rink lines densely sampled, split where they leave the field in front of the lens"""
    pose = np.r_[rv, tv]
    for L_ in lines:
        P = np.array([a + (b - a) * u for a, b in zip(L_[:-1], L_[1:]) for u in np.linspace(0, 1, n)])
        ok = in_front(pose, P)
        q, _ = cv2.fisheye.projectPoints(P.reshape(-1, 1, 3), rv, tv, K, D)
        q = q.reshape(-1, 2)
        seg = []
        for p_, o in zip(q, list(ok) + [False]):
            if o:
                seg.append(p_)
                continue
            if len(seg) > 1:
                cv2.polylines(im, [np.array(seg).astype(np.int32)], False, color, width, cv2.LINE_AA)
            seg = []
        if len(seg) > 1:
            cv2.polylines(im, [np.array(seg).astype(np.int32)], False, color, width, cv2.LINE_AA)


def rink_lines(D=None):
    from ..core.geometry import LARGE
    from ..data.rink_fit import model_lines
    return [np.c_[np.array(pl, float), np.zeros(len(pl))] for pl in model_lines(40, D or LARGE)]


def check_images(game, alt, cam, pl, mfps, log=print):
    """rink lines (magenta) and player positions (yellow = us, cyan = them) over one frame per piece"""
    K = K_of(cam)
    D = np.array(cam["k"])
    frames = np.array(sorted(pl.frame.unique()))
    afps = ffmpeg.fps(game.path("alt_video"))
    d_out = game.path("alt_check")
    d_out.mkdir(parents=True, exist_ok=True)
    for pi, pc in enumerate(alt["pieces"]):
        t = pc["alt_start"] + 0.6 * (pc["alt_end"] - pc["alt_start"])
        mf = int(round((t * pc["scale"] + pc["offset_scaled"]) * mfps))
        mf = int(frames[np.argmin(np.abs(frames - mf))])
        t = (mf / mfps - pc["offset_scaled"]) / pc["scale"]
        im = ffmpeg.frame(game.path("alt_video"), int(round(t * afps))).copy()
        rv, tv = np.array(cam["pieces"][pi]["rvec"]), np.array(cam["pieces"][pi]["tvec"])
        from ..core.geometry import dims
        draw_lines(im, rink_lines(dims(game)), rv, tv, K, D)
        d = pl[pl.frame == mf]
        p, _ = cv2.fisheye.projectPoints(np.c_[d.x_m, d.y_m, np.zeros(len(d))].reshape(-1, 1, 3), rv, tv, K, D)
        for (u, v), tm in zip(p.reshape(-1, 2), d.team):
            cv2.circle(im, (int(u), int(v)), 14, (0, 255, 255) if tm == "own" else (255, 255, 0), 4)
        out = d_out / f"piece{pi}.jpg"
        cv2.imwrite(str(out), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
        log(f"check picture: {out}")


# ---------------------------------------------------------------- pose from the rink markings (GUI tool)
def fit_markings(cam, piece, clicks, lens_too=False, prior=0.05, base_lens=None, D=None):
    """the pose of one piece from clicked rink markings, starting from the saved pose and moving
    only as far as the clicks require (port of altcam_calibrate.fit). lens_too (#42, user-approved
    on the DRL behind-goal camera): f, k1, k2 and the optical center from the clicks alone, k3 / k4
    held near the start, the lens curve kept from folding back; no pull to the old pose.
    clicks {point index: [x, y] px} -> (pose (6,), lens (7,: f, k1-k4, cx, cy offsets), {index: error m}, proj)"""
    from scipy.optimize import least_squares

    from ..core.geometry import LARGE
    RL, RW = (D or LARGE).L, (D or LARGE).W
    P = marking_list(D)
    w, h = cam["size"]
    pose0 = np.r_[cam["pieces"][piece]["rvec"], cam["pieces"][piece]["tvec"]].astype(float)
    lens0 = np.r_[cam["f"], cam["k"], cam.get("c") or [0.0, 0.0]].astype(float)

    def K_(lens):
        return np.array([[lens[0], 0, w / 2 + lens[5]], [0, lens[0], h / 2 + lens[6]], [0, 0, 1.0]])

    def proj(xy, pose, lens):
        xy = np.asarray(xy, float).reshape(-1, 2)
        X = np.c_[xy, np.zeros(len(xy))].reshape(-1, 1, 3)
        out, _ = cv2.fisheye.projectPoints(X, pose[:3], pose[3:], K_(lens), lens[1:5])
        return out.reshape(-1, 2)

    def to_floor(px, pose, lens):
        u = cv2.fisheye.undistortPoints(np.asarray(px, float).reshape(-1, 1, 2), K_(lens), lens[1:5]).reshape(-1, 2)
        R = cv2.Rodrigues(pose[:3])[0]
        C = -R.T @ pose[3:]
        d = np.c_[u, np.ones(len(u))] @ R
        s = -C[2] / d[:, 2]
        return C[:2] + s[:, None] * d[:, :2]

    corners = [[0, 0], [RL, 0], [RL, RW], [0, RW]]
    idx = sorted(clicks)
    if not idx:
        return pose0, lens0, {}, proj
    corners0 = proj(corners, pose0, lens0)
    pidx = [k for k in idx if P[k][3] is None]               # fixed points
    lidx = [k for k in idx if P[k][3] is not None]           # any point on a line (#42d)
    src = np.array([[P[k][1], P[k][2]] for k in pidx], float).reshape(-1, 2)
    dst = np.array([clicks[k] for k in pidx], float).reshape(-1, 2)
    ldst = np.array([clicks[k] for k in lidx], float).reshape(-1, 2)
    la = np.array([P[k][3][0] for k in lidx], float).reshape(-1, 2)
    lb = np.array([P[k][3][1] for k in lidx], float).reshape(-1, 2)

    def foot(q):
        """nearest point of each line (segment) to the floor points q"""
        d = lb - la
        t = np.clip(((q - la) * d).sum(1) / (d * d).sum(1), 0, 1)
        return la + t[:, None] * d
    free_lens = lens_too and len(idx) >= 6
    kb = np.asarray(base_lens if base_lens is not None else LENS0, float)[1:5]     # the profile's curve
    if free_lens:
        lens0 = np.r_[lens0[0], kb, lens0[5:7]]

    def unpack(x):
        return (x[:6], x[6:13]) if free_lens else (x, lens0)

    def resid(x):
        pose, lens = unpack(x)
        r = [(proj(src, pose, lens) - dst).ravel()] if len(src) else []
        if len(ldst):     # the click's floor point moved onto its line, projected back
            r.append((proj(foot(to_floor(ldst, pose, lens)), pose, lens) - ldst).ravel())
        if free_lens:
            r += [mono_penalty(lens[1:5]), 50 * (lens[3:5] - kb[2:4]), 0.5 * (lens[1:3] - kb[:2]),
                  0.01 * lens[5:7]]
        else:
            r.append(prior * (proj(corners, pose, lens) - corners0).ravel())
        return np.concatenate(r)
    x0 = np.r_[pose0, lens0] if free_lens else pose0.copy()
    sol = least_squares(resid, x0, loss="soft_l1" if free_lens else "linear", f_scale=5.0, x_scale="jac")
    pose, lens = unpack(sol.x)
    err = {}
    if len(dst):
        back = to_floor(dst, pose, lens)
        err.update({k: float(np.hypot(*(back[j] - src[j]))) for j, k in enumerate(pidx)})
    if len(ldst):
        q = to_floor(ldst, pose, lens)
        err.update({k: float(np.hypot(*(q[j] - foot(q)[j]))) for j, k in enumerate(lidx)})
    return pose, lens, err, proj
