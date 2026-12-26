"""0.5.0: back end of the clip editor (gcs/ui/web/clip.html): one editor for every clip (extent,
replay, slow motion, freeze frames, tactics overlays) and its framing per format.

The page draws the camera of each format on the camera's own picture (the main camera: the game
video, or the low copy on a computer without it; an extra camera: a short preview of its fisheye
video around the clip) with the same camera model as the render (view_info); the server gives the
smoothed track the render will use, keyframe suggestions and stills as exported."""
import hashlib
import json
import threading

import numpy as np

from ..core import clipset, ffmpeg
from ..core.settings import game_fps
from .camera import ALT_PARAMS, AltRig, Camera, Params
from .state import GameState

_lock = threading.Lock()
_rigs = {}
_plock = threading.Lock()
_making = set()


def _rig(game, cam):
    """main Camera or an extra camera's AltRig (cached per game and file times)"""
    from ..core.layout import CamView
    keys = ("rink_precise", "lens") if cam in (None, "main") else ("alt_sync", "alt_pose")
    g = game if cam in (None, "main") else CamView(game, cam)
    mt = tuple(g.path(k).stat().st_mtime if g.exists(k) else 0 for k in keys)
    k = (str(game.dir), cam or "main")
    with _lock:
        v = _rigs.get(k)
        if v is None or v[0] != mt:
            v = _rigs[k] = (mt, Camera.of(game) if cam in (None, "main") else AltRig(g))
        return v[1]


def cam_at(game, cam, t):
    r = _rig(game, cam)
    return r if isinstance(r, Camera) else r.cam_at(t)


def cameras(game, low=False):
    """every camera the page can frame on: its picture size and geometry per recording piece"""
    from ..core.layout import CamView, extra_cameras
    from .reel import extra_ready
    out = []
    try:
        c = _rig(game, "main")
        vw, vh = c.view_size()
        out.append({"id": "main", "name": "Main camera", "vw": vw, "vh": vh, "cover": None,
                    "pieces": [{"info": c.view_info(), "off": 0.0, "scale": 1.0, "a": None, "b": None}]})
    except Exception as e:      # noqa: BLE001
        out.append({"id": "main", "name": "Main camera", "error": f"no camera model ({e})"})
    if low:
        return out              # extra cameras: their pictures are not in the game folder
    for x in extra_cameras(game):
        if not extra_ready(game, x["id"]):
            continue
        try:
            r = _rig(game, x["id"])
            vw, vh = (lambda i: (i["width"], i["height"]))(CamView(game, x["id"]).probe("alt_video"))
            ps = []
            for i, pc in enumerate(r.sync["pieces"]):
                ps.append({"info": r.cams[min(i, len(r.cams) - 1)].view_info(), "off": pc["offset_scaled"],
                           "scale": pc["scale"], "a": pc["alt_start"] * pc["scale"] + pc["offset_scaled"],
                           "b": pc["alt_end"] * pc["scale"] + pc["offset_scaled"]})
            out.append({"id": x["id"], "name": x["name"], "vw": vw, "vh": vh, "pieces": ps,
                        "cover": [[p["a"], p["b"]] for p in ps]})
        except Exception as e:      # noqa: BLE001
            out.append({"id": x["id"], "name": x["name"], "error": str(e)})
    return out


def _params(cam, fmt, close=False):
    from .reel import params_for
    size = clipset.FORMATS[fmt]
    if type(cam).__name__ == "AltCamera":
        return Params(size=size, **ALT_PARAMS)
    if close and fmt == "9:16":            # the old vertical editor's suggestions (fakepan --focus --must)
        return Params(size=size, min_fov=38.0, max_fov=48.0, push=(26.0, 30.0), top_bias=0.5, must=True)
    p = params_for(size)
    if close:
        p.must, p.push = True, (26.0, 30.0)
    return p


def focus(game, f0, f1):
    """the goals in these frames, scorer and goal weighted (as the old vertical editor)"""
    gs = GameState(game)
    out = []
    for i, f in enumerate(gs.goal_frames()):
        if f0 <= f <= f1:
            own = gs.goals[i]["team"] == "own"
            sc = (gs.scorer.get(i) or [None])[0] if own else None
            from ..core.geometry import dims
            from ..core.settings import attack_x
            st = game.settings()
            ax = attack_x(st, gs.goals[i].get("period") or 1)          # the goal we attack in that period
            gx = ax if own else dims(st).L - ax
            out.append({"frame": int(f), "gx": gx, "who": f"n{sc}" if sc else None,
                        "team": gs.goals[i]["team"], "weight": 6.0, "time": 6.0, "lead": 2.5})
    return out


def _stop(game, c):
    gs = GameState(game)
    t = [f / gs.fps for f in gs.goal_frames()]
    hit = [x for x in t if c["start"] - 0.01 <= x <= c["end"] + 0.5]
    return hit[0] if hit else float(c["end"])


_warmed = set()


def warm(game):
    """the fisheye limit tables of the main camera for every format, in the background (the first
    keyframe of a format would wait ~2 s for its table otherwise)"""
    if str(game.dir) in _warmed:
        return
    _warmed.add(str(game.dir))

    def work():
        try:
            cam = cam_at(game, None, 0.0)
            for size in clipset.FORMATS.values():
                cam.keyframe_path([{"t": 0.0, "cx": 0.5, "cy": 0.55, "h": 0.4}], np.array([0.0]), 0.0, size)
        except Exception:      # noqa: BLE001 (no camera model yet)
            pass
    threading.Thread(target=work, daemon=True).start()


_tracks = {}          # (game, extent, format, framing) -> result: choosing a clip again costs nothing


def track(game, c, fmt):
    """the camera the export uses for this clip and format, every 0.04 s from 2 s before the
    clip to 2 s after its end (keyframes: the smoothed track; automatic: the automatic camera,
    worked out at half the frame rate: the outline only, a few seconds instead of ~8)"""
    import json
    fmt = clipset.fmt_of(fmt)
    c = clipset.clean(c)
    fr = clipset.framing(c, fmt)
    if fr["mode"] == "rink":
        return {"rink": True}
    key = (str(game.dir), round(float(c["start"]), 2), round(float(c["end"]), 2), fmt,
           json.dumps(fr, sort_keys=True), json.dumps(c.get("freeze") or []))
    if key not in _tracks:
        if len(_tracks) > 200:
            _tracks.clear()
        _tracks[key] = _track(game, c, fmt, fr)
    return _tracks[key]


def _track(game, c, fmt, fr):
    t0 = float(c["start"]) - 2.0
    tt = t0 + np.arange(int((float(c["end"]) + 2.0 - t0) / 0.04) + 1) * 0.04
    cam = cam_at(game, fr["camera"], float(c["start"]))
    size = clipset.FORMATS[fmt]
    if fr["mode"] == "keys":
        pan, tilt, fov = cam.keyframe_path(fr["keys"], tt, _stop(game, c), size)
    else:
        dfps = game_fps(game)
        from .reel import PAD_S
        fr_ = np.arange(max(0, int((t0 - PAD_S) * dfps)), int((tt[-1] + PAD_S) * dfps) + 1, 2)
        pan, tilt, fov = cam.path(fr_, _params(cam, fmt), dfps / 2)
        td = fr_ / dfps
        pan, tilt, fov = (np.interp(tt, td, v) for v in (pan, tilt, fov))
    return {"t0": round(t0, 3), "dt": 0.04, "mode": fr["mode"], "camera": fr["camera"] or "main",
            "pan": np.round(pan, 5).tolist(), "tilt": np.round(tilt, 5).tolist(), "fov": np.round(fov, 5).tolist()}


def suggest(game, c, fmt, cam=None, every=2.0):
    """keyframes from the automatic camera, close on the play (one every `every` s)"""
    fmt = clipset.fmt_of(fmt)
    a, b = float(c["start"]), float(c["end"])
    cm = cam_at(game, cam, a)
    dfps = game_fps(game)
    from .reel import PAD_S
    f0, n = int(round(a * dfps)), int(round((b - a) * dfps))
    pad = int(round(PAD_S * dfps))
    fr = np.arange(max(0, f0 - pad), f0 + n + pad)
    pan, tilt, fov = cm.path(fr, _params(cm, fmt, close=True), dfps, focus=focus(game, fr[0], fr[-1]))
    t = fr / dfps
    size = clipset.FORMATS[fmt]
    keys = []
    for tk in np.arange(a, b + 1e-6, every):
        i = int(np.argmin(np.abs(t - tk)))
        cx, cy, h = cm.cam_to_rect(float(pan[i]), float(tilt[i]), float(fov[i]), size)
        keys.append({"t": round(float(tk), 3), "cx": round(cx, 5), "cy": round(cy, 5), "h": round(h, 5)})
    return keys


def still(game, c, fmt, t):
    """one picture as exported (cache file name)"""
    from . import reel
    key = hashlib.sha1(json.dumps([c, fmt, round(float(t), 2)], sort_keys=True).encode()).hexdigest()[:16]
    d = game.path("clip_previews")
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"still_{key}.png"
    if not out.exists():
        reel.still(game, c, fmt, float(t), out, log=lambda *_: None)
    return out.name


def preview(game, cam, a, b):
    """an extra camera's picture from a to b (game-video seconds) as a short H.264 clip for the
    page (made in the background); returns its name and whether it is ready"""
    from ..core.layout import CamView
    a, b = round(float(a), 1), round(float(b), 1)
    name = f"{cam}_{a:.1f}_{b:.1f}.mp4"
    out = game.path("clip_previews") / name
    if out.exists():
        return {"name": name, "ready": True, "a": a, "b": b}
    key = str(out)
    if key not in _making:
        _making.add(key)
        r = _rig(game, cam)
        i = r.piece(a)[0]
        pc = r.sync["pieces"][i if i is not None else 0]
        src_a = (a - pc["offset_scaled"]) / pc["scale"]
        video = CamView(game, cam).path("alt_video")

        def work():
            try:
                with _plock:
                    out.parent.mkdir(parents=True, exist_ok=True)
                    tmp = out.with_name(out.stem + ".part.mp4")
                    hw = ffmpeg.hwaccel()       # 4K HEVC at 100 fps: decoded on the GPU, not the CPU
                    ffmpeg.run((["-hwaccel", hw] if hw else []) + ["-ss", f"{max(0.0, src_a):.3f}", "-i", str(video), "-map", "0:v:0", "-t",
                                f"{(b - a) / pc['scale']:.3f}", "-vf", "fps=25,scale=1600:-2", "-g", "5", "-an"]
                               + ffmpeg.encode_args("h264", "draft") + [str(tmp)])
                    tmp.replace(out)
            except Exception as e:      # noqa: BLE001
                print(f"preview {name} failed: {e}")
            finally:
                _making.discard(key)
        threading.Thread(target=work, daemon=True).start()
    return {"name": name, "ready": False, "a": a, "b": b}
