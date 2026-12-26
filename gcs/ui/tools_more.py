"""Back ends of the later editors: precise rink, shot tagging, vertical framing, second camera.
Registered into tools.GET / tools.POST at import (see the end of tools.py)."""
import numpy as np

from ..core import ffmpeg
from ..core.settings import game_fps
from .tools import ToolError, save, video_info


# ---------------------------------------------------------------- precise rink
def _dn(game):
    from ..core.geometry import dims
    from ..core.settings import near_goal
    return dims(game), near_goal(game.settings())


def _calib_state(game, H, res, clicks):
    from ..data import rink_fit as R
    D, _ = _dn(game)
    P = R.points(D)
    exp = R.to_px(H, [[x, y] for _, x, y in P])
    errs = list(res.values())
    return {"expected": [[round(float(x), 1), round(float(y), 1)] for x, y in exp],
            "lines": [[[round(float(x), 1), round(float(y), 1)] for x, y in R.to_px(H, pl)] for pl in R.model_lines(D=D)],
            "grid": [[[round(float(x), 1), round(float(y), 1)] for x, y in R.to_px(H, pl)] for pl in R.grid_lines(D)],
            "errors": {str(k): round(v, 3) for k, v in res.items()},
            "mean": round(float(np.mean(errs)), 3) if errs else None,
            "max": round(float(np.max(errs)), 3) if errs else None}


def calibrate_get(game, q):
    from ..data import rink_fit as R
    if not game.exists("rink"):
        raise ToolError("mark the rink corners first (Tools > Rink corners)")
    rink = game.read_json("rink")
    pre = game.read_json("rink_precise") if game.exists("rink_precise") else None
    v = video_info(game)
    D, near = _dn(game)
    clicks = R.clicks_of(pre, D)
    t = (pre or rink).get("time_s", 900)
    H, res = R.fit(R.start_H(rink), clicks, D)
    return {"video": v, "frame": int(t * v["fps"]),
            "points": [{"name": R.display_name(n, near), "m": [x, y]} for n, x, y in R.points(D)],
            "clicks": {str(k): c for k, c in clicks.items()}, "saved": pre is not None,
            "origin": "front-left corner" if near is None else
            f"bench-side corner at the {'near' if near == 'left' else 'far'} goal",
            **_calib_state(game, H, res, clicks)}


def calibrate_post(game, b):
    """b: {"clicks": {index: [x, y]}, "frame": f, "save": bool} -> the fit (and saves it)"""
    from ..data import rink_fit as R
    rink = game.read_json("rink")
    clicks = {int(k): [float(v[0]), float(v[1])] for k, v in (b.get("clicks") or {}).items()}
    D, _ = _dn(game)
    H, res = R.fit(R.start_H(rink), clicks, D)
    out = _calib_state(game, H, res, clicks)
    if b.get("save"):
        if len(clicks) < 4:
            raise ToolError("at least 4 points are needed (8 or more, well spread, is better)")
        info = ffmpeg.probe(game.path("video"))
        t = int(round(int(b.get("frame", 0)) / game_fps(game)))
        old = game.read_json("rink_precise") if game.exists("rink_precise") else None
        same = old is not None and old.get("time_s") == t and {k: [round(x, 1), round(y, 1)] for k, (x, y) in
                                                                 clicks.items()} == R.clicks_of(old, D) \
            and old.get("rink_size_m") == [D.L, D.W]
        if not same:     # unchanged clicks: refitting the rounded clicks would move it by mm only
            save(game, "rink_precise", R.result(H, res, clicks, game.path("video").name,
                                                 (info["width"], info["height"]), t, D))
        mean, mx = R.moved(rink, H, D)
        out["moved"] = [round(mean, 2), round(mx, 2)]
    return out


# ---------------------------------------------------------------- shot tagging (page: web/shots.html)
def _shots(game, q):
    from ..shots import tag
    for k in ("players", "clock"):
        if not game.exists(k):
            raise ToolError(f"shot tagging needs the {'player positions' if k == 'players' else 'game clock'} first")
    return tag.session(game, alt=str(q.get("alt", "")) in ("1", "true", "True"))


def shots_get(game, q):
    return _shots(game, q).info()


def shots_pos_get(game, q):
    return _shots(game, q).pos_chunk(int(q["f0"]), int(q["f1"]))


def shots_post(game, b):
    """b: {"shots": [...]} -> shots/shots.json (saved after every change, as the old tool)"""
    if not isinstance(b.get("shots"), list):
        raise ToolError("no shots in the request")
    _shots(game, b).save({"shots": b["shots"]})


# ---------------------------------------------------------------- second camera: pose from the rink markings
def _alt_state(cam, piece, clicks, lens_too, base_lens=None, D=None):
    import cv2
    from ..data import rink_fit as R
    from ..video.altcam import fit_markings, in_front
    pose, lens, res, proj = fit_markings(cam, piece, clicks, lens_too, base_lens=base_lens, D=D)
    w, h = cam["size"]

    def pieces(pts):      # #42c: projected polyline pieces, split where a line leaves the view
        q = proj(pts, pose, lens)
        ok = in_front(pose, pts) & (q[:, 0] > -w) & (q[:, 0] < 2 * w) & (q[:, 1] > -h) & (q[:, 1] < 2 * h)
        out, cur = [], []
        for (x, y), o in zip(q, ok):
            if o:
                cur.append([round(float(x), 1), round(float(y), 1)])
            else:
                if len(cur) > 1:
                    out.append(cur)
                cur = []
        if len(cur) > 1:
            out.append(cur)
        return out

    def dense(lines, n=40):
        return [[(x1 + t * (x2 - x1), y1 + t * (y2 - y1)) for (x1, y1), (x2, y2) in zip(pl[:-1], pl[1:])
                 for t in np.linspace(0, 1, n)] for pl in lines]
    errs = list(res.values())
    from ..video.altcam import marking_list
    exp = proj([[x, y] for _, x, y, _ in marking_list(D)], pose, lens)
    return pose, lens, res, {
        "expected": [[round(float(x), 1), round(float(y), 1)] for x, y in exp],
        "lines": [p for pl in dense(R.model_lines(40, D) if D else R.model_lines(40), 12) for p in pieces(pl)],
        "grid": [p for pl in dense(R.grid_lines(D) if D else R.grid_lines()) for p in pieces(pl)],
        "errors": {str(k): round(v, 3) for k, v in res.items()},
        "mean": round(float(np.mean(errs)), 3) if errs else None,
        "max": round(float(np.max(errs)), 3) if errs else None}


def _alt_files(game):
    for k, what in (("alt_video", "the camera's video"), ("alt_sync", "the time mapping"),
                    ("alt_pose", "the lens and pose (Tools › Extra cameras: Run)")):
        if not game.exists(k):
            raise ToolError(f"the extra camera needs {what} first")
    return game.read_json("alt_sync"), game.read_json("alt_pose")


def altcam_get(game, q):
    from ..data import rink_fit as R
    alt, cam = _alt_files(game)
    pi = int(q.get("piece", 0))
    if not 0 <= pi < len(cam["pieces"]):
        raise ToolError(f"no recording piece {pi + 1}")
    pc, a = cam["pieces"][pi], alt["pieces"][pi]
    from ..video.altcam import marking_list, role_order
    D, _ = _dn(game)
    M = marking_list(D)
    names = [m[0] for m in M]
    nm = lambda s: s.replace("centre", "center")      # noqa: E731  (0.3.2: names saved before the US spelling)
    clicks = {names.index(nm(p["name"])): list(p["px"]) for p in pc.get("points", []) if nm(p["name"]) in names}
    afps = ffmpeg.fps(game.path("alt_video"))
    t = pc.get("time_s", (a["alt_start"] + a["alt_end"]) / 2)
    w, h = cam["size"]
    *_, st = _alt_state(cam, pi, clicks, False, D=D)
    from ..video.altcam import ROLES
    st["roles"], st["role"] = ROLES, (game.settings().get("alt") or {}).get("role") or "side_near"
    st["order"] = role_order(st["role"], D)          # #42d: points worth clicking from this position first
    return {"video": {"fps": afps, "width": w, "height": h, "src_width": w}, "frame": int(round(t * afps)),
            "piece": pi, "pieces": [[p["alt_start"], p["alt_end"]] for p in alt["pieces"]],
            "points": [{"name": n, "m": [x, y], **({"line": [list(ln[0]), list(ln[1])]} if ln else {})} for n, x, y, ln in M],
            "clicks": {str(k): c for k, c in clicks.items()}, "saved": bool(pc.get("points")), **st}


def altcam_post(game, b):
    """b: {"piece": p, "clicks": {index: [x, y]}, "frame": f (second-camera frame), "lens": bool,
    "save": bool} -> the fit (and saves the piece's pose, with the lens if asked, into alt_pose)"""
    import cv2
    from ..data import rink_fit as R
    _, cam = _alt_files(game)
    pi = int(b.get("piece", 0))
    clicks = {int(k): [round(float(v[0]), 1), round(float(v[1]), 1)] for k, v in (b.get("clicks") or {}).items()}
    lens_too = bool(b.get("lens"))
    from ..video.altcam import start_lens
    D, _ = _dn(game)
    pose, lens, res, out = _alt_state(cam, pi, clicks, lens_too, start_lens(game) if lens_too else None, D=D)
    if b.get("save"):
        if len(clicks) < 4:
            raise ToolError("at least 4 points are needed (8 or more, well spread, is better)")
        from ..video.altcam import marking_list
        P = marking_list(D)
        q = cam["pieces"][pi]
        t = int(round(int(b.get("frame", 0)) / ffmpeg.fps(game.path("alt_video"))))
        pts = [{"name": P[k][0], "m": [P[k][1], P[k][2]], "px": clicks[k], "error_m": round(res.get(k, 0.0), 3)}
               for k in sorted(clicks)]
        before = list(q.get("camera_m") or [])
        same = q.get("time_s") == t and [(p["name"].replace("centre", "center"), p["px"]) for p in q.get("points", [])] == \
            [(p["name"], p["px"]) for p in pts] and not lens_too
        if not same:      # refitting the same clicks from the saved pose would drift by a hair each time
            Rm = cv2.Rodrigues(pose[:3])[0]
            q.update({"rvec": pose[:3].tolist(), "tvec": pose[3:].tolist(),
                      "camera_m": (-Rm.T @ pose[3:]).round(2).tolist(), "time_s": t, "points": pts})
            if lens_too:
                cam["f"], cam["k"] = float(lens[0]), [float(v) for v in lens[1:5]]
                cam["c"] = [round(float(v), 2) for v in lens[5:7]]
            save(game, "alt_pose", cam)
        out["moved"] = round(float(np.linalg.norm(np.subtract(q["camera_m"], before))), 2) if len(before) == 3 else None
        out["camera_m"] = q["camera_m"]
    return out


# ---------------------------------------------------------------- 0.5.0: the clip editor (page: web/clip.html)
def clipset_get(game, q):
    """the one clip list (built from the older files until it is saved), the goals, the lineup,
    the cameras' geometry and what the page can play (game video, low copy, YouTube)"""
    import pandas as pd
    from ..core import clipset
    from ..data import lineup as LU
    from ..render import clip_edit
    from ..render.reel import goal_clips
    from ..render.state import GameState
    from ..video import lowcopy
    from .tools import _scores, lineup_get, low_source, video_info
    low = q.get("low") == "1"
    gs = GameState(game)
    clip_edit.warm(game)
    goals = [{"i": i, "t": round(f / gs.fps, 2), "shot_t": round(fs / gs.fps, 2), "team": g["team"],
              "scorer": (gs.scorer.get(i) or [None])[0], "score": sc}
             for i, (g, f, fs, sc) in enumerate(zip(gs.goals, gs.goal_frames(), gs.shot_frames(), _scores(gs)))]
    if q.get("fresh"):
        clips = clipset.assign_goals([clipset.clean(clipset.upgrade(clipset.from_legacy(c), gs))
                                      for c in goal_clips(gs)], gs)
        saved = False
    else:
        clips, saved = clipset.load(game, gs)
    lu = lineup_get(game, q)
    nums = sorted({n for ln in (lu["lineup"] or {"lines": []})["lines"] for s, v in ln.items()
                   if s not in ("name", "extra") for n in (v if isinstance(v, list) else [v]) if n},
                  key=lambda x: int(x) if x.isdigit() else 999)
    onrink = []
    if game.exists("shifts"):
        sh = pd.read_csv(game.path("shifts"), usecols=["player", "start_frame", "end_frame"], dtype={"player": str})
        onrink = sh.values.tolist()
    st = game.settings()
    return {"clips": clips, "saved": saved, "goals": goals, "numbers": nums, "onrink": onrink,
            "goalies": sorted(LU.goalies(LU.load(game.path("lineup")))) if game.exists("lineup") else [],
            "ball": game.exists("ball_flight") or game.exists("ball_path"), "players": game.exists("players"),
            "video": video_info(game), "cams": clip_edit.cameras(game, low),
            "low": {"copy": lowcopy.info(game), "youtube": low_source(game)}, "formats": clipset.FORMATS,
            "modes": clipset.MODES, "langs": clipset.LANGS, "sounds": clipset.SOUNDS,
            "roster": dict(sorted(gs.roster.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 999)),
            "title": f"{st.get('date') or ''} vs {(st.get('opponent') or {}).get('name') or ''}"}


def clipset_post(game, b):
    from ..core import clipset
    from ..render.state import GameState
    for i, c in enumerate(b.get("clips") or []):
        if float(c["end"]) <= float(c["start"]):
            raise ToolError(f"clip {i + 1}: the end is before the start")
        for o in c.get("overlays") or []:
            if o.get("type") == "area" and not 3 <= len(o.get("players") or []) <= 5:
                raise ToolError(f"clip {i + 1}: an area needs 3 to 5 players")
            if o.get("type") == "lines" and not o.get("pairs"):
                raise ToolError(f"clip {i + 1}: a lines overlay has no lines yet (e.g. 15-91)")
    return {"ok": True, "clips": clipset.save(game, b.get("clips") or [], GameState(game))}


def _ce(fn, *a):
    try:
        return fn(*a)
    except (ValueError, FileNotFoundError, KeyError) as e:
        raise ToolError(str(e)) from None


def clip_track_post(game, b):
    from ..render import clip_edit
    return _ce(clip_edit.track, game, b["clip"], b["fmt"])


def clip_suggest_post(game, b):
    from ..render import clip_edit
    return {"keys": _ce(clip_edit.suggest, game, b["clip"], b["fmt"], b.get("camera"))}


def clip_still_post(game, b):
    from ..render import clip_edit
    return {"name": _ce(clip_edit.still, game, b["clip"], b["fmt"], b["t"])}


def clip_preview_post(game, b):
    from ..render import clip_edit
    return _ce(clip_edit.preview, game, b["camera"], b["a"], b["b"])


def lowcopy_get(game, q):
    from ..video import lowcopy
    return {"copy": lowcopy.info(game)}


def lowcopy_post(game, b):
    """make the low copy playable here (the still as JPEG; the strip as HEVC unless the browser
    plays AV1 itself)"""
    from ..video import lowcopy
    if not lowcopy.info(game):
        raise ToolError("this game has no low copy yet (Prepare video › Low copy, on a computer with the videos)")
    lowcopy.play_copy_bg(game, still_only=bool(b.get("still_only")))
    return {"ok": True}


GET = {"calibrate": calibrate_get, "shots": shots_get, "shots_pos": shots_pos_get,
              "altcam": altcam_get, "clipset": clipset_get, "lowcopy": lowcopy_get}
POST = {"calibrate": calibrate_post, "altcam": altcam_post, "shots": shots_post,
        "clipset": clipset_post, "clip_track": clip_track_post, "clip_suggest": clip_suggest_post,
        "clip_still": clip_still_post, "clip_preview": clip_preview_post, "lowcopy": lowcopy_post}
