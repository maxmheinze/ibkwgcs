"""0.5.0: one list of clips for every video export (edit/clipset.json), edited in the clip editor.

A clip is a stretch of the game with what happens to it; the framing is kept per output format,
everything else is shared by all formats:

  {"id": "c7f2a1", "name": "", "goal": 0 | null (found from the extent), "reel": true,
   "start": s, "end": s,                                 game-video seconds (as every time below)
   "replay": {"a": s, "b": s, "speed": 0.5, "sound": "continue" | "slowed" | "off"} | null,
                                                         slow motion after the clip (highlights)
   "slow": [[a, b, 0.5], [a, b, 0.25, "off"], ...],      stretches of the clip itself in slow motion
                                                         (sound slowed, or "off": silent)
   "freeze": [[t, seconds], ...],                        freeze frames
   "overlays": [{"type": "players" | "lines" | "area" | "ball", "from": s, "to": s, ...},
                {"type": "lower", "from": s, "to": s, "player": "22" | "text": "...", "replay": true}],
                                                         (lower: name + number from the roster, or a text)
   "board": "video" | "inset" | "board", "board_pos": "top" | ..., (tactics board)
   "lang": "none" (default, 0.5.6) | "de" | "en" (tags REPLAY / ZEITLUPE / STANDBILD, or none at all),
   "scoreboard": true, "replay_scoreboard": true (also during the replay),
   "scoreboard_in": true, "scoreboard_out": true (false: no slide-in at the start / slide-out at the end),
   "replay_camera": null | "main" | "alt...",
   "framing": {"16:9": {"mode": "auto" | "rink" | "keys", "camera": null | "alt...",
                        "keys": {"main": [{"t", "cx", "cy", "h"}], "alt": [...]}},
               "9:16": {...}, "1:1": {...}, "4:5": {...}}}

Keyframes: rectangles in the camera's picture (normalized center and height), per format and per
camera, so a clip can be framed 16:9 on the main camera and 9:16 on an extra camera. A fixed
camera is one keyframe; "rink" (16:9 only) the whole rink in one picture.

The first read builds the list from the files of earlier versions (edit/reel.json or one clip per
goal, edit/portrait.json, edit/tactics.json); those files stay as they are.
"""
import secrets

LANGS = ("de", "en", "none")
SOUNDS = ("continue", "slowed", "off")
VERSION = 6               # 0.5.3: lower thirds are timeline overlays (before: "lower" / "scorer" per clip)

FORMATS = {"16:9": (1920, 1080), "9:16": (1080, 1920), "1:1": (1080, 1080), "4:5": (1080, 1350)}
MODES = {"16:9": ("auto", "rink", "keys"), "9:16": ("auto", "keys"), "1:1": ("auto", "keys"), "4:5": ("auto", "keys")}
OLD_FORMAT = {"horizontal": "16:9", "vertical": "9:16"}


def fmt_of(f):
    f = OLD_FORMAT.get(f, f) or "16:9"
    if f not in FORMATS:
        raise ValueError(f"unknown format {f!r} (16:9, 9:16, 1:1, 4:5)")
    return f


def new_id(taken=()):
    while True:
        i = "c" + secrets.token_hex(3)
        if i not in taken:
            return i


def r3(v):
    return round(float(v), 3)


# ---------------------------------------------------------------------------- reading

_migrated = {}


def load(game, gs=None):
    """the clips (migrated from the older files on the first read; not written until saved)"""
    if game.exists("clipset"):
        d = game.read_json("clipset")
        cl = d.get("clips", [])
        if int(d.get("version", 5)) < VERSION:
            gs = gs if gs is not None else _gs(game)
            cl = [upgrade(c, gs) for c in cl]
        return [clean(c) for c in cl], True
    import copy
    key = (str(game.dir), tuple(game.path(k).stat().st_mtime if game.exists(k) else 0
                                for k in ("reel", "clip_list", "portrait", "tactics", "clock", "flash", "shots")))
    if key not in _migrated:
        _migrated[key] = migrate(game, gs)
    return copy.deepcopy(_migrated[key]), False


def framing(c, fmt):
    """the clip's framing in this format: mode, camera (None = main), the keyframes of that camera"""
    f = (c.get("framing") or {}).get(fmt) or {}
    mode = f.get("mode") or "auto"
    if mode not in MODES[fmt]:
        mode = "auto"
    cam = f.get("camera") or None
    keys = sorted(((f.get("keys") or {}).get(cam or "main") or []), key=lambda k: k["t"])
    if mode == "keys" and not keys:
        mode = "auto"
    return {"mode": mode, "camera": cam, "keys": keys if mode == "keys" else None}


def pieces(c):
    """the clip's own time in order: ("play", a, b, speed, silent) and ("hold", t, seconds)"""
    a0, b0 = float(c["start"]), float(c["end"])
    slow = sorted((max(a0, float(x[0])), min(b0, float(x[1])), float(x[2]), len(x) > 3 and x[3] == "off")
                  for x in c.get("slow") or [] if float(x[1]) > float(x[0]))
    cuts = sorted({a0, b0, *[x for a, b, _, _ in slow for x in (a, b) if a0 < x < b0],
                   *[float(t) for t, _ in c.get("freeze") or [] if a0 < float(t) < b0]})
    holds = sorted((min(max(float(t), a0), b0), float(s)) for t, s in c.get("freeze") or [] if float(s) > 0)
    out = []
    for a, b in zip(cuts, cuts[1:]):
        for t, s in holds:
            if abs(t - a) < 1e-6:
                out.append(("hold", t, s))
        if b - a > 1e-3:
            v, q = next(((v, q) for x, y, v, q in slow if x - 1e-6 <= a and b <= y + 1e-6), (1.0, False))
            out.append(("play", a, b, max(0.05, min(1.0, v)), q))
    for t, s in holds:
        if abs(t - b0) < 1e-6:
            out.append(("hold", t, s))
    return out


def out_length(c, replay=True):
    n = 0.0
    for p in pieces(c):
        n += p[2] if p[0] == "hold" else (p[2] - p[1]) / p[3]
    rp = c.get("replay")
    if replay and rp:
        n += (rp["b"] - rp["a"]) / (rp.get("speed") or 0.5)
    return n


def clean(c, taken=()):
    """a clip as saved: known keys, numbers rounded, times inside sensible bounds"""
    c = dict(c)
    out = {"id": c.get("id") or new_id(taken), "start": r3(c["start"]), "end": r3(max(float(c["end"]), float(c["start"]) + 0.5))}
    for k in ("name", "replay_camera", "board_pos"):
        if c.get(k):
            out[k] = str(c[k])
    out["lang"] = c.get("lang") if c.get("lang") in LANGS else "none"     # 0.5.6: no labels unless chosen
    out["goal"] = c.get("goal") if isinstance(c.get("goal"), int) else None
    out["reel"] = c.get("reel", True) is not False
    rp = c.get("replay")
    if isinstance(rp, (list, tuple)) and len(rp) == 2:
        rp = {"a": rp[0], "b": rp[1], "speed": c.get("speed") or 0.5}
    out["replay"] = {"a": r3(rp["a"]), "b": r3(max(float(rp["b"]), float(rp["a"]) + 0.3)),
                     "speed": float(rp.get("speed") or 0.5)} if isinstance(rp, dict) else None
    if out["replay"] and rp.get("sound") in SOUNDS:
        out["replay"]["sound"] = rp["sound"]
    out["slow"] = [[r3(x[0]), r3(x[1]), round(float(x[2]), 3)] + (["off"] if len(x) > 3 and x[3] == "off" else [])
                   for x in c.get("slow") or [] if float(x[1]) > float(x[0])]
    out["freeze"] = [[r3(t), round(float(s), 2)] for t, s in c.get("freeze") or [] if float(s) > 0]
    out["overlays"] = [_overlay(o, c) for o in c.get("overlays") or [] if o.get("type")]
    if c.get("board") in ("inset", "board"):
        out["board"] = c["board"]
    for k in ("scoreboard", "replay_scoreboard", "scoreboard_in", "scoreboard_out"):   # per clip (0.5.4, 0.5.5)
        if c.get(k) is False:
            out[k] = False
    fr = {}
    for f, v in (c.get("framing") or {}).items():
        if f not in FORMATS or not isinstance(v, dict):
            continue
        keys = {cam: [{"t": r3(k["t"]), "cx": round(float(k["cx"]), 5), "cy": round(float(k["cy"]), 5),
                       "h": round(float(k["h"]), 5)} for k in sorted(ks, key=lambda k: k["t"])]
                for cam, ks in (v.get("keys") or {}).items() if ks}
        e = {"mode": v.get("mode") if v.get("mode") in MODES[f] else "auto"}
        if v.get("camera") and v["camera"] != "main":
            e["camera"] = v["camera"]
        if keys:
            e["keys"] = keys
        fr[f] = e
    out["framing"] = fr
    return out


def _overlay(o, c):
    o = dict(o, **{"from": r3(o.get("from", c["start"])), "to": r3(o.get("to", c["end"]))})
    if o["type"] == "lower":
        o = {k: o[k] for k in ("type", "from", "to") } | (
            {"text": str(o["text"])[:80]} if o.get("text") is not None and not o.get("player")
            else {"player": str(o.get("player") or "")}) | ({"replay": True} if o.get("replay") else {})
    return o


def _gs(game):
    from ..render.state import GameState
    try:
        return GameState(game)
    except (OSError, ValueError, KeyError):
        return None


def lowers(c):
    return [o for o in c.get("overlays") or [] if o.get("type") == "lower"]


def upgrade(c, gs):
    """a clip of 0.5.0 – 0.5.2 (or older): its lower third ("lower" / "scorer" / the goal's scorer)
    becomes a lower-third overlay on the timeline: from 1 s after the goal (else the start) to
    the end, and during the replay, as the export showed it before"""
    c = dict(c)
    lower, scorer = c.pop("lower", True), c.pop("scorer", None)
    if lower is False or lowers(c):
        return c
    a, b = float(c["start"]), float(c["end"])
    gi = None
    if gs is not None:
        gt = [f / gs.fps for f in gs.goal_frames()]
        gi = next((i for i, t in enumerate(gt) if a - 0.01 <= t <= b + 0.5), None)
    num = str(scorer) if scorer else (gs.scorer.get(gi) or [None])[0] if gs is not None and gi is not None else None
    if not num:
        return c
    t0 = min(gs.goal_frames()[gi] / gs.fps + 1.0, b - 0.5) if gi is not None else a
    c["overlays"] = list(c.get("overlays") or []) + [{"type": "lower", "from": max(a, t0), "to": b,
                                                      "player": num, "replay": True}]
    return c


def save(game, clips, gs=None):
    from ..ui.tools import save as save_file
    taken, out = set(), []
    for c in clips:
        c = clean(c, taken)
        if c["id"] in taken:
            c["id"] = new_id(taken)
        taken.add(c["id"])
        out.append(c)
    if gs is not None:
        assign_goals(out, gs)
    save_file(game, "clipset", {"version": VERSION, "clips": out})
    return out


def assign_goals(clips, gs):
    """the goal inside each clip's extent (for the lower third and the clip's name)"""
    if gs is None:
        return clips
    gt = [f / gs.fps for f in gs.goal_frames()]
    for c in clips:
        c["goal"] = next((i for i, t in enumerate(gt) if c["start"] - 0.01 <= t <= c["end"] + 0.5), None)
    return clips


# ---------------------------------------------------------------------------- older files

def from_legacy(c, i=0):
    """a highlight clip of 0.4.0 (edit/reel.json; also the clips of its data files)"""
    cam = c.get("camera") if c.get("camera") not in (None, "", "main") else None
    out = {"id": c.get("id"), "name": c.get("name"), "goal": c.get("goal"), "reel": c.get("reel", True),
           "start": c["start"], "end": c["end"],
           "replay": {"a": c["replay"][0], "b": c["replay"][1], "speed": c.get("speed") or 0.5} if c.get("replay") else None,
           "scorer": c.get("scorer"), "lower": c.get("lower", True), "scoreboard": c.get("scoreboard", True),
           "replay_camera": c.get("replay_camera"),
           "framing": {"16:9": {"mode": "keys" if c.get("keys") else "auto", "camera": cam,
                                "keys": {cam or "main": c["keys"]} if c.get("keys") else {}}}}
    return out


def from_tactics(game, sp, cam=None):
    """a tactics clip of 0.3.x / 0.4.0 (clip seconds -> game seconds; the view -> 16:9 framing)"""
    s0 = float(sp["start"])
    ln = float(sp.get("length", 10))
    from ..render.tactics import overlays_of
    ovs = [dict(o, **{"from": s0 + o["from"], "to": s0 + o["to"]}) for o in overlays_of(sp)]
    v = sp.get("view") or {"mode": "static", "look": [30, 10], "fov": 60}
    fr = {"mode": "auto"}
    if v.get("mode") == "full":
        fr = {"mode": "rink"}
    elif v.get("mode") == "static":
        try:
            from ..render.camera import Camera
            from ..render.tactics import static_view
            cam = cam or Camera.of(game)
            pv = static_view(cam, v.get("look", [20, 10]), v.get("fov", 60))
            cx, cy, h = cam.cam_to_rect(*pv.args, FORMATS["16:9"])
            fr = {"mode": "keys", "keys": {"main": [{"t": s0, "cx": cx, "cy": cy, "h": h}]}}
        except Exception:      # noqa: BLE001 (no camera model here: the automatic camera)
            fr = {"mode": "auto"}
    return {"name": sp.get("name"), "reel": False, "start": s0, "end": s0 + ln, "replay": None,
            "slow": [[s0 + a, s0 + b, v_] for a, b, v_ in sp.get("speed") or []],
            "freeze": [[s0 + t, s] for t, s in sp.get("freeze") or []], "overlays": ovs,
            "board": sp.get("output", "video"), "board_pos": sp.get("board_pos"), "lang": sp.get("lang", "none"),
            "scoreboard": bool(sp.get("scoreboard")), "lower": False, "framing": {"16:9": fr}}


def migrate(game, gs=None):
    from ..render.reel import all_clips
    from ..render.state import GameState
    if gs is None:
        try:
            gs = GameState(game)
        except (OSError, ValueError, KeyError):    # no clock yet: clips from the files only
            gs = None
    had_reel = game.exists("reel")
    clips = [from_legacy(c, i) for i, c in enumerate(all_clips(game, gs, legacy=True))] if gs or had_reel else []
    assign_goals(clips, gs)
    if game.exists("portrait"):                     # the vertical framing: 9:16 keyframes per goal
        d = game.read_json("portrait")
        view = d.get("view") or "main"
        for e in d.get("goals", []):
            gi = int(e["n"]) - 1
            c = next((x for x in clips if x.get("goal") == gi), None)
            if c is None:
                c = {"start": e["start"], "end": e["end"], "goal": gi, "reel": e.get("include", True), "replay": None}
                clips.append(c)
            elif not had_reel:                     # no hand-made reel: the vertical clip's extent and slow motion
                c["start"], c["end"] = e["start"], e["end"]
            if (not had_reel or c.get("replay") is None) and e.get("slomo"):
                c["replay"] = {"a": e["slomo"][0], "b": e["slomo"][1], "speed": e.get("slomo_speed") or 0.5}
            if e.get("replay_camera") and not c.get("replay_camera"):
                c["replay_camera"] = e["replay_camera"]
            keys = {k: v for k, v in (e.get("keys_by_view") or {}).items() if v}
            if e.get("keys"):
                keys[view] = e["keys"]
            c.setdefault("framing", {})["9:16"] = {"mode": "keys" if keys.get(view) else "auto",
                                                   "camera": None if view == "main" else view, "keys": keys}
            if e.get("lower") is False:
                c["lower"] = False
    if game.exists("tactics"):
        cam = None
        try:
            from ..render.camera import Camera
            cam = Camera.of(game)
        except Exception:      # noqa: BLE001
            pass
        for sp in game.read_json("tactics").get("clips") or []:
            clips.append(from_tactics(game, sp, cam))
    taken, out = set(), []
    for c in clips:
        c = clean(upgrade(c, gs), taken)
        taken.add(c["id"])
        out.append(c)
    return assign_goals(out, gs)


def legacy(c, fmt="16:9"):
    """the 0.4.0 shape of a clip (full game with replays, the export lists)"""
    f = framing(c, fmt)
    rp = c.get("replay")
    return {"start": c["start"], "end": c["end"], "replay": [rp["a"], rp["b"]] if rp else None,
            "speed": (rp or {}).get("speed") or 0.5, "goal": c.get("goal"), "name": c.get("name"),
            "reel": c.get("reel", True), "camera": f["camera"], "replay_camera": c.get("replay_camera"),
            "scorer": next((o.get("player") for o in lowers(c) if o.get("player")), None),
            "lower": bool(lowers(c)), "keys": f["keys"], "id": c.get("id")}
