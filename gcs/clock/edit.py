"""The clock tool (#7): video + zoomed scoreboards + the clock computed from the person's marks
side by side; S / R = "clock stops / runs here", 1-6 = stop type, flash goals / penalties as jump
targets. Port of the ad hoc clock_edit.py the user found very useful (2026-12-20). The clock stops
by itself at the period length when no stop is marked (#7)."""
import datetime as dt
import json
from pathlib import Path

TYPES = ["our goal", "their goal", "timeout", "penalty", "period end", "other"]


def read_json(p, default=None):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def build(old, periods_in, fps, done, period_s=None):
    """old clock dict + [{start_frame, end_frame, events: [{f, kind, type}]}] -> new clock dict"""
    c = dict(old)
    out = []
    for k, p in enumerate(periods_in):
        s, e = int(p["start_frame"]), int(p["end_frame"])
        ev = sorted([x for x in p["events"] if s <= x["f"] <= e], key=lambda x: x["f"])
        running, stops, types = [], [], []
        state, since, stype, t = "stop", s, None, 0.0
        for x in ev:
            if x["kind"] == state:
                continue                                    # duplicate mark: ignored
            if x["kind"] == "run":
                if x["f"] > since:
                    stops.append([since, x["f"]]); types.append(stype)
                state, since = "run", x["f"]
            else:
                if x["f"] > since:
                    running.append([since, x["f"], round(t, 2)])
                    t += (x["f"] - since) / fps
                state, since, stype = "stop", x["f"], x.get("type")
        if state == "run":
            if e > since:
                end = e
                if period_s and t + (e - since) / fps > period_s:      # the clock stops by itself at 20:00
                    end = since + int(round((period_s - t) * fps))
                running.append([since, end, round(t, 2)]); t += (end - since) / fps
                if end < e:
                    stops.append([end, e]); types.append("period end")
        elif e > since:
            stops.append([since, e]); types.append(stype)
        q = dict((old.get("periods") or [{}] * len(periods_in))[k]) if k < len(old.get("periods") or []) else {}
        q.update({"start_frame": s, "end_frame": e, "start_seconds": 0.0, "stops": stops,
                  "running": running, "game_seconds": round(t, 1), "types": types})
        out.append(q)
    c["periods"] = out
    old_goals = old.get("goals") or []
    goals = [{"frame": int(st[0]), "team": "own" if ty == "our goal" else "opp", "period": k + 1}
             for k, q in enumerate(out) for st, ty in zip(q["stops"], q["types"]) if ty in ("our goal", "their goal")]
    goals = sorted(goals + [g for g in old_goals if g.get("no_stop")], key=lambda g: g["frame"])
    scored = {g["frame"]: g["scored"] for g in old_goals if "scored" in g}
    for g in goals:
        if g["frame"] in scored:
            g["scored"] = scored[g["frame"]]
    c["goals"] = goals
    c["fps"] = fps
    c["edited_by"] = "clock tool " + dt.datetime.now().isoformat(timespec="seconds")
    if done:
        c["reviewed"] = True
    return c




def read_json(p, default=None):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def boards_of(game):
    """scoreboard boxes (game-video px, x y w h) to zoom: game setting clock_boards, else the
    found board area"""
    st = game.settings()
    if st.get("clock_boards"):
        return [list(map(int, b)) for b in st["clock_boards"]]
    ba = read_json(game.path("board_area")) if game.exists("board_area") else None
    if ba and ba.get("box"):
        x, y, w, h = ba["box"]
        return [[x - 10, y - 10, w + 20, h + 20]]
    return []


def data(game):
    from ..core.settings import game_fps
    st = game.settings()
    fps = float(game_fps(game))
    fl = read_json(game.path("flash"), {}) if game.exists("flash") else {}
    per = read_json(game.path("periods"), {}).get("periods") or []
    return {"fps": fps, "clock": read_json(game.path("clock"), {}) if game.exists("clock") else {},
            "periods": per, "boards": boards_of(game), "flash_goals": fl.get("goals", []),
            "penalties": fl.get("penalties", []), "period_s": fl.get("period_s") or st["periods"]["minutes"] * 60,
            "types": TYPES, "title": f"{st.get('date') or ''} vs {(st.get('opponent') or {}).get('name') or ''}",
            "src_width": __import__("gcs.core.ffmpeg", fromlist=["probe"]).probe(game.path("video"))["width"]}


def save(game, body):
    import shutil
    from ..core import runner
    from ..core.layout import write_json
    from ..core.settings import game_fps
    p = game.path("clock")
    old = read_json(p, {}) if p.exists() else {}
    if old:
        bak = p.with_name(f"gameclock.json.bak-{dt.datetime.now():%Y%m%d-%H%M%S}")
        if not any(p.parent.glob("gameclock.json.bak-*")) or body.get("backup"):
            shutil.copy2(p, bak)
    st = game.settings()
    c = build(old, body["periods"], float(game_fps(game)), body.get("done"), st["periods"]["minutes"] * 60)
    write_json(p, c)
    if body.get("done"):
        runner.mark_done(game, "stops", "clock tool")
    return {"ok": True, "game_seconds": [q["game_seconds"] for q in c["periods"]], "goals": len(c["goals"])}
