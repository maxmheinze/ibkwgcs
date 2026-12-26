"""Match record entered by hand, for games that are not on Floorballflash: teams, date, venue, periods,
final score, goals (time, team, scorer, assist), penalties and both rosters. Written to
setup/flash.json in the same format as the Floorballflash import ("source": "manual"), so the
scoreboard, scorers, powerplays, rosters, lower thirds, Game Center and graphics read it the same
way. Every goal / penalty is marked "edited", so fetching the game from Floorballflash later keeps
them (gcs.publish.flash.keep_edits).

    save(game, data)   data = {"us": {name, short, color}, "them": {name, short, color},
                               "side": "home" | "away", "date", "time", "venue", "competition",
                               "periods", "minutes", "score" (optional: counted from the goals),
                               "goals": [...], "penalties": [...], "roster": [...], "roster_them": [...]}
    load(game)         the same dict back for the editor (from flash.json and the game settings)
"""
import datetime as dt
import re

from ..core.settings import HEX, SHORT, SettingsError, save_game

ROSTER_TYPES = ("F", "G")


class ManualError(ValueError):
    pass


def _num(v):
    v = str(v if v is not None else "").strip().lstrip("#")
    return v or None


def _roster(rows, where):
    out, seen = [], set()
    for r in rows or []:
        n = _num(r.get("num"))
        name = " ".join(str(r.get("name") or "").split())
        if not n and not name:
            continue
        if n and not re.fullmatch(r"\d{1,3}", n):
            raise ManualError(f"{where}: number {n!r} is not a number")
        if n in seen and n is not None:
            raise ManualError(f"{where}: number {n} twice")
        seen.add(n)
        t = str(r.get("type") or "F").upper()[:1]
        out.append({"num": n, "name": name, "type": t if t in ROSTER_TYPES else "F"})
    return out


def _time(r):
    """game_s from "game_s" (seconds) or "time" ("mm:ss") in the period"""
    if r.get("time") not in (None, ""):
        m = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*", str(r["time"]))
        if not m:
            raise ManualError(f"time {r['time']!r}: use mm:ss")
        return float(int(m.group(1)) * 60 + int(m.group(2)))
    return float(r.get("game_s") or 0)


def build(data, today=None):
    """the editor's dict -> flash.json content (raises ManualError with a readable message)"""
    today = today or dt.date.today().isoformat()
    stamp = f"entered in the Studio {today}"
    us, them = data.get("us") or {}, data.get("them") or {}
    if not (us.get("name") or "").strip() or not (them.get("name") or "").strip():
        raise ManualError("both team names are needed")
    n_per = int(data.get("periods") or 2)
    minutes = float(data.get("minutes") or 20)
    if n_per not in (1, 2, 3) or not 1 <= minutes <= 30:
        raise ManualError("1-3 periods of 1-30 minutes")
    goals, pens = [], []
    for r in data.get("goals") or []:
        team = r.get("team") if r.get("team") in ("own", "opp") else None
        if team is None:
            raise ManualError("every goal needs a team (us / them)")
        per = int(r.get("period") or 1)
        if not 1 <= per <= n_per:
            raise ManualError(f"goal in period {per}: the game has {n_per}")
        gs = _time(r)
        if not 0 <= gs <= minutes * 60:
            raise ManualError(f"goal at {gs / 60:.0f}:{gs % 60:02.0f}: periods are {minutes:g} minutes")
        goals.append({"team": team, "period": per, "game_s": round(gs, 1), "scorer": _num(r.get("scorer")),
                      "assist": _num(r.get("assist")), "penalty_shot": bool(r.get("penalty_shot")),
                      "own_goal": bool(r.get("own_goal")), "empty_net": bool(r.get("empty_net")), "edited": stamp})
    for r in data.get("penalties") or []:
        team = r.get("team") if r.get("team") in ("own", "opp") else None
        if team is None:
            raise ManualError("every penalty needs a team (us / them)")
        per = int(r.get("period") or 1)
        if not 1 <= per <= n_per:
            raise ManualError(f"penalty in period {per}: the game has {n_per}")
        mins = int(r.get("minutes") or 2)
        if mins not in (2, 4, 5, 10, 20, 25):
            raise ManualError(f"penalty of {mins} minutes: 2, 4, 5, 10, 20 or 25")
        pens.append({"team": team, "period": per, "game_s": round(_time(r), 1), "minutes": mins,
                     "player": _num(r.get("player")), "code": (str(r.get("code") or "").strip() or None),
                     "edited": stamp})
    goals.sort(key=lambda x: (x["period"], x["game_s"]))
    pens.sort(key=lambda x: (x["period"], x["game_s"]))
    n_us, n_them = sum(g["team"] == "own" for g in goals), sum(g["team"] == "opp" for g in goals)
    score = str(data.get("score") or "").strip() or (f"{n_us}:{n_them}" if goals else None)
    if score and not re.fullmatch(r"\d+:\d+", score):
        raise ManualError("final score must look like 4:1 (ours:theirs)")
    date = (data.get("date") or "").strip() or None
    if date:
        try:
            dt.date.fromisoformat(date)
        except ValueError as e:
            raise ManualError("date must be YYYY-MM-DD") from e
    side = data.get("side") if data.get("side") in ("home", "away") else "home"
    home, away = (us["name"].strip(), them["name"].strip()) if side == "home" else (them["name"].strip(), us["name"].strip())
    return {
        "source": "manual", "fetched": today, "game_id": None, "state": "entered",
        "date": date, "time": (data.get("time") or "").strip() or None,
        "venue": (data.get("venue") or "").strip() or None, "city": None,
        "competition": (data.get("competition") or "").strip() or None, "competition_id": None, "season": None,
        "home": home, "away": away, "us": side, "score": score,
        "periods": n_per, "period_s": minutes * 60, "team": us["name"].strip(),
        "roster": _roster(data.get("roster"), "our roster"), "roster_them": _roster(data.get("roster_them"), "their roster"),
        "goals": goals, "penalties": pens,
    }


def save(game, data):
    """write flash.json and fill the game settings (teams, date, score, periods) from it"""
    out = build(data)
    us, them = data.get("us") or {}, data.get("them") or {}
    st = game.settings()
    st["us"] = {**(st.get("us") or {}), "name": us["name"].strip(),
                "short": (us.get("short") or "").strip().upper() or None}
    if us.get("color"):
        if not HEX.match(us["color"]):
            raise ManualError("our color must look like #4a1d71")
        st["us"]["color"] = us["color"]
    opp = st["opponent"]
    opp["name"] = them["name"].strip()
    if (them.get("short") or "").strip():
        opp["short"] = them["short"].strip().upper()
    if them.get("color"):
        opp["color"] = them["color"]
    for k, v in (("date", out["date"]), ("score", out["score"])):
        if v:
            st[k] = v
    p = st["periods"]
    if (p["count"], p["minutes"]) != (out["periods"], out["period_s"] / 60):
        p["count"], p["minutes"] = out["periods"], out["period_s"] / 60
        p["we_defend"] = (p["we_defend"] + [p["we_defend"][-1]] * 3)[:p["count"]]
    if st["us"].get("short") and not SHORT.match(st["us"]["short"]):
        raise ManualError("our abbreviation: 2-5 capitals, e.g. IBK")
    try:
        save_game(game.settings_file, st)
    except SettingsError as e:
        raise ManualError(str(e)) from e
    game.write_json("flash", out)
    return out


def load(game):
    """the editor's dict: from a manual (or fetched) flash.json and the game settings"""
    st = game.settings()
    fl = game.read_json("flash") if game.exists("flash") else {}
    from ..core.settings import us as us_names
    name, short = us_names(st, game.config)
    mm = lambda s: f"{int(s // 60):02d}:{int(s % 60):02d}"   # noqa: E731
    return {
        "source": fl.get("source"),
        "us": {"name": fl.get("team") or name, "short": short, "color": (st.get("us") or {}).get("color") or ""},
        "them": {"name": st["opponent"].get("name") or "", "short": st["opponent"].get("short") or "",
                 "color": st["opponent"].get("color") or "#8a8a8a"},
        "side": fl.get("us") or "home", "date": fl.get("date") or st.get("date") or "", "time": fl.get("time") or "",
        "venue": fl.get("venue") or "", "competition": fl.get("competition") or "",
        "periods": fl.get("periods") or st["periods"]["count"],
        "minutes": (fl.get("period_s") or st["periods"]["minutes"] * 60) / 60,
        "score": fl.get("score") or st.get("score") or "",
        "goals": [{**g, "time": mm(g.get("game_s") or 0)} for g in fl.get("goals") or []],
        "penalties": [{**p, "time": mm(p.get("game_s") or 0)} for p in fl.get("penalties") or []],
        "roster": fl.get("roster") or [], "roster_them": fl.get("roster_them") or [],
    }
