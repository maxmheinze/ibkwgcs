"""Quality report after a run (the "morning report"): a few plain checks per stage that say where a
person should look first. Each check is independent: a missing file skips it, an error in one
never breaks the report. Saved to reports/quality.json, shown in the GUI and by `gcs report`."""
import datetime as dt
import gzip
import json

import numpy as np
import pandas as pd

from .settings import game_fps

OK, LOOK, BAD = "ok", "look", "bad"


def _periods(game):
    return [(p["start_frame"], p["end_frame"]) for p in game.read_json("periods")["periods"]]


def _in_periods(frames, per):
    m = np.zeros(len(frames), bool)
    for a, b in per:
        m |= (frames >= a) & (frames < b)
    return m


def check_periods(game):
    per = _periods(game)
    want = (game.settings().get("periods") or {}).get("count", 2)
    fps = game_fps(game)
    mins = [round((b - a) / fps / 60, 1) for a, b in per]
    lvl = OK if len(per) == want else BAD
    return [("Setup", "Play periods", f"{len(per)} ({', '.join(f'{m} min' for m in mins)})", lvl,
             "" if lvl == OK else f"the game settings say {want}: check the play periods tool")]


def check_people(game):
    """people tracked on the rink per frame in play (the tracker keeps only boxes inside the rink
    outline): 10-16 players + 2 referees expected, a few more with substitutions at the boards"""
    per = _periods(game)
    t = pd.read_csv(game.path("tracks"), usecols=["frame"])
    t = t[_in_periods(t.frame.to_numpy(), per)]
    k = len(t) / max(sum(b - a for a, b in per), 1)
    lvl = OK if 9 <= k <= 18 else LOOK
    return [("Tracking", "People on the rink per frame (in play)", f"{k:.1f}", lvl,
             "" if lvl == OK else "expected 12-14 (players + referees): check the rink corners")]


def check_tracks(game):
    t = pd.read_csv(game.path("tracks"), usecols=["frame", "track_id"])
    fps = game_fps(game)
    ln = t.groupby("track_id").size() / fps
    return [("Tracking", "Tracks", f"{len(ln)}, median {ln.median():.1f} s, {int((ln >= 10).sum())} of 10 s or more", OK, "")]


def check_team(game):
    out = []
    d = game.read_json("team_groups")
    if d.get("needs_check"):
        out.append(("Teams", "Color groups", "not every group could be named", LOOK, "open Color groups and name them"))
    tm = pd.read_csv(game.path("team"))
    share = tm.groupby("team").frames.sum() / tm.frames.sum()
    us, them = share.get("us", 0), share.get("them", 0)
    lvl = OK if us > 0.15 and them > 0.15 and abs(us - them) < 0.25 else LOOK
    out.append(("Teams", "Share of player time: us / them", f"{us:.0%} / {them:.0%}", lvl,
                "" if lvl == OK else "the two teams should be about equal: check the color groups"))
    return out


def check_ids(game):
    a = pd.read_csv(game.path("assign"), dtype={"label": str}).fillna({"label": "", "switch": ""})
    ours = a[a.label.str.fullmatch(r"\d+") & (a.label != "00")]
    sure = ours[ours.p >= 0.9].seconds.sum() / max(ours.seconds.sum(), 1e-9)
    # what the ID check shows first (as the old review tool): no number found, two players in
    # one track, or a suspected switch; 2 s or more
    unsure = a[(a.seconds >= 2) & (a.label.isin(["?", "x"]) | (a.switch != ""))]
    done = 0
    if game.exists("review"):
        dec = game.read_json("review").get("decisions", {})
        done = sum(str(t) in dec for t in unsure.track_id)
    lvl = OK if sure >= 0.6 else LOOK
    out = [("Player IDs", "Our player time with a sure number", f"{sure:.0%}", lvl,
            "" if lvl == OK else "many unsure tracks: the ID check takes longer")]
    left = len(unsure) - done
    out.append(("Player IDs", "Tracks to check (2 s or more)", f"{left} of {len(unsure)}" if done else f"{len(unsure)}",
                OK if left == 0 else LOOK, "" if left == 0 else "open Check player IDs (filter: unsure, not checked yet)"))
    return out


def check_clock(game):
    c = game.read_json("clock")
    out = []
    mins = (game.settings().get("periods") or {}).get("minutes", 20)
    secs = [p.get("game_seconds", 0) for p in c["periods"]]
    off = [abs(s - mins * 60) for s in secs]
    lvl = OK if max(off, default=0) <= 15 else LOOK
    out.append(("Clock", "Game time per period", ", ".join(f"{s / 60:.1f} min" for s in secs), lvl,
                "" if lvl == OK else f"expected {mins} min: check the scoreboard area and the clock stops"))
    goals = c.get("goals", [])
    own, opp = sum(g["team"] == "own" for g in goals), sum(g["team"] == "opp" for g in goals)
    score = None
    if game.exists("flash"):
        score = game.read_json("flash").get("score")
    score = score or game.settings().get("score")
    if score:
        want = tuple(int(x) for x in str(score).split(":"))
        lvl = OK if (own, opp) == want else BAD
        out.append(("Clock", "Goals found / result", f"{own}:{opp} / {score}", lvl,
                    "" if lvl == OK else "open Clock stops and goals"))
    if c.get("reader") == "none" and not c.get("reviewed"):     # 0.7.0: no scoreboard: every stop is marked by hand
        out.append(("Clock", "No scoreboard in the picture", "stops not marked yet", BAD,
                    "mark every stop (goals, timeouts, penalties) in Clock stops and goals"))
    elif not c.get("reviewed"):
        out.append(("Clock", "Stops checked", "not yet", LOOK, "open Clock stops and goals"))
    return out


def check_ball(game):
    per = _periods(game)
    with gzip.open(game.path("ball_det"), "rt") as fh:
        d = pd.read_csv(fh, usecols=["frame"])
    f = np.unique(d.frame.to_numpy())
    n = sum(b - a for a, b in per)
    k = _in_periods(f, per).sum() / max(n, 1)
    lvl = OK if k >= 0.5 else LOOK
    return [("Ball", "Frames with a ball candidate (in play)", f"{k:.0%}", lvl,
             "" if lvl == OK else "few: the ball data (passes, possession) will be thin; the ball detector may not "
                                 "see well in this hall: improve it in This computer > Networks")]


CHECKS = [("periods", check_periods), ("tracks", check_people), ("tracks", check_tracks),
          ("team", check_team), ("assign", check_ids), ("clock", check_clock), ("ball_det", check_ball)]


def quality(game, save=True):
    rows = []
    for key, fn in CHECKS:
        if not game.exists(key):
            continue
        try:
            rows += [dict(area=a, check=c, value=v, level=lv, hint=h) for a, c, v, lv, h in fn(game)]
        except Exception as e:      # noqa: BLE001 - one broken check never breaks the report
            rows.append(dict(area=key, check="(check failed)", value=f"{type(e).__name__}: {e}", level=LOOK, hint=""))
    rep = {"at": dt.datetime.now().isoformat(timespec="seconds"), "checks": rows}
    if save:
        p = game.out("reports", "quality.json")
        p.write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    return rep


def text(rep):
    mark = {OK: "✓", LOOK: "!", BAD: "✗"}
    lines, area = [], None
    for r in rep["checks"]:
        if r["area"] != area:
            area = r["area"]
            lines.append(area)
        lines.append(f"  {mark[r['level']]} {r['check']}: {r['value']}" + (f"  ({r['hint']})" if r["hint"] else ""))
    return "\n".join(lines)
