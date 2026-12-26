"""Possession and passes per player, per line and per team from the ball events (port of
ball_stats.py; same numbers):

  per player (ours)  possession time / count, pass attempts (played away: "launched"), completed
                     (one-touch included), completion % (all / without unsure hand-overs), failed
                     to the opponent / out, lost in possession, balls won, passes received, blocks
  per line           the same summed over the line's skaters, plus our share of the controlled
                     ball time while the line was on the rink (>= 3 of its skaters, clock running)
  per team           possession time, pass attempts, completed

Output ball/players.csv, ball/lines.csv, ball/teams.csv.
"""
import numpy as np
import pandas as pd

from ..clock.model import GameClock
from ..data import lineup as LU

PASS_KINDS = ["pass", "one_touch_pass"]
ATTEMPT_KINDS = ["pass", "one_touch_pass", "lost", "out"]


def load(game):
    def r(n):
        return pd.read_csv(game.path("ball_events") / f"{n}.csv",
                           dtype={"player": str, "from": str, "to": str, "blocked_by": str})
    return r("controls"), r("touches"), r("passes")


def player_table(ctl, tch, pas, fps, team="own"):
    rows = []
    players = sorted(set(ctl[ctl.team == team].player) | set(pas[pas.from_team == team]["from"]),
                     key=lambda p: (len(p), p))
    for p in players:
        c = ctl[ctl.player == p]
        out_ = pas[pas["from"] == p]
        att = out_[out_.launched & out_.kind.isin(ATTEMPT_KINDS)]
        comp = att[att.kind.isin(PASS_KINDS)]
        sure = att[~att.unsure]
        rows.append({
            "player": p,
            "possession_s": round((c.f1 - c.f0).sum() / fps, 1),
            "possessions": len(c),
            "pass_attempts": len(att),
            "completed": len(comp),
            "completion_pct": round(100 * len(comp) / len(att)) if len(att) else None,
            "completion_pct_sure": (round(100 * sure.kind.isin(PASS_KINDS).sum() / len(sure)) if len(sure) else None),
            "one_touch": int((comp.kind == "one_touch_pass").sum()),
            "failed_to_opp": int((att.kind == "lost").sum()),
            "failed_out": int((att.kind == "out").sum()),
            "lost_in_possession": int(((out_.kind == "lost") & ~out_.launched).sum()),
            "balls_won": int(((pas.to == p) & (pas.kind == "lost")).sum()),
            "passes_received": int(((pas.to == p) & pas.kind.isin(PASS_KINDS)).sum()),
            "blocks": int(((tch.player == p) & (tch.cls == "block")).sum()),
        })
    return pd.DataFrame(rows)


def running_frames(clock):
    return np.concatenate([np.arange(f0, f1) for q in clock.periods for f0, f1, _ in q["running"]])


def lines_on(shifts, lines, frames):
    """per frame: index of the line on the rink (>= 3 of its skaters on) or -1"""
    lo = LU.line_of(lines)
    gk = set(LU.goalies(lines))
    f0, f1 = frames.min(), frames.max() + 1
    cnt = np.zeros((max(lo.values()) + 1, f1 - f0 + 1), int)
    for r in shifts.itertuples():
        p = str(r.player)
        if p in gk or p not in lo:
            continue
        a, b = max(int(r.start_frame), f0), min(int(r.end_frame), f1)
        if b > a:
            cnt[lo[p], a - f0] += 1
            cnt[lo[p], b - f0] -= 1
    cnt = np.cumsum(cnt, axis=1)[:, frames - f0]
    return np.where(cnt.max(0) >= 3, cnt.argmax(0), -1)


def build(ctl, tch, pas, fps, lines=None, shifts=None, frames=None):
    pt = player_table(ctl, tch, pas, fps)
    lt = pd.DataFrame()
    if lines:
        lo = LU.line_of(lines)
        real = [ln for ln in lines if not ln.extra]
        gk = set(LU.goalies(lines))
        nums = set(LU.numbers(lines))
        pt["line"] = pt.player.map(lambda p: "Goalie" if p in gk else (
            real[lo[p]].name if p in lo else ("Rotation" if p in nums else "-")))
        on_line = pd.Series(lines_on(shifts, lines, frames), index=frames)
        owner_team = {}
        for r in ctl.itertuples():
            for f in range(r.f0, r.f1 + 1):
                owner_team[f] = r.team
        rows = []
        for k, ln in enumerate(real):
            q = pt[pt.line == ln.name]
            fr = on_line.index[on_line.to_numpy() == k]
            teams = pd.Series([owner_team.get(f) for f in fr]).dropna()
            att, comp = q.pass_attempts.sum(), q.completed.sum()
            rows.append({"line": ln.name, "on_rink_s": round(len(fr) / fps), "possession_share_pct":
                         round(100 * (teams == "own").mean()) if len(teams) else None,
                         "possession_s": q.possession_s.sum(), "pass_attempts": att, "completed": comp,
                         "completion_pct": round(100 * comp / att) if att else None,
                         "lost_in_possession": q.lost_in_possession.sum(), "balls_won": q.balls_won.sum(),
                         "blocks": q.blocks.sum()})
        lt = pd.DataFrame(rows)
    tt = []
    for team in ("own", "opp"):
        c = ctl[ctl.team == team]
        att = pas[(pas.from_team == team) & pas.launched & pas.kind.isin(ATTEMPT_KINDS)]
        tt.append({"team": team, "possession_s": round((c.f1 - c.f0).sum() / fps),
                   "pass_attempts": len(att), "completed": int(att.kind.isin(PASS_KINDS).sum())})
    tt = pd.DataFrame(tt)
    tot = tt.possession_s.sum()
    tt["possession_pct"] = (100 * tt.possession_s / tot).round() if tot else np.nan
    return pt, lt, tt


def run(game, log=print, **_):
    clock = GameClock.of(game)
    ctl, tch, pas = load(game)
    lines = LU.load(game.path("lineup")) if game.exists("lineup") else None
    sh = pd.read_csv(game.path("shifts"), dtype={"player": str}) if game.exists("shifts") else None
    pt, lt, tt = build(ctl, tch, pas, clock.fps, lines if sh is not None else None, sh, running_frames(clock))
    pt.to_csv(game.out("ball_players"), index=False)
    lt.to_csv(game.out("ball_lines"), index=False)
    tt.to_csv(game.out("ball_teams"), index=False)
    o, x = tt.iloc[0], tt.iloc[1]
    log(f"possession own {o.possession_pct:.0f} % / opp {x.possession_pct:.0f} %; passes completed "
        f"own {o.completed}/{o.pass_attempts}, opp {x.completed}/{x.pass_attempts}")
    return pt, lt, tt
