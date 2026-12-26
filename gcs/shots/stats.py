"""Shot numbers per player from the tagged shots (port of shot_stats.py, table part; the shot
map is a media export now).

Per player: own shots (attempts, on goal, goals, wide incl. post, blocked, on goal %, goals per
shot on goal) and, with shifts, everything while on the rink: attempts / on goal / goals /
blocked / wide for and against with on goal % and blocked %, shares (50 % = even), differences,
shooting % and save % on the rink and their sum (pdo), rates per 10 minutes, and the player's
share of our attempts / shots on goal. On goal = saved + goal.

Output shots/players.csv.
"""
import json

import numpy as np
import pandas as pd

from ..data import lineup as LU

ON = ["saved", "goal"]


def load_shots(game_or_path):
    if hasattr(game_or_path, "path"):
        from .load import load
        sh = pd.DataFrame(load(game_or_path))
    else:
        with open(game_or_path, encoding="utf-8") as fh:
            sh = pd.DataFrame(json.load(fh)["shots"])
    sh = sh[sh.outcome.notna()].copy()
    sh["on"] = sh.outcome.isin(ON)
    return sh


def summary(sh, goalie=True):
    """{team: {shots, on_goal, goals, wide, post, blocked}} and our goalie's saves (None without goalies)"""
    out = {}
    for team in ("own", "opp"):
        d = sh[sh.team == team]
        out[team] = {"shots": len(d), "on_goal": int(d.on.sum()), "goals": int((d.outcome == "goal").sum()),
                     "wide": int((d.outcome == "wide").sum()), "post": int((d.outcome == "post").sum()),
                     "blocked": int((d.outcome == "blocked").sum())}
    o = out["opp"]
    out["save_pct"] = (o["on_goal"] - o["goals"]) / o["on_goal"] if o["on_goal"] and goalie else None
    return out


def player_table(sh, shifts=None, lines=None):
    own = sh[sh.team == "own"]
    rows = own.groupby("shooter").agg(shots=("frame", "size"), on_goal=("on", "sum"),
                                      goals=("outcome", lambda s: int((s == "goal").sum())),
                                      wide=("outcome", lambda s: int(s.isin(["wide", "post"]).sum())),
                                      blocked=("outcome", lambda s: int((s == "blocked").sum())))
    rows["on_goal_pct"] = (rows.on_goal / rows.shots.where(rows.shots > 0)).round(3)
    rows["goals_per_on_goal"] = (rows.goals / rows.on_goal.where(rows.on_goal > 0)).round(3)
    if shifts is not None:
        s = shifts
        kinds = {"att": None, "on": ON, "goals": ["goal"], "blocked": ["blocked"], "wide": ["wide", "post"]}
        fa, toi = {}, s.groupby("player").length_s.sum()
        for r in s.itertuples():
            m = (sh.frame >= r.start_frame) & (sh.frame < r.end_frame)
            d = fa.setdefault(r.player, {})
            for side, team in (("for", "own"), ("against", "opp")):
                x = sh[m & (sh.team == team)]
                for k, o in kinds.items():
                    d[f"{k}_{side}"] = d.get(f"{k}_{side}", 0) + int(len(x) if o is None else x.outcome.isin(o).sum())
        allp = sorted(set(rows.index) | set(fa), key=lambda x: int(x) if str(x).isdigit() else 999)
        rows = rows.reindex(allp)
        for c in ("shots", "on_goal", "goals", "wide", "blocked"):
            rows[c] = rows[c].fillna(0).astype(int)
        F = pd.DataFrame.from_dict(fa, orient="index").reindex(allp).fillna(0).astype(int)

        def pct(a, b):
            return (a / b.where(b > 0)).round(3)
        o = pd.DataFrame(index=allp)
        o["time_played_min"] = (toi.reindex(allp) / 60).round(1)
        for side in ("for", "against"):
            o[f"attempts_{side}"] = F[f"att_{side}"]
            o[f"on_goal_{side}"] = F[f"on_{side}"]
            o[f"goals_{side}"] = F[f"goals_{side}"]
            o[f"blocked_{side}"] = F[f"blocked_{side}"]
            o[f"wide_{side}"] = F[f"wide_{side}"]
            o[f"on_goal_pct_{side}"] = pct(F[f"on_{side}"], F[f"att_{side}"])
            o[f"blocked_pct_{side}"] = pct(F[f"blocked_{side}"], F[f"att_{side}"])
        o["attempts_share"] = pct(F.att_for, F.att_for + F.att_against)
        o["on_goal_share"] = pct(F.on_for, F.on_for + F.on_against)
        o["goals_share"] = pct(F.goals_for, F.goals_for + F.goals_against)
        o["attempts_diff"] = F.att_for - F.att_against
        o["on_goal_diff"] = F.on_for - F.on_against
        o["shooting_pct_on_rink"] = pct(F.goals_for, F.on_for)
        o["save_pct_on_rink"] = (1 - pct(F.goals_against, F.on_against)).round(3)
        o["pdo"] = (o.shooting_pct_on_rink + o.save_pct_on_rink).round(3)
        t10 = (toi.reindex(allp) / 600).where(lambda x: x > 0)
        for c in ("attempts_for", "attempts_against", "on_goal_for", "on_goal_against"):
            o[f"{c}_per10"] = (o[c] / t10).round(2)
        o["own_attempts_per10"] = (rows.shots / t10).round(2)
        o["share_of_attempts_for"] = pct(rows.shots, F.att_for)
        o["share_of_on_goal_for"] = pct(rows.on_goal, F.on_for)
        rows = rows.join(o)
    if lines:
        ln = LU.line_name(lines)
        rows.insert(0, "line", [ln.get(x, "") for x in rows.index])
    rows.index.name = "shooter"
    return rows


def run(game, log=print, **_):
    sh = load_shots(game)
    shifts = pd.read_csv(game.path("shifts"), dtype={"player": str}) if game.exists("shifts") else None
    lines = LU.load(game.path("lineup")) if game.exists("lineup") else None
    rows = player_table(sh, shifts, lines)
    rows.to_csv(game.out("shot_players"))
    from ..core.settings import play
    s = summary(sh, play(game)["goalie"])
    log(f"own {s['own']['shots']} shots ({s['own']['on_goal']} on goal, {s['own']['goals']} goals), "
        f"opp {s['opp']['shots']} ({s['opp']['on_goal']}, {s['opp']['goals']})"
        + (f"; our goalie {s['save_pct']:.1%} saves" if s["save_pct"] is not None else ""))
    return rows
