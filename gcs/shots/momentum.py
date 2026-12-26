"""Momentum over the game: who is pushing right now (after Opta's match momentum; port of
momentum.py).

Every 10 s of game clock (stoppages do not count), per team:
  threat = max(xG of its shots in the window, its best possession value in the window)
  possession value (PV) = expected xG of the same team's shots within the next 10 s, given it
  controls the live ball at that distance from the attacked goal (fit_pv() on games with ball
  data; shipped: gcs/assets/momentum_pv.json from two 2026 games).
pressure = threats fading with a half-life (60 s; reset at every period start);
momentum = pressure us - pressure opponent (positive = we are on top). Without ball data: shots only.

Output shots/momentum.csv: period, t (game s at the window end), own_/opp_ shot, poss, threat,
own, opp (pressure), diff.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..clock.model import GameClock
from ..core.settings import normalise_xy, period_seconds

DT = 10.0
PV_FILE = Path(__file__).resolve().parent.parent / "assets" / "momentum_pv.json"
PV_EDGES = [0, 5, 8, 11, 15, 20, 30, 45]
PV_HORIZON = 10.0


def load_pv(config=None):
    if config is not None:
        p = Path(config.dir) / "momentum_pv.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return json.loads(PV_FILE.read_text(encoding="utf-8"))


def controls(possession, path, clock, st):
    """controlled live-ball frames: team, period, game_s, distance to the attacked goal"""
    pos = possession[possession.team.isin(["own", "opp"]) & ~possession.dead.astype(bool)]
    d = pos.merge(path[["frame", "x_m", "y_m"]], on="frame", how="inner").dropna(subset=["x_m", "y_m"]).copy()
    per_f = clock.display(d.frame.to_numpy())[1]
    x, y = normalise_xy(st, d.x_m, d.y_m, per_f)
    own = (d.team == "own").values
    from ..core.geometry import dims
    D = dims(st)
    xa, ya = np.where(own, x, D.L - x), np.where(own, y, D.W - y)
    d["dist"] = np.hypot(xa - D.GX[0], ya - D.GY)
    per, gs = clock.game_time(d.frame.values)
    d["period"], d["game_s"] = per, gs
    d = d[(d.period > 0) & np.isfinite(d.game_s)]
    return d[["team", "period", "game_s", "dist"]].reset_index(drop=True)


def _decreasing(y, w):
    """pool adjacent violators: weighted non-increasing fit"""
    blocks = [[v, wt, 1] for v, wt in zip(y, w)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] < blocks[i + 1][0]:
            a, b = blocks[i], blocks[i + 1]
            blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / (a[1] + b[1]), a[1] + b[1], a[2] + b[2]]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    return np.concatenate([[v] * n for v, _, n in blocks])


def fit_pv(pairs):
    """pairs: [(controls table, shots table with team, period, game_s, xg)] -> PV dict"""
    allc = []
    for c, s in pairs:
        v = np.zeros(len(c))
        for r in s.itertuples():
            dt = r.game_s - c.game_s.values
            v[(c.team.values == r.team) & (c.period.values == r.period) & (dt > 0) & (dt <= PV_HORIZON)] += r.xg
        allc.append(c.assign(v=v))
    c = pd.concat(allc)
    rows = []
    for a, b in zip(PV_EDGES[:-1], PV_EDGES[1:]):
        m = (c.dist >= a) & (c.dist < b)
        rows.append((float(c.dist[m].mean()), float(c.v[m].mean()), int(m.sum())))
    x, y, n = map(np.array, zip(*rows))
    return {"horizon_s": PV_HORIZON, "dist": [round(v, 2) for v in x],
            "pv": [round(float(v), 4) for v in _decreasing(y, n)], "raw": [round(float(v), 4) for v in y],
            "frames": [int(v) for v in n]}


def threats(s, c, pv, period_s):
    """per 10 s window and team: shot xG, best PV, threat = max of the two"""
    rows = []
    for p in sorted(s.period.unique()):
        T = np.arange(DT, period_s + DT / 2, DT)
        for team in ("own", "opp"):
            e = s[(s.team == team) & (s.period == p)]
            k = np.clip(np.ceil(e.game_s.values / DT).astype(int) - 1, 0, len(T) - 1)
            sx = np.zeros(len(T))
            np.add.at(sx, k, e.xg.values)
            px = np.zeros(len(T))
            if c is not None:
                cc = c[(c.team == team) & (c.period == p)]
                k = np.clip(np.ceil(cc.game_s.values / DT).astype(int) - 1, 0, len(T) - 1)
                np.maximum.at(px, k, np.interp(cc.dist.values, pv["dist"], pv["pv"]))
            rows.append(pd.DataFrame({"period": p, "t": T, "team": team, "shot": sx,
                                      "poss": px, "threat": np.maximum(sx, px)}))
    w = pd.concat(rows).pivot_table(index=["period", "t"], columns="team",
                                    values=["shot", "poss", "threat"]).reset_index()
    w.columns = [f"{b}_{a}" if b else a for a, b in w.columns]
    return w


def pressure(w, half_life=60.0):
    w = w.copy()
    decay = 0.5 ** (DT / half_life)
    for team in ("own", "opp"):
        P = np.zeros(len(w))
        for p in w.period.unique():
            acc = 0.0
            for i in np.where(w.period.values == p)[0]:
                acc = acc * decay + w[f"{team}_threat"].values[i]
                P[i] = acc
        w[team] = P
    w["diff"] = w.own - w.opp
    return w


def run(game, log=print, half_life=60.0, use_poss=True, **_):
    st = game.settings()
    clock = GameClock.of(game)
    s = pd.read_csv(game.path("xg"))[["team", "period", "game_s", "xg", "outcome"]]
    c = None
    pfile = game.path("ball_events") / "possession.csv"
    if use_poss and pfile.exists() and game.exists("ball_path"):
        c = controls(pd.read_csv(pfile), pd.read_csv(game.path("ball_path"), usecols=["frame", "x_m", "y_m"]), clock, st)
    m = pressure(threats(s, c, load_pv(game.config), period_seconds(st)), half_life)
    m.round(4).to_csv(game.out("momentum"), index=False)
    log(f"half-life {half_life:.0f} s, ball data {'yes' if c is not None else 'no'}")
    return m
