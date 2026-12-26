"""Expected goals (xG) per shot attempt (port of xg.py apply; the shipped model
gcs/assets/xg_model.json holds only coefficients).

  shape   logistic score s from the distance to the goal center (piecewise linear, knots), the
          visible goal angle between the posts and "behind the goal line"
  recal   logit p = a + b * s [+ c * rebound] [+ e * powerplay + f * shorthanded], refitted on
          our own tagged shots (recalibrate(); the shape stays)

Positions: turned so that we defend the right goal (settings.normalise_xy); ours attack the goal
at x = goal line (3.5 on the large field), the opponent's shots are turned 180 degrees onto the same goal.

Output shots/xg.csv: idx, frame, team, shooter, period, game_s, x_m, y_m (as tagged), outcome,
d, ang, rebound, pp, sh, xg, xg_pro (the raw shape curve).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.geometry import LARGE, dims
from ..core.settings import normalise_xy, period_seconds, play

MODEL = Path(__file__).resolve().parent.parent / "assets" / "xg_model.json"
GOAL_X, GOAL_Y, HALF_W = 3.5, 10.0, 0.8
REBOUND_S = 3.0
RECAL = {
    "level": (["one", "s"], [0, 1], [np.inf, 1e-6]),
    "level+slope": (["one", "s"], [0, 1], [np.inf, 0.5]),
    "+rebound": (["one", "s", "rebound"], [0, 1, 0], [np.inf, 0.5, 0.7]),
    "+rebound+state": (["one", "s", "rebound", "pp", "sh"], [0, 1, 0, 0, 0], [np.inf, 0.5, 0.7, 0.5, 0.5]),
}


def load_model(config=None):
    """the machine's recalibrated model (config dir) if there is one, else the shipped one"""
    if config is not None:
        p = Path(config.dir) / "xg_model.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return json.loads(MODEL.read_text(encoding="utf-8"))


def geometry(x, y, D=LARGE):
    """distance to the goal center, visible angle between the posts (rad), behind the line"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    gx, gy, hw = D.GX[0], D.GY, D.goal_w / 2
    dx = x - gx
    d = np.hypot(dx, y - gy)
    a1 = np.arctan2(y - (gy - hw), dx)
    a2 = np.arctan2(y - (gy + hw), dx)
    ang = np.where(dx > 0, np.abs(a1 - a2), 0.0)
    return d, ang, (dx <= 0).astype(float)


def shape_basis(d, ang, behind, knots):
    return np.column_stack([np.ones_like(d), d] + [np.maximum(d - k, 0) for k in knots] + [ang, behind])


def predict(X, w):
    return np.exp(-np.logaddexp(0, -(X @ w)))


def logit_fit(X, y, prior_mean=None, prior_sd=None, iters=50):
    """penalised logistic regression (Newton with step halving)"""
    n, k = X.shape
    m = np.zeros(k) if prior_mean is None else np.asarray(prior_mean, float)
    sd = np.full(k, np.inf) if prior_sd is None else np.asarray(prior_sd, float)
    P = np.diag(np.where(np.isfinite(sd), 1 / np.square(sd), 0.0))
    w = m.copy()

    def objective(w):
        z = X @ w
        return float(np.sum(y * z - np.logaddexp(0, z)) - 0.5 * (w - m) @ P @ (w - m))
    for _ in range(iters):
        p = predict(X, w)
        g = X.T @ (y - p) - P @ (w - m)
        H = (X * (p * (1 - p))[:, None]).T @ X + P + 1e-9 * np.eye(k)
        step = np.linalg.solve(H, g)
        f0, t = objective(w), 1.0
        while objective(w + t * step) < f0 - 1e-12 and t > 1e-6:
            t /= 2
        w = w + t * step
        if np.abs(t * step).max() < 1e-8:
            break
    p = predict(X, w)
    H = (X * (p * (1 - p))[:, None]).T @ X + P + 1e-9 * np.eye(k)
    return w, np.sqrt(np.diag(np.linalg.inv(H)))


def game_state(pens, goals, team, period, t, period_s):
    """(powerplay, shorthanded) for a shot of `team` at game time t (s in the period)"""
    T = (period - 1) * period_s + t
    n = {"own": 0, "opp": 0}
    for p in pens:
        a = (p["period"] - 1) * period_s + p["game_s"]
        b = a + p.get("minutes", 2) * 60.0
        if not (a <= T < b):
            continue
        other = "opp" if p["team"] == "own" else "own"
        early = [gT for gT, gteam in goals if gteam == other and a < gT < T]
        if p.get("minutes", 2) <= 2 and early:
            continue
        n[p["team"]] += 1
    other = "opp" if team == "own" else "own"
    return float(n[other] > n[team]), float(n[team] > n[other])


def shot_rows(shots, pens, st, game_id=""):
    """tagged shots -> feature table (one row per attempt with a position)"""
    period_s = period_seconds(st)
    D = dims(st)
    goals = [((s["period"] - 1) * period_s + s["game_s"], s["team"]) for s in shots if s.get("outcome") == "goal"]
    rows, seen = [], set()
    for i, s in enumerate(shots):
        if s.get("x_m") is None:
            continue
        if s.get("outcome") == "goal":       # the same goal entered twice (pre-filled + tag)
            key = (s["team"], s["period"], round(s["game_s"], 1))
            if key in seen:
                continue
            seen.add(key)
        x, y = (float(v[0]) for v in normalise_xy(st, [s["x_m"]], [s["y_m"]], [s["period"]]))
        if s["team"] == "opp":
            x, y = D.L - x, D.W - y
        reb = any(o is not s and o["team"] == s["team"] and o["period"] == s["period"]
                  and 0 < s["game_s"] - o["game_s"] <= REBOUND_S for o in shots)
        pp, sh = game_state(pens, goals, s["team"], s["period"], s["game_s"], period_s)
        rows.append({"game": game_id, "idx": i, "frame": s.get("frame"), "team": s["team"],
                     "shooter": s.get("shooter"), "period": s["period"], "game_s": s["game_s"],
                     "x_m": s["x_m"], "y_m": s["y_m"], "xa": x, "ya": y, "outcome": s.get("outcome"),
                     "goal": float(s.get("outcome") == "goal"), "rebound": float(reb), "pp": pp, "sh": sh})
    o = pd.DataFrame(rows)
    if len(o):
        o["d"], o["ang"], o["behind"] = geometry(o.xa, o.ya, D)
    return o


def recal_X(o, cols):
    return np.column_stack([np.ones(len(o)) if c == "one" else o[c].values for c in cols])


def xg_shots(o, model):
    o = o.copy()
    o["s"] = shape_basis(o.d.values, o.ang.values, o.behind.values, model["shape"]["knots"]) @ np.array(model["shape"]["w"])
    o["xg"] = predict(recal_X(o, model["recal"]["cols"]), np.array(model["recal"]["w"]))
    o["xg_pro"] = predict(np.c_[o.s.values], np.array([1.0]))
    return o


def recalibrate(rows, model, kind="level+slope"):
    """refit level (and slope, ...) on our tagged shots (rows: shot_rows of several games); the
    shape stays. Returns the new model."""
    o = rows.copy()
    o["s"] = shape_basis(o.d.values, o.ang.values, o.behind.values, model["shape"]["knots"]) @ np.array(model["shape"]["w"])
    cols, m, s = RECAL[kind]
    w, se = logit_fit(recal_X(o, cols), o.goal.values, m, s)
    out = dict(model)
    out["recal"] = {"model": kind, "cols": cols, "w": [round(float(v), 6) for v in w],
                    "se": [round(float(v), 6) for v in se], "shots": int(len(o)), "goals": int(o.goal.sum())}
    return out


COLS = ["idx", "frame", "team", "shooter", "period", "game_s", "x_m", "y_m", "outcome", "d",
        "ang", "rebound", "pp", "sh", "xg", "xg_pro"]


def apply_step(game, log=print, **_):
    st = game.settings()
    if not play(st)["goalie"]:
        raise RuntimeError("no goalies in this mode of play: the xG model does not apply")
    from .load import load as load_shots
    shots = load_shots(game, log)
    pens = []
    if game.exists("flash"):
        with open(game.path("flash"), encoding="utf-8") as fh:
            pens = json.load(fh).get("penalties", [])
    o = xg_shots(shot_rows(shots, pens, st, game.id), load_model(game.config))
    o[COLS].round({"d": 2, "ang": 4, "xg": 4, "xg_pro": 4}).to_csv(game.out("xg"), index=False)
    t = o.groupby("team").agg(xg=("xg", "sum"), goals=("goal", "sum"), shots=("xg", "size"))
    log("  ".join(f"{k} xG {r.xg:.2f} goals {int(r.goals)} shots {r.shots}" for k, r in t.iterrows()))
    return o
