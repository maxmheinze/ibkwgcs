"""Shifts: every stint of every own player on the rink (data/shifts.csv) and a per-player summary
(data/shift_players.csv). Port of the old shifts.py (data part; the HTML timeline and the
charts are media exports now). Same rules:

A shift is a stretch in which the player is on the rink in players.csv.gz. Positions at the
bench (y < bench_edge, game setting; off by default) are cut off the ends of a stretch, and a
stretch is cut in two where the player stands there for >= bench_min s (1-s median of y; no
joining across such a cut). Stretches are joined when the gap is <= join_s and neither end is
near the bench (y > bench_y), or <= join_always_s anyway (goalie: <= goalie_join_s). Stints
shorter than min_s are dropped.

Columns of shifts.csv: player, period, shift, start_frame, end_frame, start, end (video time),
start_game, end_game (scoreboard time), length_s, game_length_s, distance_m, m_per_min,
mean_speed_kmh, max_speed_kmh, hi_dist_m (> 15 km/h), sprint_dist_m (> 20 km/h), sprints
(>= 1 s > 20 km/h), attack_share (time in the attacking half), mean_x_m, mean_y_m (x as if we
defended the right goal: comparable across periods), goals_for, goals_against, plus_minus,
untracked_share, starts_in_stoppage, ends_in_stoppage, rest_before_s, with.

Fixes from the DRL test run (0.2.0): a stint with < min_run_s of running clock is no shift
(stoppage-only line changes, #30); goals count at the goal moment (the tagged goal's shot frame,
shots.json) instead of the clock stop (#28a); top speed never across a position jump (> jump_m in
one frame = a change between two tracks) and > max_kmh is left out and reported (#28b); own
skaters within bench_rule_y of the front boards who were not >= bench_rule_out m out on the rink
within +-bench_rule_s are at the bench, not playing (#32, the virtual camera's rule).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..clock.model import GameClock
from ..core.settings import mirror_x
from . import lineup as LU

HI, SPRINT = 15 / 3.6, 20 / 3.6


@dataclass
class Params:
    join_s: float = 10.0
    join_always_s: float = 6.0
    bench_y: float = 3.0
    bench_edge: float = None
    bench_min: float = 1.0
    min_s: float = 5.0
    goalie: str = "1"
    goalie_join_s: float = 120.0
    min_run_s: float = 3.0
    jump_m: float = 0.6
    max_kmh: float = 32.0
    bench_rule: bool = True
    bench_rule_y: float = 0.75
    bench_rule_out: float = 1.5
    bench_rule_s: float = 5.0


def top_speed(frames, x, y, tracked, fps, use=None, jump_m=0.6, max_kmh=32.0, flagged=None):
    """largest distance covered in 1 s (m/s; positions smoothed with a 0.5-s median), over
    continuous, >= 80 % really tracked seconds (and `use`), never across a jump of > jump_m in one
    frame (a change between two tracks); NaN if none or above max_kmh (then appended to flagged)"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    f = np.asarray(frames).astype(np.int64)
    if jump_m:
        jump = np.r_[False, np.hypot(np.diff(x), np.diff(y)) > jump_m]
        f = f + np.cumsum(jump) * 10 ** 7
    v = _top_speed(f, x, y, tracked, fps, use)
    if max_kmh and np.isfinite(v) and v * 3.6 > max_kmh:
        if flagged is not None:
            flagged.append(round(v * 3.6, 1))
        return np.nan
    return v


def _top_speed(frames, x, y, tracked, fps, use=None):
    f = np.asarray(frames)
    n, h = len(f), int(round(fps / 2))
    if n <= 2 * h:
        return np.nan
    w = 2 * (h // 2) + 1
    xs = pd.Series(np.asarray(x, float)).rolling(w, center=True, min_periods=h // 2 + 1).median().to_numpy()
    ys = pd.Series(np.asarray(y, float)).rolling(w, center=True, min_periods=h // 2 + 1).median().to_numpy()
    ok = np.zeros(n, bool)
    ok[h:-h] = (f[2 * h:] - f[:-2 * h]) == 2 * h
    tr = pd.Series(np.asarray(tracked, float)).rolling(int(fps), center=True, min_periods=1).mean()
    ok &= tr.to_numpy() >= 0.8
    if use is not None:
        ok &= np.asarray(use, bool)
    v = np.full(n, np.nan)
    v[h:-h] = np.hypot(xs[2 * h:] - xs[:-2 * h], ys[2 * h:] - ys[:-2 * h]) * fps / (2 * h)
    v[~ok] = np.nan
    return float(np.nanmax(v)) if np.isfinite(v).any() else np.nan


def speed_means(v, fps):
    """0.5-s and 1-s centered means of per-frame speeds"""
    half = round(fps / 2)
    v05 = pd.Series(v).rolling(half, center=True, min_periods=1).mean().to_numpy()
    v1 = pd.Series(v).rolling(int(fps), center=True, min_periods=half).mean().to_numpy()
    return v05, v1


def running_stats(own, fps, p=None, flagged=None):
    """per player, clock running only: minutes, km, m/min, > 15 km/h distance, sprints, top
    speed (km/h), 0.5-s speeds (km/h)"""
    out = {}
    for pl, d in own.groupby("player"):
        d = d.sort_values("frame")
        f = d.frame.to_numpy()
        step = np.r_[0, np.hypot(np.diff(d.x_m), np.diff(d.y_m))]
        step[np.r_[True, np.diff(f) != 1]] = 0
        v05, _ = speed_means(step * fps, fps)
        run = d.game_s.notna().to_numpy()
        fast = (v05 > SPRINT) & run
        e = np.diff(np.r_[0, fast.astype(int), 0])
        mins = run.sum() / fps / 60
        dist = step[run].sum()
        out[pl] = {"min": mins, "km": dist / 1000, "mpm": dist / mins if mins else 0,
                   "sprints": int(np.sum((np.flatnonzero(e == -1) - np.flatnonzero(e == 1)) >= fps)),
                   "top": top_speed(f, d.x_m, d.y_m, d.source.isin(["track", "short"]).to_numpy(), fps, use=run,
                                    jump_m=p.jump_m if p else 0.6, max_kmh=p.max_kmh if p else 32.0,
                                    flagged=flagged) * 3.6,
                   "hi": step[run & (v05 > HI)].sum(), "speeds": v05[run] * 3.6}
    return out


def on_rink(pos, sh):
    """rows of pos (player, frame) inside one of that player's shifts (end exclusive)"""
    m = np.zeros(len(pos), bool)
    fr = pos.frame.to_numpy()
    pl = pos.player.astype(str).to_numpy()
    for p, s in sh.groupby(sh.player.astype(str)):
        idx = np.flatnonzero(pl == p)
        if not len(idx):
            continue
        s = s.sort_values("start_frame")
        a, b = s.start_frame.to_numpy(), s.end_frame.to_numpy()
        k = np.searchsorted(a, fr[idx], side="right") - 1
        m[idx] = (k >= 0) & (fr[idx] < b[np.clip(k, 0, None)])
    return m


def fmt(sec):
    if sec is None or not np.isfinite(sec):
        return ""
    return f"{int(sec // 60):02d}:{int(sec % 60):02d}"


def stretches(d, fps, p, goalie):
    """[(start row, end row)] of one player's positions after bench trimming and joining"""
    f = d.frame.to_numpy()
    per = d.period.to_numpy()
    brk = np.flatnonzero((np.diff(f) > 1) | (np.diff(per) != 0))
    starts, ends = list(np.r_[0, brk + 1]), list(np.r_[brk + 1, len(d)])
    nojoin = set()
    if p.bench_edge is not None and not goalie:
        y = d.y_m.to_numpy()
        ym = pd.Series(y).rolling(int(fps), center=True, min_periods=1).median().to_numpy()
        atb, atm = y < p.bench_edge, ym < p.bench_edge
        need = int(round(p.bench_min * fps))
        keep = []
        for s, e in zip(starts, ends):
            while s < e and atb[s]:
                s += 1
            while e > s and atb[e - 1]:
                e -= 1
            inner = np.flatnonzero(np.diff(np.r_[0, atm[s:e].astype(int), 0]))
            cut = s
            for a, b in zip(inner[::2] + s, inner[1::2] + s):
                if b - a < need:
                    continue
                if a > cut:
                    keep.append((cut, a))
                    nojoin.add(a)
                cut = b
            if e > cut:
                keep.append((cut, e))
        keep = [(s, e) for s, e in keep if e > s]
        starts, ends = [k[0] for k in keep], [k[1] for k in keep]
    y = d.y_m.to_numpy()
    segs = []
    for s, e in zip(starts, ends):
        if segs:
            ps, pe = segs[-1]
            gap = (f[s] - f[pe - 1] - 1) / fps
            if per[s] == per[ps] and pe not in nojoin and (
                    (goalie and gap <= p.goalie_join_s) or gap <= p.join_always_s
                    or (gap <= p.join_s and y[pe - 1] > p.bench_y and y[s] > p.bench_y)):
                segs[-1] = (ps, e)
                continue
        segs.append((s, e))
    return segs


def at_bench(pl, fps, p, goalies=()):
    """mask: own skaters within bench_rule_y of the front boards who were not >= bench_rule_out
    out on the rink within +-bench_rule_s (standing at / leaning over the bench)"""
    m = np.zeros(len(pl), bool)
    w = int(round(p.bench_rule_s * fps))
    pos = {ix: k for k, ix in enumerate(pl.index)}
    for who, d in pl[pl.team == "own"].groupby("player"):
        if who in goalies:
            continue
        d = d.sort_values("frame")
        f = d.frame.to_numpy()
        y = d.y_m.to_numpy()
        out = np.r_[0, np.cumsum(y >= p.bench_rule_out)]
        lo, hi = np.searchsorted(f, f - w), np.searchsorted(f, f + w, side="right")
        near = (y < p.bench_rule_y) & ((out[hi] - out[lo]) == 0)
        m[[pos[i] for i in d.index[near]]] = True
    return m


def goal_moments(goals, shots, fps):
    """clock-stop goals moved to the tagged goal's shot frame (same team, within 30 s before)"""
    tagged = [s for s in shots or [] if s.get("outcome") == "goal"]
    out = []
    for g in goals:
        c = [s for s in tagged if s.get("team") == g["team"]
             and -30 * fps <= g["frame"] - s.get("shot_frame", s["frame"]) <= 30 * fps]
        f = g["frame"]
        if c:
            s = min(c, key=lambda s: abs(g["frame"] - s.get("shot_frame", s["frame"])))
            f = s.get("shot_frame", s["frame"])
        out.append({**g, "frame": int(f)})
    return out


def build(pl, clock, settings, lines=None, p=Params(), log=print, shots=None):
    """players table -> (shifts, per-player summary)"""
    fps = clock.fps
    from ..core.settings import play
    gks = set(LU.goalies(lines)) if lines else {p.goalie}
    if not play(settings)["goalie"]:        # 4 on 4 without goalies: everybody is a field player
        gks = set()
    if p.bench_rule:
        b = at_bench(pl, fps, p, gks)
        if b.any():
            log(f"bench rule: {b.sum() / fps / 60:.1f} player-min of own positions at the bench left out")
            pl = pl[~b]
    own = pl[pl.team == "own"].sort_values(["player", "frame"])
    if "game_s" not in own:
        per_k, gs = clock.game_time(own.frame.to_numpy())
        own = own.assign(period=per_k, game_s=gs)
    goals = goal_moments(clock.goals, shots, fps) if shots else clock.goals
    running = [(a, b) for q in clock.periods for a, b, _ in q["running"]]
    rows, n_short, n_stop, flagged = [], 0, 0, []
    for player, d in own.groupby("player"):
        d = d.reset_index(drop=True)
        for s, e in stretches(d, fps, p, player in gks):
            g = d.iloc[s:e]
            f0, f1 = int(g.frame.iloc[0]), int(g.frame.iloc[-1]) + 1
            if (f1 - f0) / fps < p.min_s:
                n_short += 1
                continue
            if p.min_run_s and player not in gks and \
                    sum(max(0, min(f1, b) - max(f0, a)) for a, b in running) / fps < p.min_run_s:
                n_stop += 1
                continue
            rows.append((player, g, f0, f1))
    recs = []
    for player, g, f0, f1 in rows:
        fr = g.frame.to_numpy()
        step = np.hypot(np.diff(g.x_m), np.diff(g.y_m))
        step[~(np.diff(fr) == 1)] = 0
        v05, _ = speed_means(np.r_[0, step * fps], fps)
        runs = np.diff(np.r_[0, (v05 > SPRINT).astype(int), 0])
        sprints = int(np.sum((np.flatnonzero(runs == -1) - np.flatnonzero(runs == 1)) >= fps))
        length = (f1 - f0) / fps
        per_k = int(g.period.iloc[0])
        q = clock.periods[per_k - 1]
        _, g0 = clock.game_time([f0])
        _, g1 = clock.game_time([f1 - 1])
        later = [r[2] for r in q["running"] if r[0] >= f0]
        start_game = float(g0[0]) if np.isfinite(g0[0]) else (later[0] if later else np.nan)
        later = [r[2] for r in q["running"] if r[0] >= f1 - 1]
        end_game = float(g1[0]) if np.isfinite(g1[0]) else (later[0] if later else q["game_seconds"])
        gf = sum(1 for x in goals if x["team"] == "own" and f0 <= x["frame"] <= f1 + fps)
        ga = sum(1 for x in goals if x["team"] == "opp" and f0 <= x["frame"] <= f1 + fps)
        xm = mirror_x(settings, g.x_m.to_numpy(), np.full(len(g), per_k))
        tracked = g.source.isin(["track", "short"])
        recs.append({
            "player": player, "period": per_k, "start_frame": f0, "end_frame": f1,
            "start": fmt(f0 / fps), "end": fmt(f1 / fps), "start_game": fmt(start_game), "end_game": fmt(end_game),
            "length_s": round(length, 1),
            "game_length_s": round(sum(max(0, min(f1, r[1]) - max(f0, r[0])) for r in q["running"]) / fps, 1),
            "distance_m": round(float(step.sum()), 1),
            "m_per_min": round(float(step.sum()) / length * 60, 1),
            "mean_speed_kmh": round(float(step.sum()) / length * 3.6, 2),
            "max_speed_kmh": round(top_speed(fr, g.x_m, g.y_m, tracked, fps, jump_m=p.jump_m,
                                             max_kmh=p.max_kmh) * 3.6, 1),
            "hi_dist_m": round(float(step[v05[1:] > HI].sum()), 1),
            "sprint_dist_m": round(float(step[v05[1:] > SPRINT].sum()), 1),
            "sprints": sprints,
            "attack_share": round(float((xm < 20).mean()), 3),
            "mean_x_m": round(float(xm.mean()), 2), "mean_y_m": round(float(g.y_m.mean()), 2),
            "goals_for": gf, "goals_against": ga, "plus_minus": gf - ga,
            "untracked_share": round(1 - float(tracked.sum()) / (f1 - f0), 3),
            "starts_in_stoppage": bool(not np.isfinite(g0[0])),
            "ends_in_stoppage": bool(not np.isfinite(g1[0])),
        })
    sh = pd.DataFrame(recs)
    key = lambda s: s.map(lambda x: int(x) if str(x).isdigit() else 999)  # noqa: E731
    sh = sh.sort_values(["player", "start_frame"], key=lambda c: key(c) if c.name == "player" else c).reset_index(drop=True)
    sh.insert(2, "shift", sh.groupby("player").cumcount() + 1)
    prev_end = sh.groupby(["player", "period"]).end_frame.shift()
    sh["rest_before_s"] = ((sh.start_frame - prev_end) / fps).round(1)
    with_ = []
    for r in sh.itertuples():
        if r.player in gks:
            with_.append("")
            continue
        o = sh[(sh.player != r.player) & ~sh.player.isin(gks) & (sh.start_frame < r.end_frame)
               & (sh.end_frame > r.start_frame)]
        ov = np.minimum(o.end_frame, r.end_frame) - np.maximum(o.start_frame, r.start_frame)
        with_.append(" ".join(sorted(set(o.player[ov >= 0.5 * (r.end_frame - r.start_frame)]), key=LU.num_key)))
    sh["with"] = with_

    def summ(d):
        return pd.Series({
            "shifts": len(d), "toi_min": round(d.length_s.sum() / 60, 1),
            "toi_game_min": round(d.game_length_s.sum() / 60, 1),
            "median_shift_s": round(d.length_s.median(), 0), "mean_shift_s": round(d.length_s.mean(), 0),
            "median_game_shift_s": round(d.game_length_s.median(), 0),
            "median_rest_s": round(d.rest_before_s.median(), 0),
            "distance_km": round(d.distance_m.sum() / 1000, 2),
            "m_per_min": round(d.distance_m.sum() / d.length_s.sum() * 60, 0),
            "hi_dist_m": round(d.hi_dist_m.sum(), 0), "sprints": int(d.sprints.sum()),
            "max_speed_kmh": round(d.max_speed_kmh.max(), 1),
            "goals_for": int(d.goals_for.sum()), "goals_against": int(d.goals_against.sum()),
            "plus_minus": int(d.plus_minus.sum()),
            "attack_share": round(float(np.average(d.attack_share, weights=d.length_s)), 2)})
    sp = sh.groupby("player", sort=False).apply(summ, include_groups=False)
    rs = running_stats(own[on_rink(own, sh)], fps, p, flagged)
    sp["max_speed_kmh"] = [round(rs[q]["top"], 1) if q in rs else np.nan for q in sp.index]
    sp = sp.loc[LU.order(sp.index, lines)]
    if lines:
        ln, sl = LU.line_of(lines), LU.slot_of(lines)
        extra = set(LU.numbers(lines)) - set(ln)
        sp.insert(0, "position", [sl.get(q, "") for q in sp.index])
        sp.insert(0, "line", [ln[q] + 1 if q in ln else ("rotation" if q in extra else np.nan) for q in sp.index])
    log(f"{len(sh)} shifts ({n_short} stints < {p.min_s:g} s, {n_stop} stoppage-only dropped), {len(sp)} players")
    if flagged:
        log(f"implausible top speeds left out (> {p.max_kmh:g} km/h): {flagged}")
    return sh, sp


def run(game, log=print, **opts):
    st = game.settings()
    clock = GameClock.of(game)
    pl = pd.read_csv(game.path("players"), dtype={"player": str})
    lines = LU.load(game.path("lineup")) if game.exists("lineup") else None
    par = {**({"bench_edge": st.get("bench_edge")} if st.get("bench_edge") is not None else {}),
           **{k: v for k, v in opts.items() if k in Params.__dataclass_fields__}}
    shots = None
    if game.exists("shots"):
        import json
        shots = json.loads(game.path("shots").read_text(encoding="utf-8")).get("shots")
    sh, sp = build(pl, clock, st, lines, Params(**par), log, shots=shots)
    sh.to_csv(game.out("shifts"), index=False)
    sp.to_csv(game.out("shift_players"))
    return sh, sp
