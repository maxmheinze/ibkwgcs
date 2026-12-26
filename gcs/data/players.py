"""One clean position per player and frame (data/players.csv.gz): the table shifts, distances,
heatmaps, videos and the Game Center are built from. Port of the old players.py, same rules:

Own players (numbered labels)
  1. two boxes with one number in a frame: the one nearest to where the player just was
  2. gaps up to fill_s filled with unlabeled short tracks when exactly one fits: inside the
     gap, reachable from where the player disappeared and to where they reappear (<= fill_speed,
     2 m slack), own jersey color (kNN on labeled jerseys), no other player could take it
  3. remaining gaps up to interp_s interpolated ("interp"); up to uncertain_s only if neither
     end is near the bench (y > bench_y) ("uncertain"); longer: off the rink
Opponents ("00" + opponent-colored short tracks): pieces chained greedily (next piece within
chain_s at a reachable spot) into o1, o2, ...; for drawing, not per-player statistics.
Positions: feet mapped to meters; single-frame jumps (> 1 m from the 7-frame median) removed,
occluded frames (box > 1.35x taller / shorter than the 2-s median) interpolated, then
Savitzky-Golay over 0.5 s. Boxes smoothed the same way.

Columns: frame, period, game_s, team, player, x_m, y_m, x_raw, y_raw, x1, y1, x2, y2, source,
track_id (-1 interpolated).
"""
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from ..clock.model import GameClock
from ..core.geometry import Rink, odd
from ..ids import labels as L

W_LAB = np.array([0.5, 1.0, 1.0])
BENCH_Y = -0.1      # 0.3.2: feet this far in front of the front boards = someone at the bench, drawn nowhere


def off_bench(df):
    """the rows of a positions table that are not at the bench (videos, tactics board, Game Center)"""
    return df[~(df.y_m < BENCH_Y)]
BOXC = ["x1", "y1", "x2", "y2"]
OCC_RATIO = 1.35


@dataclass
class Params:
    max_speed: float = 9.0       # m/s
    fill_s: float = 5.0
    fill_speed: float = 7.0      # m/s to reach a short track used as gap fill
    interp_s: float = 3.0
    uncertain_s: float = 5.0
    bench_y: float = 3.0         # m from the front boards counted as near the bench
    chain_s: float = 1.0


def color_model(tr, fps, k=15):
    """kNN on 1-second jersey medians of labeled tracks -> predict(Lab) -> (p_own, p_opp)"""
    from sklearn.neighbors import KNeighborsClassifier
    d = tr[tr.lab.notna()].dropna(subset=["L"]).copy()
    d["grp"] = np.where(d.lab == "00", "opp", np.where(d.lab == "rr", "rr", "own"))
    d["w"] = d.frame // fps
    wd = d.groupby(["track_id", "w"]).agg(L=("L", "median"), a=("a", "median"), b=("b", "median"),
                                          grp=("grp", "first"), n=("frame", "size"))
    wd = wd[wd.n >= fps / 3]
    knn = KNeighborsClassifier(k).fit(wd[["L", "a", "b"]].to_numpy(float) * W_LAB, wd.grp)
    cls = list(knn.classes_)

    def predict(lab):
        pr = knn.predict_proba(np.asarray(lab, float) * W_LAB)
        return pr[:, cls.index("own")], pr[:, cls.index("opp")]
    return predict


def _reach(fps):
    def reachable(p, q, frames, vmax):
        return max(float(np.hypot(*(np.asarray(q) - np.asarray(p)))) - 2.0, 0) <= vmax * max(frames, 1) / fps
    return reachable


def smooth_segments(df, cols, fps, win=None):
    """remove single-frame jumps, interpolate occluded frames, smooth; per run of frames"""
    win = win or odd(fps / 2)
    w2, w7 = odd(2 * fps), odd(7 / 30 * fps)
    df = df.sort_values("frame").reset_index(drop=True)
    seg = np.r_[0, np.cumsum(np.diff(df.frame.to_numpy()) > 1)]
    out = {c: df[c].to_numpy(float).copy() for c in cols}
    xy = df[["x_raw", "y_raw"]].to_numpy(float).copy()
    hgt = (df.y2 - df.y1).to_numpy(float)
    bounds = np.r_[0, np.flatnonzero(np.diff(seg)) + 1, len(seg)]
    for s0, s1 in zip(bounds[:-1], bounds[1:]):
        idx = np.arange(s0, s1)
        n = len(idx)
        h = hgt[idx]
        hm = pd.Series(h).rolling(w2, center=True, min_periods=1).median().to_numpy()
        occ = (h > OCC_RATIO * hm) | (h < hm / OCC_RATIO)
        if occ.any() and not occ.all():
            k = np.arange(n)
            for c in ("x_m", "y_m"):
                if c in out:
                    out[c][idx[occ]] = np.interp(k[occ], k[~occ], out[c][idx[~occ]])
            xy[idx[occ]] = np.c_[np.interp(k[occ], k[~occ], xy[idx[~occ], 0]),
                                 np.interp(k[occ], k[~occ], xy[idx[~occ], 1])]
        med = pd.DataFrame(xy[idx]).rolling(w7, center=True, min_periods=1).median().to_numpy()
        bad = np.hypot(*(xy[idx] - med).T) > 1.0
        for c in cols:
            v = out[c][idx]
            if c in ("x_m", "y_m"):
                v = np.where(bad, med[:, 0 if c == "x_m" else 1], v)
            else:
                vm = pd.Series(v).rolling(w7, center=True, min_periods=1).median().to_numpy()
                v = np.where(bad, vm, v)
            if n >= win:
                v = savgol_filter(v, win, 2)
            elif n >= 3:
                v = pd.Series(v).rolling(3, center=True, min_periods=1).mean().to_numpy()
            out[c][idx] = v
    for c in cols:
        df[c] = out[c]
    return df


def interp_rows(a, b):
    fr = np.arange(a["frame"] + 1, b["frame"])
    t = (fr - a["frame"]) / (b["frame"] - a["frame"])
    d = {"frame": fr}
    for c in ["x_raw", "y_raw"] + BOXC:
        d[c] = a[c] + t * (b[c] - a[c])
    return pd.DataFrame(d)


def build(tr, labels, rink, periods, fps, clock=None, p=Params(), log=print):
    """tracks (with L, a, b, row) + labels -> players table"""
    reachable = _reach(fps)
    inplay = np.zeros(len(tr), bool)
    for q in periods:
        inplay |= (tr.frame >= q["start_frame"]) & (tr.frame < q["end_frame"])
    tr = tr[inplay].copy()
    xy = rink.feet_m(tr.x1, tr.y1, tr.x2, tr.y2)
    tr["x_raw"], tr["y_raw"] = xy[:, 0], xy[:, 1]
    tr["lab"] = tr.track_id.map(labels)
    num = tr.lab.notna() & ~tr.lab.isin(["00", "rr"])
    vmax, vfill = p.max_speed, p.fill_speed

    predict = color_model(tr, fps)
    un = tr[tr.lab.isna()].sort_values(["track_id", "frame"])
    us = un.groupby("track_id").agg(s=("frame", "first"), e=("frame", "last"), sx=("x_raw", "first"),
                                    sy=("y_raw", "first"), ex=("x_raw", "last"), ey=("y_raw", "last"),
                                    L=("L", "median"), a=("a", "median"), b=("b", "median"))
    us = us.dropna(subset=["L"])
    us["p_own"], us["p_opp"] = predict(us[["L", "a", "b"]].to_numpy())
    own_like = us[us.p_own >= 0.5]

    # own players: one box per frame
    own, n_dup = {}, 0
    for lab, d in tr[num].groupby("lab"):
        d = d.sort_values(["frame", "track_id"])
        cnt = d.groupby("frame").frame.transform("size").to_numpy()
        single, multi = d[cnt == 1], d[cnt > 1]
        keep = [single]
        if len(multi):
            sf = single.frame.to_numpy()
            sxy = single[["x_raw", "y_raw"]].to_numpy()
            for f, g in multi.groupby("frame"):
                n_dup += 1
                k = np.searchsorted(sf, f) - 1
                ref = sxy[k] if k >= 0 else (sxy[0] if len(sxy) else g[["x_raw", "y_raw"]].iloc[0])
                dist = np.hypot(g.x_raw - ref[0], g.y_raw - ref[1])
                keep.append(g.iloc[[int(np.argmin(dist.to_numpy()))]])
        d = pd.concat(keep).sort_values("frame")
        d["source"] = "track"
        own[lab] = d[["frame", "track_id", "x_raw", "y_raw"] + BOXC + ["source"]]

    un_pos = {t: (g.frame.to_numpy(), g[["x_raw", "y_raw"]].to_numpy()) for t, g in un.groupby("track_id")}

    def in_reach(t, a, pa, b, pb):
        fr, xy_ = un_pos[t]
        da = np.hypot(*(xy_ - pa).T) - 2.0
        db = np.hypot(*(xy_ - pb).T) - 2.0
        return bool(np.all(da <= vfill * (fr - a) / fps) and np.all(db <= vfill * (b - fr) / fps))

    # fill gaps with unlabeled short tracks
    claims, fill_max = {}, int(p.fill_s * fps)
    for lab, d in own.items():
        f = d.frame.to_numpy()
        xy_ = d[["x_raw", "y_raw"]].to_numpy()
        for k in np.flatnonzero((np.diff(f) > 1) & (np.diff(f) - 1 <= fill_max)):
            a, b = f[k], f[k + 1]
            c = own_like[(own_like.s > a) & (own_like.e < b)].sort_values("s")
            fit = [t for t, r in c.iterrows()
                   if reachable(xy_[k], (r.sx, r.sy), r.s - a, vfill)
                   and reachable((r.ex, r.ey), xy_[k + 1], b - r.e, vfill)
                   and in_reach(t, a, xy_[k], b, xy_[k + 1])]
            if not fit:
                continue
            ss, ee = c.loc[fit, "s"].to_numpy(), c.loc[fit, "e"].to_numpy()
            if np.any(ss[1:] <= ee[:-1]):
                continue
            if all(reachable((c.at[fit[j], "ex"], c.at[fit[j], "ey"]), (c.at[fit[j + 1], "sx"], c.at[fit[j + 1], "sy"]),
                             c.at[fit[j + 1], "s"] - c.at[fit[j], "e"], vfill) for j in range(len(fit) - 1)):
                for t in fit:
                    claims.setdefault(int(t), []).append(lab)
    used, n_fill = set(), 0
    for t, labs in claims.items():
        if len(set(labs)) != 1:
            continue
        rows = un[un.track_id == t][["frame", "track_id", "x_raw", "y_raw"] + BOXC].copy()
        rows["source"] = "short"
        own[labs[0]] = pd.concat([own[labs[0]], rows]).sort_values("frame")
        used.add(t)
        n_fill += len(rows)

    # interpolate the remaining gaps
    out, n_jump = [], 0
    i_max, u_max = int(p.interp_s * fps), int(p.uncertain_s * fps)
    for lab, d in own.items():
        d = d.reset_index(drop=True)
        f = d.frame.to_numpy()
        parts = [d]
        for k in np.flatnonzero(np.diff(f) > 1):
            gap = f[k + 1] - f[k] - 1
            A, B = d.iloc[k], d.iloc[k + 1]
            if not reachable((A.x_raw, A.y_raw), (B.x_raw, B.y_raw), gap + 1, vmax):
                n_jump += 1
                continue
            if gap <= i_max:
                src = "interp"
            elif gap <= u_max and A.y_raw > p.bench_y and B.y_raw > p.bench_y:
                src = "uncertain"
            else:
                continue
            g = interp_rows(A, B)
            g["track_id"], g["source"] = -1, src
            parts.append(g)
        d = pd.concat(parts).sort_values("frame")
        d["x_m"], d["y_m"] = d.x_raw, d.y_raw
        d = smooth_segments(d, ["x_m", "y_m"] + BOXC, fps)
        d["team"], d["player"] = "own", lab
        out.append(d)

    # opponents: chain pieces
    opp_rows = tr[tr.lab == "00"]
    extra = us[(us.p_opp >= 0.5) & ~us.index.isin(list(used))].index
    opp_rows = pd.concat([opp_rows, un[un.track_id.isin(extra)]])
    opp_rows = opp_rows.sort_values(["track_id", "frame"]).drop_duplicates(["track_id", "frame"])
    pc = opp_rows.groupby("track_id").agg(s=("frame", "first"), e=("frame", "last"), sx=("x_raw", "first"),
                                          sy=("y_raw", "first"), ex=("x_raw", "last"), ey=("y_raw", "last"))
    pc = pc.sort_values("s")
    ids, S = pc.index.to_numpy(), pc.s.to_numpy()
    cmax = int(p.chain_s * fps)
    pairs = []
    E, EX, EY, SX, SY = pc.e.to_numpy(), pc.ex.to_numpy(), pc.ey.to_numpy(), pc.sx.to_numpy(), pc.sy.to_numpy()
    for i in range(len(pc)):
        lo, hi = np.searchsorted(S, [E[i] + 1, E[i] + cmax + 1])
        for j in range(lo, hi):
            gap = S[j] - E[i]
            if reachable((EX[i], EY[i]), (SX[j], SY[j]), gap, vmax):
                pairs.append((float(np.hypot(SX[j] - EX[i], SY[j] - EY[i])) + 0.1 * gap, ids[i], ids[j]))
    pairs.sort()
    nxt, prv = {}, {}
    for _, a, b in pairs:
        if a not in nxt and b not in prv:
            nxt[a], prv[b] = b, a
    chain_of, n_chain = {}, 0
    for t in ids:
        if t in prv:
            continue
        n_chain += 1
        u = t
        while u is not None:
            chain_of[u] = f"o{n_chain}"
            u = nxt.get(u)
    opp_rows = opp_rows.assign(player=opp_rows.track_id.map(chain_of), source="track")
    for pl, d in opp_rows.groupby("player"):
        d = d.sort_values("frame").reset_index(drop=True)
        f = d.frame.to_numpy()
        parts = [d]
        for k in np.flatnonzero(np.diff(f) > 1):
            g = interp_rows(d.iloc[k], d.iloc[k + 1])
            g["track_id"], g["source"] = -1, "interp"
            parts.append(g)
        d = pd.concat(parts).sort_values("frame")
        d["x_m"], d["y_m"] = d.x_raw, d.y_raw
        d = smooth_segments(d, ["x_m", "y_m"] + BOXC, fps)
        d["team"], d["player"] = "opp", pl
        out.append(d)

    cols = ["frame", "team", "player", "x_m", "y_m", "x_raw", "y_raw"] + BOXC + ["source", "track_id"]
    res = pd.concat(out)[cols].sort_values(["frame", "team", "player"])
    res["track_id"] = res.track_id.astype(int)
    if clock is not None:
        per_k, gs = clock.game_time(res.frame.to_numpy())
        res.insert(1, "period", per_k)
        res.insert(2, "game_s", np.round(gs, 2))
    for c in ["x_m", "y_m", "x_raw", "y_raw"]:
        res[c] = res[c].round(3)
    for c in BOXC:
        res[c] = res[c].round(1)
    o = res[res.team == "own"]
    log(f"own: {o.player.nunique()} players, {n_dup} double frames resolved, {len(used)} short tracks "
        f"assigned ({n_fill / fps / 60:.1f} min), {sum(1 for v in claims.values() if len(set(v)) > 1)} "
        f"claimed twice, {n_jump} impossible gaps; opponents: {res[res.team == 'opp'].player.nunique()} chains")
    return res


def run(game, log=print, **opts):
    st = game.settings()
    clock = GameClock.of(game)
    fps = clock.fps
    labels, splits = L.load(game.path("labels"))
    tr = pd.read_csv(game.path("tracks"), usecols=["frame", "track_id", "row"] + BOXC + ["L", "a", "b"])
    tr = L.apply_splits(tr, splits)
    msg = L.check_rows(game.path("labels_rows"), tr)
    if msg:
        raise RuntimeError(msg)
    with open(game.path("periods"), encoding="utf-8") as fh:
        periods = json.load(fh)["periods"]
    res = build(tr, labels, Rink.load(game.path("rink_precise")), periods, fps, clock,
                Params(**{k: v for k, v in opts.items() if k in Params.__dataclass_fields__}), log)
    res.to_csv(game.out("players"), index=False)
    log(f"-> {game.path('players')} ({len(res)} rows)")
    return res
