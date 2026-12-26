"""One ball path per game from the ball detector's peaks (port of ball_path.py, same
algorithm and defaults; see its description in docs/ball.md):

  1. tracklets: peaks linked frame to frame where they move like a ball; spots that stay put
     (markings, a spare ball) are penalised.
  2. chain: the best sequence of tracklets (dynamic programming) with costs for hidden frames,
     impossible jumps, out of play and restarts; free hits (a still ball with a player at it).
  3. clean-up: weak flips, detours to fixed spots; still balls bridged; gaps filled where the
     ball went with a player or hardly moved.

Output ball/path.csv: frame, x, y (video px), x_m, y_m, score, src (det / still / player / fill).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..clock.model import GameClock
from .geom import Geom, nearest, players_by_frame


@dataclass
class Params:
    s0: float = 0.4            # peak score where taking it starts to pay
    single: float = 0.6        # a lone peak counts from this score
    static_cost: float = 4.0   # per peak and share of +-2 s on the same spot
    gap_cost: float = 0.25     # per frame without the ball
    vhid: float = 12.0         # m/s a hidden ball can travel
    jump_cost: float = 3.0     # per meter beyond that
    link_s: float = 1.5        # s hidden after which the ball may reappear anywhere
    restart: float = 2.0       # cost of a new piece after such a gap
    restart_out: float = 4.0   # cost of bringing the ball back into play
    move_in: float = 1.5       # m a tracklet must move to bring the ball back
    no_fill: bool = False
    rink: tuple = (40.0, 20.0)  # (L, W) m of the game's rink


def load(geom, d, static_share=0.03):
    """detector peaks (frame, rank, x, y, score) -> in meters, fixed spots removed, persistence"""
    d = d.copy()
    d["x_m"], d["y_m"] = geom.to_m(d.x.to_numpy(float), d.y.to_numpy(float))
    d = d[(d.x_m > -10) & (d.x_m < 50) & (d.y_m > -5)]
    gx, gy = d.x // 12, d.y // 12
    c = pd.DataFrame({"gx": gx, "gy": gy, "frame": d.frame}).groupby(["gx", "gy"]).frame.nunique()
    st = set(c[c > static_share * d.frame.nunique()].index)
    near = np.array([any((a + i, b + j) in st for i in (-1, 0, 1) for j in (-1, 0, 1))
                     for a, b in zip(gx, gy)], bool)
    d = d[~near].sort_values(["frame", "rank"]).reset_index(drop=True)
    d["persist"] = persistence(d)
    return d

def persistence(d, win=50, cell=8):
    """share of the frames within +- win with a peak on the same spot (cell px, 3 x 3 cells)"""
    cx, cy = (d.x.to_numpy() // cell).astype(int), (d.y.to_numpy() // cell).astype(int)
    F = d.frame.to_numpy()
    groups = {}
    for k, f in zip(zip(cx, cy), F):
        groups.setdefault(k, []).append(f)
    groups = {k: np.unique(v) for k, v in groups.items()}
    out = np.zeros(len(d))
    for i, (a, b, f) in enumerate(zip(cx, cy, F)):
        s = []
        for da in (-1, 0, 1):
            for db in (-1, 0, 1):
                v = groups.get((a + da, b + db))
                if v is not None:
                    lo, hi = np.searchsorted(v, [f - win, f + win + 1])
                    s.append(v[lo:hi])
        out[i] = len(np.unique(np.concatenate(s))) / (2 * win + 1)
    return out


def tracklets(d, max_gap=2, r0=160.0, r1=25.0):
    """greedy frame-to-frame linking in pixels: a one-peak tracklet takes the nearest peak
    within r0, a moving one the nearest to its constant-velocity prediction within
    r1 + 0.5 * speed (px per frame) per frame of gap. Returns a tracklet id per row."""
    tid = np.full(len(d), -1)
    active = []    # [id, last frame, x, y, vx, vy, n]
    nxt = 0
    X, Y = d.x.to_numpy(float), d.y.to_numpy(float)
    F = d.frame.to_numpy()
    starts = np.flatnonzero(np.r_[True, F[1:] != F[:-1]])
    for a, b in zip(starts, np.r_[starts[1:], len(d)]):
        f = F[a]
        active = [t for t in active if f - t[1] <= max_gap]
        pairs = []
        for ti, t in enumerate(active):
            gap = f - t[1]
            if t[6] == 1:
                px, py, r = t[2], t[3], r0 * gap
            else:
                px, py = t[2] + t[4] * gap, t[3] + t[5] * gap
                r = (r1 + 0.5 * np.hypot(t[4], t[5])) * gap
            for i in range(a, b):
                dist = np.hypot(X[i] - px, Y[i] - py)
                if dist <= r:
                    pairs.append((dist / r, ti, i))
        pairs.sort()
        took_t, took_i = set(), set()
        for _, ti, i in pairs:
            if ti in took_t or i in took_i:
                continue
            t = active[ti]
            gap = f - t[1]
            vx, vy = (X[i] - t[2]) / gap, (Y[i] - t[3]) / gap
            if t[6] > 1:
                vx, vy = 0.5 * t[4] + 0.5 * vx, 0.5 * t[5] + 0.5 * vy
            t[1:7] = [f, X[i], Y[i], vx, vy, t[6] + 1]
            tid[i] = t[0]
            took_t.add(ti)
            took_i.add(i)
        for i in range(a, b):
            if i not in took_i:
                active.append([nxt, f, X[i], Y[i], 0.0, 0.0, 1])
                tid[i] = nxt
                nxt += 1
    return tid


def stitch(d, gaps=(3, 4), r1=20.0, min_speed=20.0):
    """join tracklets across a gap of 3-4 frames when the later one starts on the earlier
    one's constant-velocity line (a fast ball missed in a few frames): both >= 3 peaks with a
    mean score >= 0.5, the earlier one moving >= min_speed px per frame (stitching slow ones
    let merged pieces collide with others in the chain: DRH found 82 -> 69 %).
    Done after linking, so the longer gap cannot pull other peaks into a tracklet."""
    d = d.sort_values("frame")
    g = d.groupby("tid")
    n = g.size()
    sc = g.score.mean()
    ok_all = n[(n >= 3) & (sc >= 0.5)].index
    first = d[d.tid.isin(ok_all)].groupby("tid").head(2).groupby("tid")
    last = d[d.tid.isin(ok_all)].groupby("tid").tail(2).groupby("tid")
    F0, X0, Y0 = first.frame.first(), first.x.first(), first.y.first()
    F1 = last.frame.last()
    X1, Y1 = last.x.last(), last.y.last()
    VX = (last.x.last() - last.x.first()) / (last.frame.last() - last.frame.first()).replace(0, 1)
    VY = (last.y.last() - last.y.first()) / (last.frame.last() - last.frame.first()).replace(0, 1)
    starts = pd.DataFrame({"f0": F0, "x0": X0, "y0": Y0}).reset_index()
    by_f0 = {f: q for f, q in starts.groupby("f0")}
    parent = {}
    fast = np.hypot(VX, VY) >= min_speed
    for tid in fast[fast].index:
        f1 = F1[tid]
        for gap in gaps:
            q = by_f0.get(f1 + gap)
            if q is None:
                continue
            px, py = X1[tid] + VX[tid] * gap, Y1[tid] + VY[tid] * gap
            dist = np.hypot(q.x0 - px, q.y0 - py)
            r = (r1 + 0.3 * np.hypot(VX[tid], VY[tid])) * gap
            k = dist.idxmin()
            if dist[k] <= r and q.tid[k] not in parent.values():
                parent[q.tid[k]] = tid
                break
    def root(t):
        while t in parent:
            t = parent[t]
        return t
    return d.tid.map(lambda t: root(t) if t in parent else t)


def summarize(d, s0, w, static_cost, static_from):
    """one row per tracklet: frames, value, ends (position, velocity in m per frame)"""
    # a still ball scores high in every frame; markings flicker at lower scores
    weak = (d.score < 0.65).to_numpy()
    d = d.assign(v=w * (d.score - s0) - static_cost * np.maximum(0, d.persist - static_from) * weak)
    g = d.groupby("tid")
    t = g.agg(f0=("frame", "min"), f1=("frame", "max"), n=("frame", "size"), value=("v", "sum"),
              score=("score", "mean"))
    first = d.loc[g.frame.idxmin()].set_index("tid")
    last = d.loc[g.frame.idxmax()].set_index("tid")
    t["x0"], t["y0"], t["x1"], t["y1"] = first.x_m, first.y_m, last.x_m, last.y_m
    t["move"] = np.maximum(g.x_m.max() - g.x_m.min(), g.y_m.max() - g.y_m.min())
    t["inside"] = d.assign(i=d.x_m.between(-1, 41) & d.y_m.between(-1, 21)).groupby("tid").i.any()
    t["move_px"] = np.maximum(g.x.max() - g.x.min(), g.y.max() - g.y.min())
    t["fmid"] = g.frame.median().round().astype(int)
    t["xm"], t["ym"] = g.x_m.median(), g.y_m.median()
    # end velocity from the last (up to) 4 peaks
    tail = d.sort_values("frame").groupby("tid").tail(4).groupby("tid")
    dx = tail.x_m.last() - tail.x_m.first()
    dy = tail.y_m.last() - tail.y_m.first()
    df = (tail.frame.last() - tail.frame.first()).replace(0, 1)
    t["vx"], t["vy"] = (dx / df).clip(-2, 2), (dy / df).clip(-2, 2)
    return t.reset_index()


def chain(t, fps, gap_cost, vhid, jump_cost, link_s, restart, restart_out, move_in, rink=(40.0, 20.0),
          out_m=1.5, gap_cap_s=4.0, pts=None, max_overlap=3):
    """best sequence of tracklets; returns [(tracklet id, first frame used or None)].
    Two tracklets may overlap by up to max_overlap frames at a hand-over (the next one already
    took a weak peak while the previous was still running: a fast pass): the later one is then
    used from the frame after the earlier one ends (pts: tid -> frames, x_m, y_m, cumulative
    peak values, to cut it).
    A tracklet that ends more than out_m beyond the boards (or heads there within 3 frames) puts the ball
    out of play: the frames after it cost nothing, and only a tracklet that moves at least
    move_in m (6+ peaks, mean score >= 0.5) or a ball lying still with a player at it (t.still:
    free hit) can bring it back (cost restart_out); nothing else may follow it."""
    t = t.sort_values("f0").reset_index(drop=True)
    F0, F1 = t.f0.to_numpy(), t.f1.to_numpy()
    X0, Y0, X1, Y1 = (t[c].to_numpy() for c in ("x0", "y0", "x1", "y1"))
    VX, VY, V = t.vx.to_numpy(), t.vy.to_numpy(), t.value.to_numpy()
    ex, ey = X1 + 3 * VX, Y1 + 3 * VY
    OUT = (np.minimum(X1, ex) < -out_m) | (np.maximum(X1, ex) > rink[0] + out_m) \
        | (np.maximum(Y1, ey) > rink[1] + out_m) | (np.minimum(Y1, ey) < -out_m)
    MOVES = ((t.move.to_numpy() >= move_in) & (t.n.to_numpy() >= 6) & (t.score.to_numpy() >= 0.5)) \
        | t.still.to_numpy()
    n = len(t)
    score = np.full(n, -np.inf)
    prev = np.full(n, -1)
    cut = np.full(n, -1)
    TID = t.tid.to_numpy()
    K = int(round(link_s * fps))
    cap = gap_cap_s * fps
    reach = vhid / fps
    order1 = np.argsort(F1, kind="stable")     # by end frame
    F1s = F1[order1]
    best_s, best_i, j = -np.inf, -1, 0         # best chain in play ending more than K before
    out_s, out_i, jo = -np.inf, -1, 0          # best chain out of play ending before f
    for b in range(n):
        f = F0[b]
        while j < n and F1s[j] < f - K:
            k = order1[j]
            if not OUT[k] and score[k] > best_s:
                best_s, best_i = score[k], k
            j += 1
        while jo < n and F1s[jo] < f:
            k = order1[jo]
            if OUT[k] and score[k] > out_s:
                out_s, out_i = score[k], k
            jo += 1
        s, p = V[b] - restart, -1
        if best_i >= 0:
            v = best_s + V[b] - restart - gap_cost * min(f - F1[best_i] - 1, cap)
            if v > s:
                s, p = v, best_i
        if out_i >= 0 and MOVES[b]:
            v = out_s + V[b] - restart_out
            if v > s:
                s, p = v, out_i
        lo, hi = np.searchsorted(F1s, [f - K, f])    # ending in [f - K, f - 1]
        cand = order1[lo:hi]
        cand = cand[np.isfinite(score[cand]) & ~OUT[cand]]
        if len(cand):
            gap = (f - F1[cand]).astype(float)
            g3 = np.minimum(gap, 3)
            d_raw = np.hypot(X0[b] - X1[cand], Y0[b] - Y1[cand])
            d_mov = np.hypot(X0[b] - X1[cand] - VX[cand] * g3, Y0[b] - Y1[cand] - VY[cand] * g3)
            dist = np.minimum(d_raw, d_mov)
            link = (score[cand] - gap_cost * (gap - 1)
                    - jump_cost * np.maximum(0, dist - 1.0 - reach * gap))
            k = int(np.argmax(link))
            if link[k] + V[b] > s:
                s, p = link[k] + V[b], cand[k]
        c_b = -1
        if pts is not None and max_overlap > 0:
            # hand-over: a tracklet ending in [f, f + max_overlap - 1] that started before b
            lo2, hi2 = np.searchsorted(F1s, [f, f + max_overlap])
            cand2 = order1[lo2:hi2]
            cand2 = cand2[(F0[cand2] < f) & (F1[cand2] < F1[b]) & np.isfinite(score[cand2]) & ~OUT[cand2]]
            if len(cand2):
                fb, xb, yb, cvb = pts[TID[b]]
                for a_ in cand2:
                    q = np.searchsorted(fb, F1[a_] + 1)
                    if q >= len(fb):
                        continue
                    gap = fb[q] - F1[a_]
                    dist = np.hypot(xb[q] - X1[a_], yb[q] - Y1[a_])
                    v = (score[a_] - gap_cost * (gap - 1) - jump_cost * max(0.0, dist - 1.0 - reach * gap)
                         + V[b] - (cvb[q - 1] if q > 0 else 0.0))
                    if v > s:
                        s, p, c_b = v, a_, fb[q]
        score[b], prev[b], cut[b] = s, p, c_b
    ids, i = [], int(np.argmax(score)) if n else -1
    while i >= 0:
        ids.append((int(TID[i]), int(cut[i]) if cut[i] >= 0 else None))
        i = prev[i]
    return ids[::-1]


def fill_gaps(geom, out, fps, P, hold_m=1.6, short=3):
    """out: frames with the chosen peaks (src det) and NaN elsewhere -> gaps filled where we
    know enough (see the module doc); P: players per frame"""
    ok = np.flatnonzero(out.x.notna().to_numpy())
    for i0, i1 in zip(ok[:-1], ok[1:]):
        n = i1 - i0
        if n <= 1:
            continue
        r = np.arange(i0 + 1, i1)
        a, b = out.iloc[i0], out.iloc[i1]
        dist = np.hypot(b.x_m - a.x_m, b.y_m - a.y_m)
        pa, da, ox0, oy0 = nearest(P, int(a.frame), a.x_m, a.y_m)
        pb, db, ox1, oy1 = nearest(P, int(b.frame), b.x_m, b.y_m)
        if pa is not None and pa == pb and da <= hold_m and db <= hold_m and n <= 10 * fps:
            # with that player: player position + offset blended from one end to the other
            xs, ys = [], []
            for k, ii in enumerate(r):
                q = P.get(int(out.frame.iat[ii]))
                q = q[q.player == pa] if q is not None else None
                if q is None or not len(q):
                    break
                w = (k + 1) / n
                xs.append(q.x_m.iat[0] + (1 - w) * ox0 + w * ox1)
                ys.append(q.y_m.iat[0] + (1 - w) * oy0 + w * oy1)
            if len(xs) == len(r):
                qx, qy = geom.to_px(xs, ys)
                out.loc[r, "x_m"], out.loc[r, "y_m"] = xs, ys
                out.loc[r, "x"], out.loc[r, "y"] = qx, qy
                out.loc[r, "src"] = "player"
                continue
        if n <= short or (dist <= 1.0 + 1.0 * n / fps and n <= 2 * fps):
            for c in ("x", "y", "x_m", "y_m"):
                out.loc[r, c] = np.interp(r, [i0, i1], [out[c].iat[i0], out[c].iat[i1]])
            out.loc[r, "src"] = "fill"
    return out


def still_balls(t, P, fps, min_s=1.0, min_score=0.45, player_m=5.0, rink=(40.0, 20.0)):
    """tracklets that are a ball lying still in the rink with a player at it (a free hit
    being taken): at least min_s long, high score, moving < 1.5 m"""
    c = (t.n >= min_s * fps) & (t.score >= min_score) & (t.move < 1.5) \
        & t.xm.between(0, rink[0]) & t.ym.between(0, rink[1])
    ok = np.zeros(len(t), bool)
    for k in np.flatnonzero(c.to_numpy()):
        r = t.iloc[k]
        _, dist, _, _ = nearest(P, int(r.fmid), r.xm, r.ym)
        ok[k] = dist <= player_m
    return ok


def drop_detours(p, fps, max_s=1.0, still_m=0.5, away_px=30):
    """chosen peaks (with tracklet ids): a piece (cut at jumps > 25 px and gaps > 3
    frames) of at most max_s that does not move
    (< still_m) and lies at least away_px from where the path was before it, after which the
    path comes back closer than half that (within max_s + 0.5 s), is a detour to a
    fixed spot (a white dot, a shoe) while the ball was hidden -> removed"""
    p = p.sort_values("frame").reset_index(drop=True)
    drop = np.zeros(len(p), bool)
    # pieces: a new one at a jump > 25 px or a gap > 3 frames
    cut = (p.frame.diff() > 3) | (np.hypot(p.x.diff(), p.y.diff()) > 25)
    T = cut.cumsum().to_numpy()
    starts = np.flatnonzero(np.r_[True, T[1:] != T[:-1]])
    ends = np.r_[starts[1:], len(p)]
    for k in range(1, len(starts) - 1):
        a, b = starts[k], ends[k]
        q = p.iloc[a:b]
        if (q.frame.iat[-1] - q.frame.iat[0]) > max_s * fps:
            continue
        if max(q.x_m.max() - q.x_m.min(), q.y_m.max() - q.y_m.min()) >= still_m:
            continue
        A, B = p.iloc[a - 1], p.iloc[b]
        if B.frame - A.frame > (max_s + 0.5) * fps:
            continue
        # in pixels: far from the camera a meter is only a few pixels
        away = np.hypot(q.x.mean() - A.x, q.y.mean() - A.y)
        back = np.hypot(B.x - A.x, B.y - A.y)
        if away >= away_px and away >= 2 * back:
            drop[a:b] = True
    return p[~drop]


def drop_outliers(p, max_m=1.0, weak=0.5, near=8, rounds=3):
    """chosen peaks: a weak one that lies off the line between its neighbors (each within
    `near` frames; more than max_m + 0.15 m per frame between them) is a flip out and back,
    and a weak one at the end of a piece that jumps more than max_m + 0.5 m per frame to the
    rest -> removed (the gap gets filled)"""
    for _ in range(rounds):
        F, X, Y, S = (p[c].to_numpy() for c in ("frame", "x_m", "y_m", "score"))
        n = len(p)
        bad = np.zeros(n, bool)
        for i in range(n):
            if S[i] >= weak:
                continue
            lo = i > 0 and F[i] - F[i - 1] <= near
            hi = i < n - 1 and F[i + 1] - F[i] <= near
            if lo and hi:
                span = F[i + 1] - F[i - 1]
                w = (F[i] - F[i - 1]) / span
                ex, ey = X[i - 1] + w * (X[i + 1] - X[i - 1]), Y[i - 1] + w * (Y[i + 1] - Y[i - 1])
                bad[i] = np.hypot(X[i] - ex, Y[i] - ey) > max_m + 0.15 * span
            elif lo or hi:
                j = i - 1 if lo else i + 1
                bad[i] = np.hypot(X[i] - X[j], Y[i] - Y[j]) > max_m + 0.5 * abs(F[i] - F[j])
        if not bad.any():
            break
        p = p[~bad]
    return p


def still_bridges(d, fps, strong=0.5, px=8.0, min_s=0.5, max_s=4.0, syn_score=0.45):
    """a ball lying still is seen only weakly by the detector (three frames without motion):
    two strong peaks at the same spot (<= px) min_s-max_s apart -> the ball lay still there in
    between (no strong peak within 40 px in between: else it was moving there; for gaps over
    1 s at least one weak peak at the spot in between): synthetic peaks
    for the frames between (score syn_score, just above s0: any real peak wins; column syn)"""
    st = d[d.score >= strong].sort_values("frame")
    F, X, Y = st.frame.to_numpy(), st.x.to_numpy(float), st.y.to_numpy(float)
    have = set(zip(d.frame, (d.x // 4).astype(int), (d.y // 4).astype(int)))
    rows, used_until = [], {}
    for i in range(len(F)):
        lo, hi = np.searchsorted(F, [F[i] + int(min_s * fps), F[i] + int(max_s * fps) + 1])
        if hi <= lo:
            continue
        dd = np.hypot(X[lo:hi] - X[i], Y[lo:hi] - Y[i])
        k = np.flatnonzero(dd <= px)
        if not len(k):
            continue
        j = lo + k[0]
        # the ball must not be seen (strongly) moving near the spot in between: then it was not still
        between = slice(i + 1, j)
        if (np.hypot(X[between] - X[i], Y[between] - Y[i]) <= 40).any():
            continue
        # evidence for a longer gap: at least one (weak) peak at the spot in between
        if F[j] - F[i] > fps:
            mid = d[(d.frame > F[i]) & (d.frame < F[j])]
            if not (np.hypot(mid.x.to_numpy(float) - X[i], mid.y.to_numpy(float) - Y[i]) <= px).any():
                continue
        key = (round(X[i] / px), round(Y[i] / px))
        if used_until.get(key, -1) >= F[j]:
            continue
        used_until[key] = F[j]
        x, y = 0.5 * (X[i] + X[j]), 0.5 * (Y[i] + Y[j])
        for f in range(F[i] + 1, F[j]):
            rows.append((f, 9, x, y, syn_score))
    if not rows:
        return d.assign(syn=False)
    add = pd.DataFrame(rows, columns=["frame", "rank", "x", "y", "score"]).drop_duplicates("frame")
    return pd.concat([d.assign(syn=False), add.assign(syn=True)], ignore_index=True)



def build(geom, d, P, fps, a=Params()):
    """peaks (after load) -> (path, chosen pieces, tracklets, frames)"""
    d = still_bridges(d, fps)
    if d.syn.any():
        miss = d.syn & d.x_m.isna()
        d.loc[miss, "x_m"], d.loc[miss, "y_m"] = geom.to_m(d.x[miss].to_numpy(float), d.y[miss].to_numpy(float))
        d.loc[miss, "persist"] = 0.0
        d = d.sort_values(["frame", "rank"]).reset_index(drop=True)
    d = d.assign(tid=tracklets(d))
    d["tid"] = stitch(d)
    t = summarize(d, a.s0, 4.0, a.static_cost, 0.15)
    flies = (t.n >= 6) & (t.score >= 0.5) & (t.move_px >= 80)
    t = t[((t.n >= 2) | (t.score >= a.single)) & (t.inside | flies)].reset_index(drop=True)
    t["still"] = still_balls(t, P, fps, rink=a.rink)
    t.loc[t.still, "value"] = 4.0 * (t.score[t.still] - a.s0) * t.n[t.still]
    weak = (d.score < 0.65).to_numpy()
    dv = d.assign(v=4.0 * (d.score - a.s0) - a.static_cost * np.maximum(0, d.persist - 0.15) * weak)
    dv = dv[dv.tid.isin(set(t.tid))].sort_values("frame")
    pts = {k: (q.frame.to_numpy(), q.x_m.to_numpy(), q.y_m.to_numpy(), q.v.cumsum().to_numpy())
           for k, q in dv.groupby("tid")}
    ids = chain(t, fps, a.gap_cost, a.vhid, a.jump_cost, a.link_s, a.restart, a.restart_out, a.move_in,
                rink=a.rink, pts=pts)
    first = {k: c for k, c in ids}
    keep = d.tid.isin(set(first)) & (d.frame >= d.tid.map(lambda k: first.get(k) or -1))
    p = d[keep].sort_values(["frame", "score"]).drop_duplicates("frame", keep="last")
    syn_frames = set(p.frame[p.syn])
    p = drop_outliers(p[["frame", "x", "y", "x_m", "y_m", "score", "tid"]])
    p = drop_outliers(drop_detours(p, fps))[["frame", "x", "y", "x_m", "y_m", "score"]].assign(src="det")
    frames = np.arange(d.frame.min(), d.frame.max() + 1)
    out = pd.DataFrame({"frame": frames}).merge(p, how="left")
    out.loc[out.frame.isin(syn_frames), "src"] = "still"
    if not a.no_fill:
        out = fill_gaps(geom, out, fps, P)
    return out[out.x.notna()], len(ids), len(t), len(frames)


def run(game, log=print, **opts):
    fps = GameClock.of(game).fps
    geom = Geom.of(game)
    d = load(geom, pd.read_csv(game.path("ball_det")))
    P = players_by_frame(pd.read_csv(game.path("players"), usecols=["frame", "player", "x_m", "y_m"]))
    a = Params(**{k: v for k, v in opts.items() if k in Params.__dataclass_fields__})
    a.rink = geom.rink.size
    out, n_ids, n_t, n = build(geom, d, P, fps, a)
    out = out.round({"x": 1, "y": 1, "x_m": 2, "y_m": 2, "score": 3})
    out.to_csv(game.out("ball_path"), index=False)
    c = out.src.value_counts()
    log(f"{len(d)} peaks, {n_t} tracklets, {n_ids} chosen; of {n} frames: ball detected "
        f"{c.get('det', 0) / n:.0%}, with a player {c.get('player', 0) / n:.0%}, filled "
        f"{c.get('fill', 0) / n:.0%}, unknown {1 - len(out) / n:.0%}")
    return out
