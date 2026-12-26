"""Possession, touches, passes, balls out, free hits and shot candidates from the ball
(ball/flight.csv) and the players (port of ball_events.py; same rules and defaults).

  contacts   stretches where the low ball is in reach of one player who is clearly the nearest;
             our players only while on a shift
  controls   contacts >= min_ctrl s in which the ball moves with the player: possession
  touches    shorter contacts, classified by what the ball does: pass-by, release, one-touch
             pass, block, deflection; one-touch shots
  ball out / dead play / free hits; passes between consecutive anchors (same team: pass, other
             team: lost ball, ball out between: out); shots: fast balls towards a goal

Sides: all positions are first mirrored per period so that we attack x = 0 (settings.mirror_x);
the x_m / y_m of the shots file are in that frame ("as if we defended the right goal").

Output ball/events/{possession,controls,touches,passes,outs,freehits,shots}.csv
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..clock.model import GameClock
from ..core.settings import mirror_x
from ..data import lineup as LU

GOALS = {"own": (3.5, 10.0), "opp": (36.5, 10.0)}     # the goal each team attacks (normalized)
POST = 0.8                                            # half the goal width (1.6 m)


@dataclass
class Params:
    reach: float = 1.6        # m: ball within this of a player = in reach
    clear: float = 0.3        # m: the nearest opponent at least this much farther
    reach_free: float = 2.2   # m: reach when nobody contests the ball
    free: float = 1.5         # m: uncontested = the nearest opponent this much farther
    keep: float = 2.2         # m: the ball stays with its possessor within this
    hide: float = 1.0         # s: hidden moments inside a contact
    min_ctrl: float = 0.5     # s: a contact this long can be a control
    rel_speed: float = 4.0    # m/s: the ball moves with the player
    turn: float = 30.0        # deg: a touch must turn the ball more
    unsure: float = 2.5       # s: longer hand-overs are marked unsure
    launch: float = 5.0       # m/s: the ball leaving this fast = played away
    dead_speed: float = 0.7   # m/s: median player speed after a ball out below this = dead play
    shot_speed: float = 8.0   # m/s
    speed_per_m: float = 1.0  # m/s more per meter beyond 8 m
    shot_angle: float = 20.0  # deg beyond the goal mouth
    shot_dist: float = 22.0   # m: farthest shot
    merge: float = 1.5        # s: one shot per team within this
    goalie_ids: set = field(default_factory=set)
    D: object = None          # rink Dims (None = the large field)

    def goals(self):
        """the goal each team attacks (normalized: we defend the right goal)"""
        from ..core.geometry import LARGE
        D = self.D or LARGE
        return {"own": (D.GX[0], D.GY), "opp": (D.GX[1], D.GY)}

    def post(self):
        from ..core.geometry import LARGE
        return (self.D or LARGE).goal_w / 2


def prepare(ball, players, shifts, fps):
    """ball (flight table) and players -> (b indexed by frame, players with velocities); our
    players only while on a shift, nobody on the bench"""
    b = ball[ball.x_m.notna()].sort_values("frame").set_index("frame")
    p = players[["frame", "team", "player", "x_m", "y_m"]].copy()
    p["player"] = p.player.astype(str)
    p = p[p.y_m > -0.5]
    if shifts is not None:
        on = np.zeros(len(p), bool)
        own = (p.team == "own").to_numpy()
        F, PL = p.frame.to_numpy(), p.player.to_numpy()
        for r in shifts.itertuples():
            on |= own & (PL == str(r.player)) & (F >= r.start_frame) & (F <= r.end_frame)
        p = p[~own | on]
    p = p.sort_values(["player", "frame"])
    for c, v in (("x_m", "pvx"), ("y_m", "pvy")):
        d = p.groupby("player")[c].diff(4) / p.groupby("player").frame.diff(4) * fps
        p[v] = d.groupby(p.player).shift(-2).fillna(0).clip(-12, 12)
    return b, p


def velocity(b, fps, half=2):
    """floor velocity per known frame: a straight line over the known frames within +- half
    frames (at least 3 of them)"""
    F = b.index.to_numpy()
    X, Y = b.x_m.to_numpy(), b.y_m.to_numpy()
    vx, vy = np.full(len(F), np.nan), np.full(len(F), np.nan)
    for i in range(len(F)):
        lo, hi = np.searchsorted(F, [F[i] - half, F[i] + half + 1])
        if hi - lo >= 3:
            t = (F[lo:hi] - F[i]) / fps
            vx[i] = np.polyfit(t, X[lo:hi], 1)[0]
            vy[i] = np.polyfit(t, Y[lo:hi], 1)[0]
    return vx, vy


def nearest_players(b, p):
    """per known ball frame: nearest player (id, team, distance) and the nearest of the other
    team (distance); vectorised"""
    bb = pd.DataFrame({"frame": b.index, "bx": b.x_m.to_numpy(), "by": b.y_m.to_numpy()})
    m = bb.merge(p, on="frame")
    m["d"] = np.hypot(m.x_m - m.bx, m.y_m - m.by)
    m = m.sort_values(["frame", "d"])
    first = m.drop_duplicates("frame")
    out = first.set_index("frame")[["player", "team", "d", "pvx", "pvy"]].rename(
        columns={"player": "near", "team": "near_team", "d": "d1"})
    m = m.merge(first[["frame", "team"]].rename(columns={"team": "t1"}), on="frame")
    other = m[m.team != m.t1].drop_duplicates("frame").set_index("frame").d
    out["d_other"] = other
    out = out.reindex(b.index)
    out["d1"] = out.d1.fillna(np.inf)
    out["d_other"] = out.d_other.fillna(np.inf)
    return out


def contacts(b, near, vx, vy, pl, fps, a):
    """contact stretches (player, team, i0, i1, f0, f1, kind control / touch, rel speed).
    A contact starts when the ball (low) is in reach of a player who is clearly the nearest
    (opponents --clear m farther). It then sticks to him: it goes on while the ball stays within
    --keep m of him (a teammate being marginally nearer does not matter), across hidden moments
    of <= --hide s, and across another player's brief touch when the ball is back with him
    within 0.3 s; an opponent clearly nearer and in reach ends it."""
    F = b.index.to_numpy()
    X, Y = b.x_m.to_numpy(), b.y_m.to_numpy()
    z = b.z.fillna(0).to_numpy()
    P = {k: v for k, v in zip(zip(pl.frame, pl.player), zip(pl.x_m, pl.y_m, pl.pvx, pl.pvy, pl.team))}
    # in reach and clearly the nearest; with nobody contesting (the nearest opponent >= --free m
    # farther) the long stick counts: --reach-free
    cand = ((((near.d1 <= a.reach) & (near.d_other >= near.d1 + a.clear))
             | ((near.d1 <= a.reach_free) & (near.d_other >= near.d1 + a.free))) & (z <= 1.0)).to_numpy()

    def dist_to(i, p):
        q = P.get((F[i], p))
        return np.hypot(X[i] - q[0], Y[i] - q[1]) if q else np.inf

    def holds(i, p, team):
        d = dist_to(i, p)
        if d > a.keep or z[i] > 1.0:
            return False
        # an opponent clearly nearer and in reach takes over
        return not (near.near_team.iat[i] != team and near.d1.iat[i] <= a.reach and near.d1.iat[i] + a.clear < d)

    st, cur, i, n = [], None, 0, len(F)
    back = int(0.3 * fps)
    while i < n:
        if cur is not None:
            p, team, i0, li = cur
            if F[i] - F[li] <= a.hide * fps and holds(i, p, team):
                cur[3] = i
                i += 1
                continue
            # a brief touch by someone else: the ball back with him within 0.3 s
            j = i
            while j < n and F[j] - F[i] <= back and not holds(j, p, team):
                j += 1
            if j < n and F[j] - F[i] <= back and F[j] - F[li] <= a.hide * fps + back:
                cur[3] = j
                i = j + 1
                continue
            st.append(cur)
            cur = None
        if cand[i]:
            cur = [near.near.iat[i], near.near_team.iat[i], i, i]
        i += 1
    if cur is not None:
        st.append(cur)
    out = []
    for p, team, i0, i1 in st:
        rel = []
        for k in range(i0, i1 + 1):
            q = P.get((F[k], p))
            if q and np.isfinite(vx[k]):
                rel.append(np.hypot(vx[k] - q[2], vy[k] - q[3]))
        r = float(np.median(rel)) if rel else np.inf
        long_ = F[i1] - F[i0] >= a.min_ctrl * fps
        out.append((p, team, i0, i1, int(F[i0]), int(F[i1]), "control" if long_ and r <= a.rel_speed else "touch", r))
    return pd.DataFrame(out, columns=["player", "team", "i0", "i1", "f0", "f1", "kind", "rel"])


def turn(vx, vy, F, X, Y, f0, f1, fps, w=0.3, reappear=1.0):
    """the ball at a contact f0..f1: (deg turned, speed in, speed out) or None. Directions from
    the velocity w s before / after; when the ball is hidden right after (or before), from where
    it was at the contact to where it is next seen (<= reappear s). A still / slow ball (< 1.5
    m/s) set in motion (>= 5 m/s) is a release: returned as 180 deg."""
    W = int(w * fps)
    lo, hi = np.searchsorted(F, [f0 - W, f0])
    a_ = np.c_[vx[lo:hi], vy[lo:hi]]
    a_ = a_[np.isfinite(a_).all(1)]
    lo, hi = np.searchsorted(F, [f1 + 1, f1 + 1 + W])
    b_ = np.c_[vx[lo:hi], vy[lo:hi]]
    b_ = b_[np.isfinite(b_).all(1)]
    i0, i1 = np.searchsorted(F, f0), min(np.searchsorted(F, f1), len(F) - 1)
    if len(b_) < 2:        # hidden right after: to where it is seen next
        k = np.searchsorted(F, f1 + 1)
        if k < len(F) and F[k] - f1 <= reappear * fps:
            b_ = np.array([[(X[k] - X[i1]) / ((F[k] - f1) / fps), (Y[k] - Y[i1]) / ((F[k] - f1) / fps)]] * 2)
    if len(a_) < 2:        # hidden right before: from where it was last seen
        k = np.searchsorted(F, f0) - 1
        if k >= 0 and f0 - F[k] <= reappear * fps:
            a_ = np.array([[(X[i0] - X[k]) / ((f0 - F[k]) / fps), (Y[i0] - Y[k]) / ((f0 - F[k]) / fps)]] * 2)
    if len(a_) < 2 or len(b_) < 2:
        return None
    vi, vo = np.median(a_, 0), np.median(b_, 0)
    si, so = np.linalg.norm(vi), np.linalg.norm(vo)
    if si < 1.5 and so >= 5.0:
        return 180.0, float(si), float(so)
    if si < 1.0 or so < 1.0:
        return None
    return float(np.degrees(np.arccos(np.clip(vi @ vo / (si * so), -1, 1)))), float(si), float(so)


def outs_and_dead(b, near, speed, ct, pl, fps, a):
    """balls out (>= 4 frames beyond the boards), free hits (still ball >= 1 s with a player at it;
    taker, played frame) and dead intervals: a ball out after which the players stop (median
    speed <= --dead-speed in the 1-4 s after it) -> 1 s before the next free hit is played (or
    until the players speed up again), and the 3 s before a free hit without a ball out (the ball
    taken to the spot) up to 1 s before it is played."""
    F = b.index.to_numpy()
    X, Y = b.x_m.to_numpy(), b.y_m.to_numpy()
    L_, W_ = (a.D.L, a.D.W) if a.D is not None else (40.0, 20.0)
    beyond = (X < -0.5) | (X > L_ + 0.5) | (Y < -0.5) | (Y > W_ + 0.5)
    outs, i = [], 0
    while i < len(F):
        if beyond[i]:
            j = i
            while j + 1 < len(F) and beyond[j + 1] and F[j + 1] - F[j] <= 2:
                j += 1
            if j - i + 1 >= 4 and (not outs or F[i] - outs[-1] > 2 * fps):
                outs.append(int(F[i]))
            i = j + 1
        else:
            i += 1
    still = (speed < 0.4) & ~beyond & (near.d1.to_numpy() <= 2.5)
    frees, i = [], 0
    while i < len(F):
        if still[i]:
            j = i
            while j + 1 < len(F) and still[j + 1] and F[j + 1] - F[j] <= 3:
                j += 1
            if F[j] - F[i] >= fps:
                frees.append((int(F[i]), int(F[j]), near.near.iat[j], near.near_team.iat[j]))
            i = j + 1
        else:
            i += 1
    # a ball out only means dead play if the players stop: the median player speed in the 1-4 s
    # after it below --dead-speed m/s (a mislocated ball or play hidden behind the boards: the
    # players keep moving). The dead play lasts until 1 s before the next free hit is played
    # (<= 20 s) or else until the players speed up again (median over 1 s > 1.0 m/s)
    pv = pl.assign(v=np.hypot(pl.pvx, pl.pvy)).groupby("frame").v.median()
    roll = pv.rolling(int(fps), center=True, min_periods=1).median()
    dead = []
    for o in outs:
        after = pv.loc[o + int(fps): o + int(4 * fps)]
        if not len(after) or after.median() > a.dead_speed:
            continue
        nxt = [fr for fr in frees if fr[0] > o and fr[0] - o <= 20 * fps]
        if nxt:
            end = nxt[0][1] - int(fps)
        else:
            r = roll.loc[o + int(2 * fps): o + int(20 * fps)]
            up = r[r > 1.0]
            end = int(up.index[0]) if len(up) else o + int(20 * fps)
        dead.append((o, end))
    for s0, s1, _, _ in frees:
        if not any(d0 <= s0 <= d1 + fps for d0, d1 in dead):
            # the ball taken to the spot: dead only if the players are slow meanwhile (a ball
            # lying still in running play, or a very fast free hit, keeps play alive before it)
            before = pv.loc[s0 - int(3 * fps): s0]
            if len(before) and before.median() <= 1.0:
                dead.append((s0 - int(3 * fps), s1 - int(fps)))
    dead.sort()
    return outs, frees, dead


def in_dead(f0, f1, dead):
    return any(not (f1 < d0 or f0 > d1) for d0, d1 in dead)


def build_events(b, ct, vx, vy, outs, frees, dead, fps, a):
    """touch classes, anchors and passes / lost balls; plus one-touch shots (a turning touch
    sending the ball towards the goal the toucher's team attacks)"""
    F = b.index.to_numpy()
    X, Y = b.x_m.to_numpy(), b.y_m.to_numpy()
    # a contact running into dead play is cut where the dead play starts (not dropped)
    keep = []
    for r in ct.itertuples():
        f1 = r.f1
        for d0, d1 in dead:
            if r.f0 < d0 <= f1:
                f1 = d0 - 1
        if f1 >= r.f0 and not in_dead(r.f0, f1, dead):
            keep.append((r.player, r.team, r.i0, int(np.searchsorted(F, f1, side="right")) - 1, r.f0, f1,
                         r.kind if f1 - r.f0 >= a.min_ctrl * fps or r.kind == "touch" else "touch", r.rel))
    ct = pd.DataFrame(keep, columns=ct.columns)
    # the free-hit taker has the ball from 1 s before it is played
    fh = [(p, t, int(np.searchsorted(F, s1 - int(fps))), int(np.searchsorted(F, s1)), s1 - int(fps), s1,
           "control", 0.0) for s0, s1, p, t in frees]
    # (not when that player's control already covers it)
    fh = [r for r in fh if not ((ct.player == r[0]) & (ct.kind == "control") & (ct.f0 <= r[5]) & (ct.f1 >= r[4])).any()]
    if fh:
        ct = pd.concat([ct, pd.DataFrame(fh, columns=ct.columns)]).sort_values("f0").reset_index(drop=True)
    controls = ct[ct.kind == "control"]
    touches = ct[ct.kind == "touch"].copy()
    turns = [turn(vx, vy, F, X, Y, r.f0, r.f1, fps) for r in touches.itertuples()]
    touches["turn"] = [t[0] if t else np.nan for t in turns]
    touches["v_out"] = [t[2] if t else np.nan for t in turns]
    turning = touches[touches.turn > a.turn]
    # what comes next after a contact: a control or a turning touch
    nexts = pd.concat([controls, turning]).sort_values("f0")
    cls = []
    out_between = lambda f0, f1: any(f0 <= o <= f1 for o in outs)   # noqa: E731
    for r in touches.itertuples():
        if not (r.turn > a.turn):
            cls.append("pass_by")
            continue
        if r.turn == 180.0:            # a still ball set in motion: the start of a pass / shot
            cls.append("release")
            continue
        nx = nexts[nexts.f0 > r.f1].head(2)
        nxt = nx.head(1)
        # an opponent's brief touch (not a control) on the way does not stop a one-touch pass
        if len(nx) == 2 and nxt.team.iat[0] != r.team and nxt.kind.iat[0] == "touch":
            nxt = nx.iloc[1:2]
        prev = controls[controls.f1 < r.f0].tail(1)
        if len(nxt) and nxt.f0.iat[0] - r.f1 <= 1.5 * fps and not out_between(r.f1, nxt.f0.iat[0]) \
                and nxt.team.iat[0] == r.team and nxt.player.iat[0] != r.player:
            cls.append("one_touch")
        elif len(prev) and prev.team.iat[0] != r.team:
            cls.append("block")
        else:
            cls.append("deflection")
    touches["cls"] = cls
    # one-touch shots: a turning touch / release towards the attacked goal (direction from the
    # contact to where the ball is next seen), within the shot angle and distance
    ots = []
    for r in touches[touches.cls.isin(["one_touch", "block", "deflection", "release"])].itertuples():
        i1 = min(np.searchsorted(F, r.f1), len(F) - 1)
        k = np.searchsorted(F, r.f1 + 1)
        if k >= len(F) or F[k] - r.f1 > fps:
            continue
        gx, gy = a.goals()[r.team]
        u = np.array([X[k] - X[i1], Y[k] - Y[i1]])
        if np.linalg.norm(u) < 0.5:
            continue
        to = np.array([gx - X[i1], gy - Y[i1]])
        dist = np.linalg.norm(to)
        if dist > a.shot_dist or dist < 1.0:
            continue
        ang = np.degrees(np.arccos(np.clip(u @ to / (np.linalg.norm(u) * dist), -1, 1)))
        if ang <= np.degrees(np.arctan2(a.post(), dist)) + a.shot_angle:
            nxt = ct[(ct.f0 > r.f1) & (ct.f0 - r.f1 <= fps)].head(1)
            blocked = len(nxt) > 0 and nxt.team.iat[0] != r.team
            v = r.v_out if np.isfinite(r.v_out) else 0.0
            fast = v >= a.shot_speed + a.speed_per_m * max(0.0, dist - 8)
            if not (fast or (dist <= 12 and blocked)):
                continue           # a slow ball towards the goal from a duel is not a shot
            ots.append((int(r.f1), r.team, r.player, float(r.v_out) if np.isfinite(r.v_out) else np.nan,
                        float(X[i1]), float(Y[i1]), float(dist), blocked))
    one_shots = pd.DataFrame(ots, columns=["frame", "team", "shooter", "speed", "x_m", "y_m", "dist", "blocked"])
    # anchors: controls, one-touch passes, releases and one-touch shooters' touches
    shot_t = set(zip(one_shots.shooter, one_shots.frame))
    touches["shot"] = [(r.player, r.f1) in shot_t for r in touches.itertuples()]
    anchors = pd.concat([controls.assign(cls="control"),
                         touches[touches.cls.isin(["one_touch", "release"]) | touches.shot]]).sort_values("f0")
    sp = np.hypot(vx, vy)

    def launched(f1):
        """the ball leaves fast (>= --launch m/s within 0.6 s after the contact ends): a deliberate
        pass / shot, not a ball taken off the player"""
        lo, hi = np.searchsorted(F, [f1, f1 + int(0.6 * fps) + 1])
        v = sp[lo:hi]
        return bool(np.isfinite(v).any() and np.nanmax(v) >= a.launch)

    rows = []
    A = list(anchors.itertuples())
    for x, y in zip(A[:-1], A[1:]):
        if x.player == y.player and x.team == y.team:
            continue
        lch = launched(x.f1)
        out = [o for o in outs if x.f1 <= o <= y.f0]
        if out:
            # the ball out after him: a failed pass if he played it away, else no pass event
            rows.append(("out", x.player, x.team, int(x.f1), None, None, int(out[0]), False, None, lch))
            continue
        if in_dead(x.f1 + 1, y.f0 - 1, dead):
            continue
        kind = "pass" if x.team == y.team else "lost"
        if x.cls == "one_touch" and kind == "pass":
            kind = "one_touch_pass"
        if getattr(x, "shot", False) is True:
            kind = "shot"                     # what follows a shot is its result, not a pass
        blk = touches[(touches.cls.isin(["block", "deflection"])) & (touches.team != x.team)
                      & (touches.f0 > x.f1) & (touches.f1 < y.f0)]
        rows.append((kind, x.player, x.team, int(x.f1), y.player, y.team, int(y.f0),
                     (y.f0 - x.f1) / fps > a.unsure, blk.player.iat[0] if len(blk) else None,
                     lch or kind in ("pass", "one_touch_pass")))
    passes = pd.DataFrame(rows, columns=["kind", "from", "from_team", "f_from", "to", "to_team", "f_to",
                                         "unsure", "blocked_by", "launched"])
    # the ball ending with a goalie is (almost) never a pass in floorball: a save, a clearance
    # back to him, a ball caught: kind "to_goalie", left out of all pass numbers
    goalies = a.goalie_ids
    passes.loc[passes.to.isin(goalies) & passes.kind.isin(["pass", "one_touch_pass", "lost"]), "kind"] = "to_goalie"
    return controls, touches, passes, one_shots


def shot_candidates(b, vx, vy, near, owner, p, fps, a):
    """fast balls towards a goal: (frame, team, shooter, speed, x_m, y_m, distance)"""
    F = b.index.to_numpy()
    X, Y = b.x_m.to_numpy(), b.y_m.to_numpy()
    sp = np.hypot(vx, vy)
    pf = {f: q for f, q in p.groupby("frame")}
    out = []
    last = {"own": -10**9, "opp": -10**9}
    for i in np.flatnonzero(sp >= a.shot_speed):
        f = F[i]
        u = np.array([vx[i], vy[i]]) / sp[i]
        for team, (gx, gy) in a.goals().items():
            to = np.array([gx - X[i], gy - Y[i]])
            dist = np.linalg.norm(to)
            if dist > a.shot_dist or dist < 1.0:
                continue
            ang = np.degrees(np.arccos(np.clip(u @ to / dist, -1, 1)))
            mouth = np.degrees(np.arctan2(a.post(), dist))
            if ang > mouth + a.shot_angle:
                continue
            # the shot starts where the fast run started: walk back while fast
            j = i
            while j > 0 and F[i] - F[j - 1] <= 4 and sp[j - 1] >= 0.6 * a.shot_speed:
                j -= 1
            f0 = F[j]
            if f0 - last[team] < a.merge * fps:
                continue
            last[team] = f0
            # shooter: the owner just before, if of that team, else the nearest player of the team
            shooter = None
            for k in range(j, max(-1, j - int(fps)), -1):
                o = owner[k]
                if o is not None:
                    q = pf.get(F[k])
                    if q is not None and (q.player == o).any() and q[q.player == o].team.iat[0] == team:
                        shooter = o
                    break
            if shooter is None:
                q = pf.get(f0)
                if q is not None:
                    q = q[q.team == team]
                    if len(q):
                        d = np.hypot(q.x_m - X[j], q.y_m - Y[j])
                        if d.min() <= 3.0:
                            shooter = q.player.iat[int(np.argmin(d.to_numpy()))]
            out.append((int(f0), team, shooter, float(sp[i]), float(X[j]), float(Y[j]), float(np.hypot(gx - X[j], gy - Y[j]))))
    return pd.DataFrame(out, columns=["frame", "team", "shooter", "speed", "x_m", "y_m", "dist"])



def opp_goalies(pl):
    """the opponent's goalie tracks: in their goal area (x < 6 m, y 6-14 m) in > 60 % of >= 500 frames"""
    o_ = pl[pl.team == "opp"]
    ing = ((o_.x_m < 6) & o_.y_m.between(6, 14)).groupby(o_.player).agg(["mean", "size"])
    return set(ing[(ing["mean"] > 0.6) & (ing["size"] >= 500)].index)


def build(b, pl, fps, a):
    """-> dict of tables (possession, controls, touches, passes, outs, freehits, shots)"""
    a.goalie_ids = set(a.goalie_ids) | opp_goalies(pl)
    vx, vy = velocity(b, fps, half=3)
    speed = np.nan_to_num(np.hypot(vx, vy))
    near = nearest_players(b, pl)
    ct = contacts(b, near, vx, vy, pl, fps, a)
    outs, frees, dead = outs_and_dead(b, near, speed, ct, pl, fps, a)
    controls, touches, passes, one_shots = build_events(b, ct, vx, vy, outs, frees, dead, fps, a)
    owner = [None] * len(b)
    for r in pd.concat([controls, touches[touches.cls != "pass_by"]]).itertuples():
        for i in range(r.i0, r.i1 + 1):
            owner[i] = r.player
    shots = shot_candidates(b, vx, vy, near, owner, pl, fps, a)
    shots = shots[(shots.speed >= a.shot_speed + a.speed_per_m * np.maximum(0, shots.dist - 8))
                  & shots.shooter.notna()].reset_index(drop=True)
    shots["blocked"] = False
    shots["source"] = "fast ball"
    add = one_shots[[not ((shots.team == r.team) & ((shots.frame - r.frame).abs() <= a.merge * fps)).any()
                     for r in one_shots.itertuples()]].assign(source="one touch")
    shots = pd.concat([shots, add], ignore_index=True).sort_values("frame").reset_index(drop=True)
    F = b.index.to_numpy()
    own_f, team_f = {}, {}
    for r in controls.itertuples():
        for f in range(r.f0, r.f1 + 1):
            own_f[f], team_f[f] = r.player, r.team
    dead_f = np.zeros(len(F), bool)
    for d0, d1 in dead:
        dead_f |= (F >= d0) & (F <= d1)
    pos = pd.DataFrame({"frame": F, "owner": [own_f.get(f) for f in F], "team": [team_f.get(f) for f in F],
                        "dead": dead_f})
    return {"possession": pos, "controls": controls.drop(columns=["i0", "i1"]),
            "touches": touches.drop(columns=["i0", "i1"]), "passes": passes,
            "outs": pd.DataFrame({"frame": outs}),
            "freehits": pd.DataFrame(frees, columns=["still_from", "played", "taker", "team"]),
            "shots": shots}


def run(game, log=print, **opts):
    st = game.settings()
    clock = GameClock.of(game)
    fps = clock.fps
    ball = pd.read_csv(game.path("ball_flight"))
    players = pd.read_csv(game.path("players"), usecols=["frame", "team", "player", "x_m", "y_m"],
                          dtype={"player": str})
    # normalize: we attack x = 0 in every period
    ball["x_m"] = mirror_x(st, ball.x_m, clock.display(ball.frame.to_numpy())[1])
    players["x_m"] = mirror_x(st, players.x_m, clock.display(players.frame.to_numpy())[1])
    shifts = pd.read_csv(game.path("shifts"), dtype={"player": str}) if game.exists("shifts") else None
    b, pl = prepare(ball, players, shifts, fps)
    a = Params(**{k: v for k, v in opts.items() if k in Params.__dataclass_fields__})
    from ..core.geometry import dims
    a.D = dims(st)
    if game.exists("lineup"):
        a.goalie_ids = set(LU.goalies(LU.load(game.path("lineup"))))
    ev = build(b, pl, fps, a)
    for name, t in ev.items():
        t.to_csv(game.out("ball_events", f"{name}.csv"), index=False)
    passes, touches, controls = ev["passes"], ev["touches"], ev["controls"]
    k, tc = passes.kind.value_counts(), touches.cls.value_counts()
    log(f"{len(controls)} controls ({controls.team.value_counts().to_dict()}), touches {tc.to_dict()}; "
        f"passes {k.get('pass', 0)} + one-touch {k.get('one_touch_pass', 0)}, lost balls {k.get('lost', 0)} "
        f"({passes.unsure.sum()} unsure); {len(ev['outs'])} balls out, {len(ev['freehits'])} free hits; "
        f"{len(ev['shots'])} shots")
    return ev
