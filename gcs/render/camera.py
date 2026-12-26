"""Virtual camera (port of fakepan.py's camera path): a pinhole camera that pans, tilts and zooms
to follow the play, rendered straight from the fisheye original. The algorithm functions are
copied from fakepan.py unchanged; data comes from the game folder, the lens from the game's
lens profile. Main camera only (the October-2026 second camera is not part of the Studio).

    cam = Camera.of(game)                          # lens, rink pose
    pan, tilt, fov = cam.path(frames, params, fps) # per frame of the game video (radians)
    img = cam.render(src_img, pan, tilt, fov, (1920, 1080))

Params: fakepan.py's options with the same defaults (Params.portrait() for the square view of
the vertical video).
"""
import json
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, median_filter, minimum_filter1d

from ..video import lens as L

HEAD = 1.8   # m above the feet


@dataclass
class Params:
    size: tuple = (1920, 1080)
    hold: float = 0.7
    margin: float = 2.0
    top_bias: float = 0.25
    rel_margin: float = 0.12
    smooth: float = 0.5
    smooth_zoom: float = 0.9
    max_pan: float = 45.0
    min_fov: float = 55.0
    bench_y: float = 0.75
    max_fov: float = 90.0
    goal_zone: float = 6.0
    alone: float = 10.0
    leave: float = 4.0
    leave_dist: float = 8.0
    change_y: float = 4.0
    focus_weight: float = 6.0
    focus_time: float = 6.0
    must: bool = False
    must_goal: float = 3.0
    must_max_fov: float = 75.0
    focus_near: int = 0
    push: tuple = None
    push_time: float = 4.0
    focus_lead: float = 2.5
    stick: float = 1.5
    ball_margin: float = 4.0
    neutral_fov: float = 80.0
    ramp: float = 3.0
    alt: bool = False

    @classmethod
    def portrait(cls, **kw):
        """the square view of the vertical video (fakepan --portrait defaults)"""
        return cls(**{"size": (1080, 1080), "max_fov": 60.0, "min_fov": 45.0, "top_bias": 0.7, **kw})


class Src:
    """the fisheye original: lens model at its size"""
    def __init__(self, K, D, W, H):
        self.K, self.D, self.W, self.H = K, D, W, H


@lru_cache(maxsize=4)
def _tracks(path):
    return pd.read_csv(path, usecols=["frame", "track_id", "x1", "y1", "x2", "y2"])


@lru_cache(maxsize=4)
def _players(path):
    return pd.read_csv(path, usecols=["frame", "team", "x_m", "y_m"])


def tracks_table(g):
    return _tracks(str(g.path("tracks")))


def players_table(g):
    return _players(str(g.path("players")))


@lru_cache(maxsize=2)
def _players_ids(path):
    return pd.read_csv(path, usecols=["frame", "player", "team", "x_m", "y_m", "track_id"])

def camera_pose(rink, Ku):
    """Rink plane in camera coordinates (meters): M (3x3) with X = M @ [x, y, 1] and
    the world 'up' unit vector, both in undistorted-camera coordinates."""
    H = np.array(rink["H_m_to_px"], float)
    M = np.linalg.inv(Ku) @ H
    lam = np.linalg.norm(M[:, 0])   # scale: r1 has unit length
    M = M / lam
    if M[2, 2] < 0:
        M = -M
    n = np.cross(M[:, 0], M[:, 1])
    n /= np.linalg.norm(n)
    up = n if n @ (-M[:, 2]) > 0 else -n   # the camera is above the floor
    return M, up


def level_frame(up):
    """Axes of a level camera looking along the source camera's forward direction:
    x0 right, d0 down (= -up), z0 forward (horizontal)."""
    d0 = -up
    z = np.array([0.0, 0.0, 1.0])
    z0 = z - (z @ d0) * d0
    z0 /= np.linalg.norm(z0)
    x0 = np.cross(d0, z0)
    return x0, d0, z0


def angles(v, frame):
    """Pan (right +) and tilt (down +) of rays v (N x 3) in the level frame (radians)."""
    x0, d0, z0 = frame
    a, b, c = v @ x0, v @ d0, v @ z0
    return np.arctan2(a, c), np.arctan2(b, np.hypot(a, c))


def rotation(pan, tilt, frame):
    """R for cv2.fisheye.initUndistortRectifyMap: rows = virtual camera axes (right,
    down, forward) in source-camera coordinates."""
    x0, d0, z0 = frame
    h = np.cos(pan) * z0 + np.sin(pan) * x0
    f = np.cos(tilt) * h + np.sin(tilt) * d0
    r = np.cos(pan) * x0 - np.sin(pan) * z0
    d = np.cross(f, r)
    return np.stack([r, d, f])


def included(g, goal_zone, alone, goalie_alone=8.0, D=None):
    """People to keep in view in one frame: a goalie in the goal area (4 x 5 m, 2.85 m
    from the end boards, generously) with nobody within goalie_alone m, and a group of
    at most two people near an end more than `alone` m (in x) from the rest (e.g. our
    goalie and a player heading for the change) are left out."""
    from ..core.geometry import LARGE
    D = D or LARGE
    x, y = g.x_m.to_numpy(), g.y_m.to_numpy()
    keep = np.ones(len(x), bool)
    if len(x) < 4:
        return keep
    reach = D.goal_line - 0.65 + D.area_depth + 0.65        # the goal area, generously (7.5 m on the large field)
    in_goal = ((x <= reach) | (x >= D.L - reach)) & (np.abs(y - D.GY) <= D.area_width / 2 + 1.0)
    for j in np.flatnonzero(in_goal):
        d = np.hypot(x - x[j], y - y[j])
        d[j] = np.inf
        if d.min() > goalie_alone:
            keep[j] = False
    for _ in range(2):   # end groups, both ends
        k = np.flatnonzero(keep)
        o = k[np.argsort(x[k])]
        if len(o) < 4:
            break
        for grp, rest in ((o[:1], o[1:]), (o[:2], o[2:]), (o[-1:], o[:-1]), (o[-2:], o[:-2])):
            xs = x[grp]
            near_end = (xs < goal_zone).all() or (xs > D.L - goal_zone).all()
            if near_end and np.abs(x[rest][:, None] - xs[None]).min() > alone:
                keep[grp] = False
                break
    return keep


def max_fov(pan, tilt, frame, aspect, hi, src):
    """Largest horizontal fov (rad, <= hi) whose picture stays inside the fisheye frame
    (border points projected with the lens model)."""
    u = np.linspace(-1, 1, 9)
    border = np.r_[np.c_[u, -np.ones(9)], np.c_[u, np.ones(9)], np.c_[-np.ones(9), u],
                   np.c_[np.ones(9), u]]
    R = rotation(pan, tilt, frame)

    def ok(fov):
        tx = np.tan(fov / 2)
        rays = np.c_[border[:, 0] * tx, border[:, 1] * tx / aspect, np.ones(len(border))]
        v = rays @ R   # source-camera rays (R rows = virtual axes)
        if (v[:, 2] <= 0.05).any():
            return False
        px, _ = cv2.fisheye.projectPoints(v[None].astype(np.float64), np.zeros(3), np.zeros(3),
                                          src.K, src.D)
        px = px[0]
        return ((px[:, 0] >= 0) & (px[:, 0] < src.W - 1) & (px[:, 1] >= 0)
                & (px[:, 1] < src.H - 1)).all()
    if ok(hi):
        return hi
    lo, h = np.deg2rad(5), hi
    for _ in range(14):
        m = (lo + h) / 2
        lo, h = (m, h) if ok(m) else (lo, m)
    return lo


def bench_zones(pl, fps, L_=40):
    """x ranges (m) of both benches: ours from where our players stand within 0.5 m of
    the front boards (5-95 %), theirs from where their positions pile up within 1 m of
    the front boards (runs >= 2.5 x the median per meter around the peak)."""
    zones = []
    o = pl[(pl.team == "own") & (pl.y_m < 0.5)]
    if len(o) > 10 * fps:
        zones.append(tuple(o.x_m.quantile([0.02, 0.98])))
    nb = pl[(pl.team == "opp") & (pl.y_m >= 0) & (pl.y_m < 1.0)]
    n_ = int(round(L_))
    per_m = nb.groupby(nb.x_m.astype(int).clip(0, n_)).size().reindex(range(n_ + 1), fill_value=0)
    if per_m.max() > 0:
        thr = 2.5 * per_m[per_m > 0].median()
        k = int(per_m.idxmax())
        a = b = k
        while a > 0 and per_m[a - 1] >= thr:
            a -= 1
        while b < n_ and per_m[b + 1] >= thr:
            b += 1
        zones.append((a - 1.0, b + 2.0))
    return zones


def alt_rays(d, R, t, head=1.85, half_w=0.35):
    """Second camera: 4 points per person from the rink position (m), like the box
    corners: head left / right, feet left / right, as rays in that camera (R, t:
    world -> camera)."""
    x, y = d.x_m.to_numpy(), d.y_m.to_numpy()
    P = np.stack([np.c_[x - half_w, y, np.full_like(x, head)], np.c_[x + half_w, y, np.full_like(x, head)],
                  np.c_[x - half_w, y, np.zeros_like(x)], np.c_[x + half_w, y, np.zeros_like(x)]],
                 1).reshape(-1, 3)
    return P @ R.T + t


def players_as_tracks(g, frames, pad):
    """the players file in the shape people() needs (the second camera has no boxes):
    who = number / opponent id, track_id = (player, track) per stretch."""
    pl = _players_ids(str(g.path("players")))
    pl = pl[pl.frame.between(frames[0], frames[-1] + pad)].dropna(subset=["x_m", "y_m"])
    num = pl.player.astype(str)
    who = np.where(num.str.fullmatch(r"\d+"), "n" + num, "t" + num)
    key = pd.Series(list(zip(num, pl.track_id.fillna(-1))), index=pl.index)
    return pl.assign(who=who, track_id=pd.factorize(key)[0])


def people(g, frames, Ku, H_px_to_m, args, fps, alt=None, focus=None):
    """Per data frame: rays (box corners, undistorted pixels -> camera rays) and rink
    positions of the people to show. Left out: referees / spectators (labeled rr),
    people behind the front boards (y < 0), bench tracks (>= 80 % of the track within
    --bench-y of the front boards), people within --bench-y who were not >= 1.5 m out
    on the rink within +-5 s (at the bench; a ball carrier along the boards stays),
    people about to leave
    (at the bench within --leave s) and more than --leave-dist m (in x) from the
    others, and a lone far goalie. Our players are followed across tracks by number.
    {frame: (rays (4k x 3), positions (k x 2))}
    alt = (R, t): rays in a second camera from the rink positions of players_<g>.csv.gz."""
    pad = int(round(args.leave * fps)) + 1
    if alt is not None:
        tr = players_as_tracks(g, frames, pad)
    else:
        tr = load_tracks(g, frames, pad, H_px_to_m)
    return select_people(tr, g, frames, Ku, args, fps, alt, pad, focus)


def load_tracks(g, frames, pad, H_px_to_m):
    tr = tracks_table(g)
    tr = tr[tr.frame.between(frames[0], frames[-1] + pad)]
    lab = {}
    if g.exists("labels"):
        L = json.loads(g.path("labels").read_text(encoding="utf-8"))
        lab = {int(k): v for k, v in L["labels"].items()}
        for t, f, n in L.get("splits", []):   # split ids: their own labels
            m = (tr.track_id == t) & (tr.frame >= f)
            tr.loc[m, "track_id"] = n
        tr = tr[tr.track_id.map(lab) != "rr"]
    cx, fy = (tr.x1 + tr.x2).to_numpy() / 2, tr.y2.to_numpy()
    q = np.c_[cx, fy, np.ones(len(tr))] @ np.asarray(H_px_to_m).T
    tr = tr.assign(x_m=q[:, 0] / q[:, 2], y_m=q[:, 1] / q[:, 2])
    tr = tr[tr.x_m.between(-1, 41) & (tr.y_m <= 21)]
    # identity: our players by number (across tracks), everybody else by track
    num = tr.track_id.map(lab).fillna("")
    tr["who"] = np.where(num.str.fullmatch(r"\d+") & (num != "00"), "n" + num,
                         "t" + tr.track_id.astype(str))
    tr["team"] = np.where(num == "00", "opp", np.where(num.str.fullmatch(r"\d+"), "own", ""))
    return tr


def focus_ramp(fr, fc, fps):
    """0 .. 1: rises over --focus-time s up to --focus-lead s before the clock stop (the
    stop lags the goal), held until 1 s after the stop, gone 2 s later"""
    t = (np.asarray(fr, float) - fc["frame"]) / fps
    lead = fc.get("lead", 0.0)
    up = np.clip((t + lead + fc["time"]) / fc["time"], 0, 1)
    down = np.clip(1 - (t - 1.0) / 2.0, 0, 1)
    return np.where(t <= -lead, up, np.where(t <= 1.0, 1.0, down))


def select_people(tr, g, frames, Ku, args, fps, alt, pad, focus=None):
    tr = tr.sort_values(["who", "frame"])
    at_b = tr.y_m < args.bench_y
    bench_track = at_b.groupby(tr.track_id).transform("mean") >= 0.8
    # near the front boards only counts for someone really on the rink (>= 1.5 m out)
    # within +-5 s: a ball carrier along the boards, not the people at the benches
    w = int(round(10 * fps)) | 1
    on = (tr.y_m >= 1.5).astype(float)
    recent = on.groupby(tr.who).transform(
        lambda s: s.rolling(w, center=True, min_periods=1).max()) > 0
    # at the bench within --leave s (the identity's future positions)
    fut = (at_b.astype(float).groupby(tr.who)
           .transform(lambda s: s[::-1].rolling(pad, min_periods=1).max()[::-1]))
    tr["leaving"] = (fut > 0) & ~at_b
    back = int(round(2 * fps)) + 1   # at the bench within the last 2 s: just came on
    past = at_b.astype(float).groupby(tr.who).transform(
        lambda s: s.rolling(back, min_periods=1).max())
    tr["arriving"] = (past > 0) & ~at_b
    keep = (tr.y_m >= 0) & ~bench_track & ~(at_b & ~recent)
    tr = tr[keep & tr.frame.between(frames[0], frames[-1])]
    # low priority: within --change-y of the front boards in front of a bench (a line
    # change): shown when everybody fits, left out first when not
    low = np.zeros(len(tr), bool)
    from ..core.geometry import dims
    D = dims(g)
    for a, b in bench_zones(players_table(g), fps, D.L):
        low |= ((tr.y_m < args.change_y) & tr.x_m.between(a, b)).to_numpy()
    low |= (tr.leaving | tr.arriving).to_numpy()   # changing: on the way to / from the bench
    tr = tr.assign(low=low)
    # weights for the window choice when not everybody fits: 1, plus the goal focus
    # (portrait goal clips): the scorer counts more towards the goal
    w_ = np.ones(len(tr))
    fr_arr = tr.frame.to_numpy()
    scorers = {}
    for k, fc in enumerate(focus or []):
        who = fc.get("who")
        scorers[k] = who   # None (their goals, unknown scorer): only the goal is weighted
        if who is not None:
            m = (tr.who == who).to_numpy()
            w_[m] += fc["weight"] * focus_ramp(fr_arr[m], fc, fps)
    mu_ = np.zeros(len(tr), bool)
    if args.must:
        for who in scorers.values():
            if who is not None:
                mu_ |= (tr.who == who).to_numpy()
    tr = tr.assign(w=w_, mu=mu_)
    Ki = np.linalg.inv(Ku) if Ku is not None else None
    out = {}
    for f, d in tr.groupby("frame"):
        if d.leaving.any() and (~d.leaving).sum() >= 3:   # leaving and away from play
            mid = d.x_m[~d.leaving].median()
            spread = d.x_m[~d.leaving].quantile([0.1, 0.9]).to_numpy()
            off = np.maximum(spread[0] - d.x_m, d.x_m - spread[1]).clip(lower=0)
            d = d[~(d.leaving & ((off > args.leave_dist) | (abs(d.x_m - mid) > 2 * args.leave_dist)))]
        keep_ = included(d, args.goal_zone, args.alone, D=D)
        for who in scorers.values():   # the scorer always stays in
            if who is not None:
                keep_ |= (d.who == who).to_numpy()
        d = d[keep_]
        if args.focus_near and focus:   # only the scorer (or the goal) and the k nearest
            sc_ = [w_ for w_ in scorers.values() if w_ is not None]
            a_ = d[d.who.isin(sc_)]
            if len(a_):
                anchor = a_[["x_m", "y_m"]].to_numpy()[0]
            else:
                act = [fc for fc in focus if focus_ramp(np.array([f]), fc, fps)[0] >= 0.4]
                anchor = np.array([act[0]["gx"], D.GY]) if act else None
            if anchor is not None and len(d) > args.focus_near + 1:
                dist = np.hypot(d.x_m - anchor[0], d.y_m - anchor[1]).to_numpy()
                d = d.iloc[np.argsort(dist)[:args.focus_near + (1 if len(a_) else 0)]]
        if alt is not None:
            rays_ = alt_rays(d, *alt)
        else:
            c = np.stack([np.c_[d.x1, d.y1], np.c_[d.x2, d.y1], np.c_[d.x1, d.y2],
                          np.c_[d.x2, d.y2]], 1).reshape(-1, 2)   # 4 corners per person
            rays_ = np.c_[c, np.ones(len(c))] @ Ki.T
        xy, lo, ww, mm = np.c_[d.x_m, d.y_m], d.low.to_numpy(), d.w.to_numpy(), d.mu.to_numpy()
        for fc in focus or []:   # the goal itself as one more "person" near the goal
            r = float(focus_ramp(np.array([f]), fc, fps)[0])
            tg = (f - fc["frame"]) / fps
            must_g = args.must and -args.must_goal <= tg <= 1.0
            if r >= 0.4 or must_g:
                hw, gh = D.goal_w / 2, (1.15 if D.goal_w > 1.2 else 0.6)
                gp = np.array([[fc["gx"], D.GY - hw, gh], [fc["gx"], D.GY + hw, gh],
                               [fc["gx"], D.GY - hw, 0.0], [fc["gx"], D.GY + hw, 0.0]])
                rays_ = np.r_[rays_, fc["rays"](gp)]
                xy = np.r_[xy, [[fc["gx"], D.GY]]]
                lo = np.r_[lo, False]
                ww = np.r_[ww, fc["weight"] * r]
                mm = np.r_[mm, must_g]
        out[f] = (rays_, xy, lo, ww, mm)
    return out


_caps = {}


def cap_table(frame, aspect, hi, src):
    """cap(pan, tilt) -> largest fov inside the fisheye frame (max_fov on a 1-deg grid,
    interpolated). Kept per camera and shape (~2 s to build; the clip editor asks often)."""
    key = (id(src), np.asarray(frame).tobytes(), round(float(aspect), 5), round(float(hi), 6))
    if key not in _caps:
        if len(_caps) > 32:
            _caps.clear()
        _caps[key] = _cap_table(frame, aspect, hi, src)
    return _caps[key]


def _cap_table(frame, aspect, hi, src):
    from scipy.interpolate import RegularGridInterpolator
    P = np.deg2rad(np.arange(-70, 71, 2.0))
    T = np.deg2rad(np.arange(-10, 46, 1.0))
    C = np.array([[max_fov(a, b, frame, aspect, hi, src) for b in T] for a in P])
    f = RegularGridInterpolator((P, T), C, bounds_error=False, fill_value=None)

    def cap(pa, ti):
        pa, ti = np.broadcast_arrays(np.atleast_1d(pa), np.atleast_1d(ti))
        return f(np.c_[pa.ravel(), ti.ravel()]).reshape(pa.shape)
    return cap


def path(rays, frames, frame, args, fps, ball=None, lim=None, src=None):
    """Smoothed pan, tilt (rad) and horizontal field of view (rad) per frame.
    rays: {frame: (rays, positions, low, weights, must)} of the people to show (must:
    always in the picture, the fov may grow to --must-max-fov for them); ball: {frame:
    ray} (optional); lim: (min fov, max fov) per frame in rad (default --min/--max-fov)."""
    n = len(frames)
    if lim is None:
        minf = np.full(n, np.deg2rad(args.min_fov))
        maxf = np.full(n, np.deg2rad(args.max_fov))
    else:
        minf, maxf = lim
    pts_m = [None] * n
    lo_p, hi_p, lo_t, hi_t = (np.full(n, np.nan) for _ in range(4))
    pts = [None] * n
    bp, bt = np.full(n, np.nan), np.full(n, np.nan)   # ball pan / tilt per frame
    prev_c = None   # center of the window chosen when not everybody fits
    for i, f in enumerate(frames):
        if ball is not None and f in ball:
            pb, tb = angles(ball[f][0][None], frame)
            bp[i], bt[i] = pb[0], tb[0]
        if f not in rays:
            continue
        v, xy, low, *wl = rays[f]
        wp = wl[0] if wl else np.ones(len(xy))
        mu = wl[1] if len(wl) > 1 else np.zeros(len(xy), bool)
        if not len(v):
            continue
        pa, ti = angles(v, frame)
        room = (maxf[i] - 2 * np.deg2rad(args.margin)) / (1 + 2 * args.rel_margin)
        mlo = mhi = None
        if mu.any():   # the must-see people: the window has to hold them
            pm = pa.reshape(-1, 4)[mu]
            mlo, mhi = pm.min(), pm.max()
            room = max(room, mhi - mlo)
            pts_m[i] = v.reshape(-1, 4, 3)[mu].reshape(-1, 3)
        if pa.max() - pa.min() > room:
            # not everybody fits: first leave out the people at a line change ...
            if low.any() and (~low).any():
                kp = ~low | mu
                keep = np.repeat(kp, 4)
                v, pa, ti, low, wp, mu = v[keep], pa[keep], ti[keep], low[kp], wp[kp], mu[kp]
            if pa.max() - pa.min() > room:
                # ... then keep the window of that width with the most people in it
                # (people near the bench count a third)
                pp = pa.reshape(-1, 4)
                c, lo_, hi_ = pp.mean(1), pp.min(1), pp.max(1)
                wgt = np.where(low, 1 / 3, wp)
                # sticky: the window holding the previous choice gets a bonus, so the
                # camera commits to one side instead of averaging both
                best, bw = None, -1.0
                for a in np.sort(lo_):
                    if mlo is not None and not (a <= mlo + 1e-9 and mhi <= a + room + 1e-9):
                        continue
                    inside = (lo_ >= a) & (hi_ <= a + room)
                    sc = wgt[inside].sum()
                    if prev_c is not None and a <= prev_c <= a + room:
                        sc += args.stick
                    if sc > bw + 1e-9:
                        best, bw = inside, sc
                if best is not None and best.any():
                    keep = np.repeat(best, 4)
                    v, pa, ti = v[keep], pa[keep], ti[keep]
                    prev_c = (pa.min() + pa.max()) / 2
            else:
                prev_c = None
        else:
            prev_c = None
        lo_p[i], hi_p[i], lo_t[i], hi_t[i] = pa.min(), pa.max(), ti.min(), ti.max()
        pts[i] = v
    t = np.arange(n)
    for a in (lo_p, hi_p, lo_t, hi_t):   # frames without players: interpolate
        ok = np.isfinite(a)
        a[~ok] = np.interp(t[~ok], t[ok], a[ok])
    w = max(1, int(round(2 * args.hold * fps)) | 1)
    lo_p, lo_t = minimum_filter1d(lo_p, w), minimum_filter1d(lo_t, w)
    hi_p, hi_t = maximum_filter1d(hi_p, w), maximum_filter1d(hi_t, w)
    m = np.deg2rad(args.margin)
    lo_p, hi_p = lo_p - m - args.rel_margin * (hi_p - lo_p), hi_p + m + args.rel_margin * (hi_p - lo_p)
    lo_t, hi_t = lo_t - m - args.rel_margin * (hi_t - lo_t), hi_t + m + args.rel_margin * (hi_t - lo_t)
    pan = (lo_p + hi_p) / 2
    aspect = args.size[0] / args.size[1]
    # horizontal fov needed for the width and for the height
    need_w = hi_p - lo_p
    need_h = 2 * np.arctan(np.tan((hi_t - lo_t) / 2) * aspect)
    fov = np.clip(np.maximum(need_w, need_h), minf, maxf)
    # vertical slack (picture taller than the play): --top-bias of it goes below the
    # play, so less hall wall above the far boards
    vfov = 2 * np.arctan(np.tan(fov / 2) / aspect)
    slack = np.maximum(vfov - (hi_t - lo_t), 0)
    tilt = (lo_t + hi_t) / 2 + args.top_bias * slack / 2
    if np.isfinite(bp).any():
        # the ball as a backstop: when everybody fits, it changes nothing; when not (the
        # play spread over the rink), the camera moves just enough to keep the ball in
        # the picture (--ball-margin from the edge), giving up the people farthest away.
        # Ball positions smoothed (0.3 s) and held over gaps of up to 1 s only.
        ok = np.isfinite(bp)
        idx = np.flatnonzero(ok)
        gap = np.full(n, np.inf)
        if len(idx):
            nxt = idx[np.clip(np.searchsorted(idx, t), 0, len(idx) - 1)]
            prv = idx[np.clip(np.searchsorted(idx, t, side="right") - 1, 0, len(idx) - 1)]
            gap = np.minimum(np.abs(nxt - t), np.abs(t - prv))
        valid = gap <= fps
        k5 = int(round(fps / 2)) | 1   # median over 0.5 s: single wrong positions out
        bpi = gaussian_filter1d(median_filter(np.interp(t, idx, bp[ok]), k5), 0.3 * fps)
        bti = gaussian_filter1d(median_filter(np.interp(t, idx, bt[ok]), k5), 0.3 * fps)
        mb = np.deg2rad(args.ball_margin)
        half_h = fov / 2 - mb
        half_v = np.arctan(np.tan(fov / 2) / aspect) - mb
        pan = np.where(valid, np.clip(pan, bpi - half_h, bpi + half_h), pan)
        tilt = np.where(valid, np.clip(tilt, bti - half_v, bti + half_v), tilt)
    s = args.smooth * fps
    pan, tilt = gaussian_filter1d(pan, s), gaussian_filter1d(tilt, s * 1.5)
    fov = np.exp(gaussian_filter1d(np.log(fov), args.smooth_zoom * fps))
    # pan speed limit (deg/s), forwards and backwards for symmetry - before the
    # checks below, so they see the final pan
    vmax = np.deg2rad(args.max_pan) / fps
    for _ in range(2):
        for rng in (range(1, n), range(n - 2, -1, -1)):
            for i in rng:
                j = i - 1 if rng.step == 1 else i + 1
                pan[i] = pan[j] + np.clip(pan[i] - pan[j], -vmax, vmax)
    if np.isfinite(bp).any():   # the ball again after smoothing (half the margin)
        half_h = fov / 2 - mb / 2
        half_v = np.arctan(np.tan(fov / 2) / aspect) - mb / 2
        pan = np.where(valid, np.clip(pan, bpi - half_h, bpi + half_h), pan)
        tilt = np.where(valid, np.clip(tilt, bti - half_v, bti + half_v), tilt)
        pan = gaussian_filter1d(pan, 0.15 * fps)
    # exact check: every included player (box corners) inside the picture with the
    # margin, in the virtual camera itself (off-center the far boards sit higher than
    # the angles suggest), and the picture inside the fisheye frame. The play sits low
    # in the fisheye picture: a wide view only fits when tilted up a little, so per
    # frame the tilt nearest the wanted one is chosen at which both hold.
    k = 1 + 2 * args.rel_margin
    cand = np.deg2rad(np.arange(-6.0, 40.01, 0.5))
    use_m = any(p_ is not None for p_ in pts_m)
    cap_of = cap_table(frame, aspect, np.deg2rad(max(args.max_fov, args.must_max_fov)
                                                 if use_m else args.max_fov), src)

    def need_at(v, pa, ti):
        v = v @ rotation(pa, ti, frame).T
        v = v[v[:, 2] > 0.1]
        if not len(v):
            return 0.0
        t_ = max(np.abs(v[:, 0] / v[:, 2]).max(), np.abs(v[:, 1] / v[:, 2]).max() * aspect)
        return 2 * np.arctan(t_ * k) + 2 * m

    best = tilt.copy()
    turn = np.zeros(n)   # pan turned towards the picture center (rad, >= 0)
    nofit = np.zeros(n, bool)   # nobody can be shown (e.g. right below the second camera)
    for i in range(n):
        if pts[i] is None:
            continue
        nd = np.array([need_at(pts[i], pan[i], c) for c in cand])
        nd = np.maximum(nd, fov[i])
        cp = cap_of(pan[i], cand)
        ok = nd <= cp
        if ok.any():
            best[i] = cand[ok][np.argmin(np.abs(cand[ok] - tilt[i]))]
            continue
        # near the fisheye edge (e.g. a goal seen from the second camera) no tilt holds
        # everybody at this pan: turn towards the picture center until one does, the
        # play then sits off-center instead of the view shrinking onto the wrong spot
        best[i] = cand[np.argmax(cp - nd)]
        if not args.alt or nd.min() > maxf[i]:   # main camera / play wider than any view: as before
            continue
        for dp in np.deg2rad(np.arange(1.0, 41.0, 1.0)):
            p2 = pan[i] - np.sign(pan[i]) * dp
            nd2 = np.maximum(np.array([need_at(pts[i], p2, c) for c in cand]), fov[i])
            ok2 = nd2 <= cap_of(p2, cand)
            if ok2.any():
                turn[i] = dp
                best[i] = cand[ok2][np.argmin(np.abs(cand[ok2] - tilt[i]))]
                break
        else:
            nofit[i] = True
    have = np.array([p_ is not None for p_ in pts]) & ~nofit
    if nofit.any() and have.any():   # hold the view of the frames around instead
        nf_ = nofit
        tt = np.arange(n)
        for a in (pan, best, fov):
            a[nf_] = np.interp(tt[nf_], tt[~nf_], a[~nf_])
        for i in np.flatnonzero(nf_):
            pts[i] = None
    if args.alt and (turn.any() or nofit.any()):
        pass
    if turn.any():   # held and smoothed like the rest, then applied
        turn = gaussian_filter1d(maximum_filter1d(turn, w), s)
        pan = pan - np.sign(pan) * turn
    tilt = gaussian_filter1d(best, s * 1.5)
    need = np.array([need_at(pts[i], pan[i], tilt[i]) if pts[i] is not None else 0.0
                     for i in range(n)])
    sz = args.smooth_zoom * fps / 2
    # max filter wider than the Gaussian's reach: the smoothed need stays >= the need
    need = gaussian_filter1d(maximum_filter1d(need, w + 2 * int(3 * sz)), sz)
    fov = np.minimum(np.maximum(fov, need), maxf)
    if any(p_ is not None for p_ in pts_m):   # must-see people: wider if needed
        need_m = np.array([need_at(pts_m[i], pan[i], tilt[i]) if pts_m[i] is not None else 0.0
                           for i in range(n)])
        need_m = gaussian_filter1d(maximum_filter1d(need_m, w + 2 * int(3 * sz)), sz)
        fov = np.maximum(fov, np.minimum(need_m, np.deg2rad(args.must_max_fov)))
    # stay inside the fisheye picture: cap the fov (held and smoothed like the rest)
    cap = cap_of(pan, tilt)
    cap = gaussian_filter1d(minimum_filter1d(cap, w), sz)
    fov = np.minimum(fov, cap)
    return pan, tilt, fov



WINDOW = (25.0, 12.0)   # s before / after the clock stop: the editor's preview, the camera path's span
SMOOTH_ACC = 0.01       # weight of the acceleration penalty (higher = smoother, keyframes met less exactly)
SMOOTH_TAU = 1.0        # s: before the first / after the last keyframe the motion fades out like this
ZOOM_UNIT = 40.0        # log(fov) scale: 1 unit = 2.5 % zoom, comparable to 1 degree of pan / tilt


def camera_track(cam, keys, times, stop, size=(1080, 1920)):
    """pan, tilt, fov (radians) at the given game-video times: a smoothing spline through
    the keyframes (penalised acceleration, so a keyframe that would need an impossible
    jerk is met only approximately) with a little velocity damping, so the camera keeps
    moving before the first / after the last keyframe and settles over ~SMOOTH_TAU s.
    Solved on a fixed 50 Hz grid over the goal's window (the editor uses the same)."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu
    keys = sorted(keys, key=lambda k: k["t"])
    if not keys:
        raise SystemExit("no framing keyframes")
    times = np.asarray(times, float)
    cams = np.array([cam.rect_to_cam(k["cx"], k["cy"], k["h"], size) for k in keys])
    tk = np.array([k["t"] for k in keys])
    Y = np.c_[np.degrees(np.unwrap(cams[:, 0])), np.degrees(cams[:, 1]), ZOOM_UNIT * np.log(cams[:, 2])]
    if len(keys) == 1:
        X = np.repeat(Y, len(times), 0)
    else:
        dt = 0.02
        lo = min(stop - WINDOW[0], times.min(), tk.min()) - 0.1
        hi = max(stop + WINDOW[1], times.max(), tk.max()) + 0.1
        n = int(np.ceil((hi - lo) / dt)) + 1
        grid = lo + np.arange(n) * dt
        j = np.clip(((tk - lo) / dt).astype(int), 0, n - 2)
        w = (tk - grid[j]) / dt
        m = np.arange(len(tk))
        S = sp.csr_matrix((np.r_[1 - w, w], (np.r_[m, m], np.r_[j, j + 1])), shape=(len(tk), n))
        D1 = sp.diags([-1.0, 1.0], [0, 1], shape=(n - 1, n)) / dt
        D2 = sp.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n)) / dt ** 2
        A = (S.T @ S + SMOOTH_ACC * dt * (D2.T @ D2)
             + SMOOTH_ACC / SMOOTH_TAU ** 2 * dt * (D1.T @ D1)).tocsc()
        lu = splu(A)
        G = np.column_stack([lu.solve(S.T @ Y[:, c]) for c in range(3)])
        X = np.column_stack([np.interp(times, grid, G[:, c]) for c in range(3)])
    return np.radians(X[:, 0]), np.radians(X[:, 1]), np.exp(X[:, 2] / ZOOM_UNIT)


def push_limits(dframes, args, fps, focus):
    """--push: narrower fov limits towards each goal of the focus (both cameras, as fakepan)"""
    if not (args.push and focus):
        return None
    r_ = np.zeros(len(dframes))
    for fc in focus:
        r_ = np.maximum(r_, focus_ramp(dframes, dict(fc, time=args.push_time), fps))
    lo_f, hi_f = np.deg2rad(args.min_fov), np.deg2rad(args.max_fov)
    return (lo_f + (np.deg2rad(args.push[0]) - lo_f) * r_, hi_f + (np.deg2rad(args.push[1]) - hi_f) * r_)


class Camera:
    """one game's virtual camera: fisheye lens, rink pose, level frame"""

    def __init__(self, game, src, Ku, rink, M, up, src_fps):
        self.game, self.src, self.Ku, self.rink, self.M, self.up = game, src, Ku, rink, M, up
        self.frame = level_frame(up)
        self.src_fps = src_fps

    @classmethod
    def of(cls, game):
        from ..core import ffmpeg
        st = game.settings()
        p = L.get(st["camera"], game.config)
        info = game.probe("original")
        K, D = L.model(p, info["width"], info["height"])
        src = Src(K, D, info["width"], info["height"])
        u = st.get("undistort") or {}
        Ku = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, D, (src.W, src.H), np.eye(3),
                                                                    balance=u.get("balance", 1.0))
        rink = json.loads(game.path("rink_precise").read_text(encoding="utf-8"))
        M, up = camera_pose(rink, Ku)
        return cls(game, src, Ku, rink, M, up, info["fps"])

    def world_rays(self, P):
        return np.c_[P[:, 0], P[:, 1], np.ones(len(P))] @ self.M.T + P[:, 2:3] * self.up[None]

    def path(self, dframes, args, fps, focus=None, ball=None):
        """pan, tilt, fov per frame of dframes (game-video frames)"""
        if focus:
            focus = [dict(fc, rays=self.world_rays) for fc in focus]
        rays = people(self.game, dframes, self.Ku, self.rink["H_px_to_m"], args, fps, focus=focus)
        return path(rays, dframes, self.frame, args, fps, ball, push_limits(dframes, args, fps, focus), self.src)

    def neutral_view(self, args):
        """resting view: the center faceoff mark, neutral_fov wide (narrower or tilted up until it
        stays inside the fisheye picture)"""
        aspect = args.size[0] / args.size[1]
        from ..core.geometry import dims
        mx, my = dims(self.game).mid
        c_ray = self.M @ np.array([mx, my, 1.0])
        pn, tn = (float(a_[0]) for a_ in angles(c_ray[None], self.frame))
        capf = cap_table(self.frame, aspect, np.deg2rad(args.max_fov + 30), self.src)
        fn = np.deg2rad(args.neutral_fov)
        while capf(pn, tn)[0] < fn and tn > np.deg2rad(-5):
            tn -= np.deg2rad(0.5)
        return pn, tn, float(min(fn, capf(pn, tn)[0]))

    def render(self, img, pan, tilt, fov, size):
        W, H = size
        R = rotation(pan, tilt, self.frame)
        f = (W / 2) / np.tan(fov / 2)
        Kv = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
        m1, m2 = cv2.fisheye.initUndistortRectifyMap(self.src.K, self.src.D, R, Kv, (W, H), cv2.CV_32FC1)
        return cv2.remap(img, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


    # ---------------------------------------------------------------- hand-set framing
    def view_size(self):
        i = self.game.probe("video")
        return i["width"], i["height"]

    def px_to_ray(self, u, v):
        """view pixel -> ray in camera coordinates (the view: the straightened game video)"""
        return np.linalg.inv(self.Ku) @ np.array([u, v, 1.0])

    def ray_to_px(self, r):
        q = self.Ku @ np.asarray(r, float)
        return q[:2] / q[2]

    def view_info(self):
        """the view's geometry for the framing editor's page"""
        return {"kind": "rect", "K": self.Ku.tolist(), "D": [0.0] * 4, "frame": [list(map(float, a)) for a in self.frame]}

    def rect_to_cam(self, cx, cy, h, size=(1080, 1920)):
        """rectangle in the view (center, height; normalized) -> pan, tilt, horizontal fov of a
        virtual camera of this size (port of portrait_render.GameCam.rect_to_cam)"""
        vw, vh = self.view_size()
        u, v, hh = cx * vw, cy * vh, h * vh
        c, top, bot = (self.px_to_ray(u, v + d) for d in (0, -hh / 2, hh / 2))
        pa, ti = angles(c[None], self.frame)
        a = np.arccos(np.clip(top @ bot / np.linalg.norm(top) / np.linalg.norm(bot), -1, 1))
        hfov = 2 * np.arctan(np.tan(a / 2) * size[0] / size[1])
        return float(pa[0]), float(ti[0]), float(hfov)

    def cam_to_rect(self, pan, tilt, hfov, size=(1080, 1920)):
        """the reverse: virtual camera -> rectangle in the view (port of GameCam.cam_to_rect)"""
        vw, vh = self.view_size()
        R = rotation(pan, tilt, self.frame)
        tv = np.tan(hfov / 2) * size[1] / size[0]
        c, top, bot = (self.ray_to_px(R[2] + s * tv * R[1]) for s in (0, -1, 1))
        return float(c[0] / vw), float(c[1] / vh), float(np.hypot(*(bot - top)) / vh)

    def keyframe_path(self, keys, times, stop, size=(1080, 1920)):
        """pan, tilt, fov at game-video times (s) through the framing keyframes, kept inside the
        fisheye picture"""
        pan, tilt, fov = camera_track(self, keys, times, stop, size)
        cap = cap_table(self.frame, size[0] / size[1], np.deg2rad(120), self.src)
        return pan, tilt, np.minimum(fov, np.array([cap(p, t)[0] for p, t in zip(pan, tilt)]))


# ---------------------------------------------------------------------------- second camera
ALT_PARAMS = dict(min_fov=65.0, max_fov=110.0, max_pan=70.0, rel_margin=0.18, smooth=0.35, alt=True)


class AltCamera(Camera):
    """the second camera in one recording piece: its own fisheye lens and pose (R, t: rink meters
    -> camera); people come from the players file (its picture has no boxes)"""

    def __init__(self, game, src, R, t, src_fps):
        M, up = np.c_[R[:, 0], R[:, 1], t], R @ np.array([0.0, 0.0, 1.0])
        super().__init__(game, src, None, {"H_px_to_m": None}, M, up, src_fps)
        self.R, self.t = R, t

    def path(self, dframes, args, fps, focus=None, ball=None):
        if focus:
            focus = [dict(fc, rays=self.world_rays) for fc in focus]
        rays = people(self.game, dframes, None, None, args, fps, alt=(self.R, self.t), focus=focus)
        return path(rays, dframes, self.frame, args, fps, ball, push_limits(dframes, args, fps, focus), self.src)

    # the framing editor's view of this camera: its own (fisheye) video
    def view_size(self):
        return self.src.W, self.src.H

    def px_to_ray(self, u, v):
        p = cv2.fisheye.undistortPoints(np.array([[[u, v]]], float), self.src.K, self.src.D).ravel()
        return np.array([p[0], p[1], 1.0])

    def ray_to_px(self, r):
        o, _ = cv2.fisheye.projectPoints(np.asarray(r, float).reshape(1, 1, 3), np.zeros(3), np.zeros(3),
                                         self.src.K, self.src.D)
        return o.ravel()

    def view_info(self):
        return {"kind": "fish", "K": self.src.K.tolist(), "D": [float(x) for x in np.ravel(self.src.D)],
                "frame": [list(map(float, a)) for a in self.frame]}


class AltRig:
    """second camera of a game: alt_sync (time mapping per piece: game-video s = alt s * scale +
    offset_scaled) and alt_pose (lens f / k / size, rvec / tvec per piece), from the October
    workflow (alt_<g>.json, altcam_<g>.json)"""

    def __init__(self, game):
        from ..core import ffmpeg
        self.game = game
        self.sync = json.loads(game.path("alt_sync").read_text(encoding="utf-8"))
        cam = json.loads(game.path("alt_pose").read_text(encoding="utf-8"))
        W, H = cam["size"]
        from ..video.altcam import K_of
        K = K_of(cam)
        self.src = Src(K, np.array(cam["k"], float), W, H)
        self.fps = game.probe("alt_video")["fps"]
        self.cams = []
        for pc in cam["pieces"]:
            R = cv2.Rodrigues(np.array(pc["rvec"], float))[0]
            self.cams.append(AltCamera(game, self.src, R, np.array(pc["tvec"], float), self.fps))
        self.grade = None
        g = ((game.settings().get("alt") or {}).get("grade"))
        if g:
            self.grade = [float(v) for v in g]

    def piece(self, t_game):
        """(piece index, second-camera seconds) for a game-video second, or (None, None)"""
        for i, pc in enumerate(self.sync["pieces"]):
            ta = (t_game - pc["offset_scaled"]) / pc["scale"]
            if pc["alt_start"] <= ta < pc["alt_end"]:
                return i, ta
        return None, None

    def cover(self):
        """game-video seconds each piece covers"""
        return [(pc["alt_start"] * pc["scale"] + pc["offset_scaled"],
                 pc["alt_end"] * pc["scale"] + pc["offset_scaled"]) for pc in self.sync["pieces"]]

    def cut(self, a, b, dfps):
        """a stretch cut to the piece covering most of it (None: not recorded)"""
        lo, hi = max(self.cover(), key=lambda c: min(b, c[1]) - max(a, c[0]))
        a2, b2 = max(a, np.ceil(lo * dfps) / dfps + 0.1), min(b, np.floor(hi * dfps) / dfps - 0.1)
        return (round(a2 * dfps) / dfps, round(b2 * dfps) / dfps) if b2 > a2 else None

    def cam_at(self, t_game):
        i, _ = self.piece(t_game)
        return self.cams[i if i is not None else 0]

    def graded(self, view):
        """color correction: black point, gamma, saturation (old fakepan --grade)"""
        if not self.grade:
            return view
        blk, gam, sat = self.grade
        x_ = np.arange(256) / 255.0
        lut = (np.clip((x_ - blk) / (0.98 - blk), 0, 1) ** gam * 255).astype(np.uint8)
        view = cv2.LUT(view, lut)
        if sat != 1:
            hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
            hsv[..., 1] = cv2.convertScaleAbs(hsv[..., 1], alpha=sat)
            view = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        return view
