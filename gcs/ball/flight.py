"""Ball height from the shape of its path (port of ball_flight.py, same algorithm and defaults).

A flying ball follows a parabola under gravity (with quadratic air drag), a rolling ball stays
on the floor. With the camera known (lens + rink calibration) a few frames of a flight fix its
3D path. Each run of detected frames is split greedily into roll / flight segments; breaks are
classified (bounce, deflection, landing, contact) and checked for physical possibility; flights
the path missed are searched from the ends of rolling balls.

Output ball/flight.csv: the path columns + z, x_m / y_m (floor point under the ball), sx / sy
(its shadow in pixels), seg, kind (roll / flight / none), speed (m/s); ball/flight_events.csv.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from ..clock.model import GameClock
from .geom import Geom, nearest, players_by_frame

G = 9.81
R_BALL = 0.036


@dataclass
class Params:
    rms: float = 3.0           # px: RMS a segment may have
    max_px: float = 8.0        # px: largest single error
    min_n: int = 5             # frames in the smallest segment
    min_flight: int = 6        # frames in the smallest flight
    min_height: float = 0.25   # m: a flight must rise this high
    min_move_px: float = 35    # px: a flight must visibly move in the image
    drag: float = 0.06         # quadratic air drag k per meter (0 = parabola)
    search: bool = True        # search for flights the path missed
    fps: float = None

def project(P, X):
    q = np.c_[X, np.ones(len(X))] @ P.T
    return q[:, :2] / q[:, 2:]


def floor_point(P, px, z):
    """the point at height z whose image is px (per row)"""
    out = np.zeros((len(px), 3))
    for i, ((u, v), h) in enumerate(zip(px, z)):
        # u = P[0] . X / P[2] . X with X = (x, y, h, 1): two linear equations in x, y
        A = np.array([P[0, :2] - u * P[2, :2], P[1, :2] - v * P[2, :2]])
        b = -np.array([P[0, 2] * h + P[0, 3] - u * (P[2, 2] * h + P[2, 3]),
                       P[1, 2] * h + P[1, 3] - v * (P[2, 2] * h + P[2, 3])])
        out[i, :2] = np.linalg.solve(A, b)
        out[i, 2] = h
    return out


def fit_roll(P, t, px, max_dec=2.0):
    """on the floor (ball center at R_BALL), on a straight line, slowing down: s(t) = v0 t -
    dec t^2 / 2 along a direction, 0 <= dec <= max_dec m/s^2, never turning back (a ball that
    seems to go away from the camera and come back is in the air)"""
    fp = floor_point(P, px, np.full(len(px), R_BALL))[:, :2]
    c = fp.mean(0)
    u = np.linalg.svd(fp - c)[2][0]
    if np.dot(fp[-1] - fp[0], u) < 0:
        u = -u
    s = (fp - c) @ u
    A = np.c_[np.ones_like(t), t, -0.5 * t ** 2]
    k, *_ = np.linalg.lstsq(A, s, rcond=None)
    if not 0 <= k[2] <= max_dec:
        k2 = np.clip(k[2], 0, max_dec)
        k[:2], *_ = np.linalg.lstsq(A[:, :2], s + 0.5 * k2 * t ** 2, rcond=None)
        k[2] = k2
    v0, dec = max(k[1], 0.0), k[2]
    tt = np.minimum(t, v0 / dec) if dec > 0 else t          # stops, does not come back
    sf = k[0] + v0 * tt - 0.5 * dec * tt ** 2
    X = np.c_[c + np.outer(sf, u), np.full(len(t), R_BALL)]
    err = np.hypot(*(project(P, X) - px).T)
    return X, err, k


K_DRAG = 0.06    # quadratic air drag per meter (Params.drag sets it); 0 = a plain parabola


def fpos_vac(S, V, t0, t, g=None):
    """flight without air drag: a parabola"""
    g = G if g is None else g
    tt = np.asarray(t, float) - t0
    return np.c_[S[0] + V[0] * tt, S[1] + V[1] * tt, S[2] + V[2] * tt - 0.5 * g * tt ** 2]


def fpos(S, V, t0, t, k=None, dt=0.01, g=None):
    """flight positions at times t (>= t0; earlier times give the start): start S at t0,
    velocity V, gravity and quadratic air drag a = -g z - k |v| v (a 23 g floorball with holes
    slows down hard: a shot loses about a third of its speed in half a second), integrated
    with the midpoint rule in steps of dt"""
    k = K_DRAG if k is None else k
    if k <= 0:
        return fpos_vac(S, V, t0, t, g)
    tt = np.maximum(np.asarray(t, float) - t0, 0.0)
    order = np.argsort(tt)
    out = np.empty((len(tt), 3))
    x = np.array(S, float)
    v = np.array(V, float)
    g = np.array([0.0, 0.0, -(G if g is None else g)])
    cur = 0.0
    for i in order:
        T = tt[i]
        while cur < T - 1e-12:
            h = min(dt, T - cur)
            a1 = g - k * np.sqrt(v @ v) * v
            vm = v + 0.5 * h * a1
            a2 = g - k * np.sqrt(vm @ vm) * vm
            x = x + h * vm
            v = v + h * a2
            cur += h
        out[i] = x
    return out


def fvel(S, V, t0, t, h=0.005):
    """velocity of the flight at time t (numerically)"""
    a, b = fpos(S, V, t0, [t - h, t])
    return (b - a) / h if t - h >= t0 else (fpos(S, V, t0, [t + h])[0] - fpos(S, V, t0, [t])[0]) / h


LO_S, HI_S = np.array([-8, -8, 0.0]), np.array([48, 40, 6.0])
LO_V, HI_V = np.array([-40, -40, -25.0]), np.array([40, 40, 25.0])


def v_guess(P, S, t0, t, px):
    a = floor_point(P, px[[-1]], np.array([0.5]))[0]
    T = max(t[-1] - t0, 1e-3)
    return np.clip(np.r_[(a[:2] - S[:2]) / T, (0.5 - S[2]) / T + 0.5 * G * T], LO_V + 1e-6, HI_V - 1e-6)


def reach_res(S, t0, reach, vmax=40.0):
    """penalty: the start S at t0 must be reachable from reach = (E, tE) at <= vmax (+ 0.5 m)"""
    if reach is None:
        return []
    E, tE = reach
    over = np.linalg.norm(np.asarray(S) - E) - (vmax * max(t0 - tE, 0.0) + 0.5)
    return [max(over, 0.0) / 0.05]


def fit_flight(P, t, px, guess=None, anchor=None, end=None, reach=None, spin=False):
    """3D parabola through the pixels px at times t. anchor = (S, t0): the start is known (a
    launch from the floor, a bounce, a deflection point): only the velocity is fitted. end =
    (E, tE): the flight must reach E at tE (a landing). Without an anchor a weak prior keeps
    the start near the floor (1 px per 0.25 m). Returns positions, pixel errors, (S, V, t0)."""
    if isinstance(anchor, dict) and "point" in anchor:
        # a known launch point, the launch time somewhere in [lo, hi] (frames without a detection)
        S = np.asarray(anchor["point"], float)

        def unpack(v):
            return S, v[:3], v[3]
        tc0 = 0.5 * (anchor["lo"] + anchor["hi"])
        x0 = np.r_[guess[1] if guess is not None else v_guess(P, S, tc0, t, px), tc0]
        lo, hi = np.r_[LO_V, anchor["lo"]], np.r_[HI_V, anchor["hi"] + 1e-6]
    elif isinstance(anchor, dict):
        # the start slides along an earlier flight: contact at tc in [lo, hi] (between frames)
        pS, pV, pt0 = anchor["path"]

        def unpack(v):
            return fpos(pS, pV, pt0, [v[3]])[0], v[:3], v[3]
        tc0 = 0.5 * (anchor["lo"] + anchor["hi"])
        S0 = fpos(pS, pV, pt0, [tc0])[0]
        x0 = np.r_[guess[1] if guess is not None else v_guess(P, S0, tc0, t, px), tc0]
        lo, hi = np.r_[LO_V, anchor["lo"]], np.r_[HI_V, anchor["hi"]]
    elif anchor is not None:
        S, t0 = np.asarray(anchor[0], float), anchor[1]

        def unpack(v):
            return S, v, t0
        x0 = guess[1] if guess is not None else v_guess(P, S, t0, t, px)
        lo, hi = LO_V, HI_V
    else:
        t0 = t[0]

        def unpack(v):
            return v[:3], v[3:6], t0
        if guess is not None:
            x0 = np.r_[guess[0], guess[1]]
        else:
            a = floor_point(P, px[[0]], np.array([0.5]))[0]
            x0 = np.r_[a, v_guess(P, a, t0, t, px)]
        lo, hi = np.r_[LO_S, LO_V], np.r_[HI_S, HI_V]
    if spin:       # effective vertical acceleration (Magnus), prior around g
        x0, lo, hi = np.r_[x0, G], np.r_[lo, 8.0], np.r_[hi, 16.0]

    def gof(v):
        return v[-1] if spin else None

    def res(v):
        S_, V_, t0_ = unpack(v)
        r = [(project(P, fpos(S_, V_, t0_, t, g=gof(v))) - px).ravel()]
        if anchor is None:
            r.append([(S_[2] - R_BALL) / 0.25])
        if end is not None:
            r.append((fpos(S_, V_, t0_, [end[1]], g=gof(v))[0] - end[0]) / 0.03)
        r.append(reach_res(S_, t0_, reach))
        # calmer explanation: very fast solutions (along the line of sight) cost a little
        r.append([max(0.0, float(np.linalg.norm(V_)) - 15.0) / 10.0])
        if spin:
            r.append([(v[-1] - G) / 1.5])
        return np.concatenate([np.atleast_1d(np.asarray(x, float)) for x in r if len(np.atleast_1d(x))])
    x0 = np.clip(x0, lo + 1e-6, hi - 1e-6)
    sol = least_squares(res, x0, bounds=(lo, hi))
    S_, V_, t0_ = unpack(sol.x)
    X = fpos(S_, V_, t0_, t, g=gof(sol.x))
    err = np.hypot(*(project(P, X) - px).T)
    return X, err, (np.array(S_, float), np.array(V_, float), t0_)


def joint_ff(P, tA, pxA, tB, pxB, anchorA, guessA, guessB, bounce, spin=(8.0, 16.0), spin_sd=1.5,
             reachA=None):
    """two flights meeting at a contact time tc between the frames around the break (tB[0] =
    tA[-1]; at 25 fps the contact is mostly between two frames): A as before (anchored or
    free), B starts where A is at tc. bounce: that point is on the floor (heavy residual), and
    both flights may have an effective vertical acceleration within `spin` (topspin / backspin
    of a light ball with holes: Magnus force), with a prior around g: the floor contact fixes
    the depth, so this does not make the fit ambiguous. Frames up to tc belong to A, later
    ones to B."""
    tt = np.r_[tA, tB[1:]]
    pp = np.r_[pxA, pxB[1:]]
    free_a = anchorA is None
    t0A = tA[0] if free_a else anchorA[1]
    tc_lo = tA[-2] if len(tA) > 1 else tA[-1]
    tc_hi = tB[1] if len(tB) > 1 else tB[0]
    ng = 1 if bounce else 0

    def unpack(v):
        if free_a:
            SA, VA, VB, tc = v[:3], v[3:6], v[6:9], v[9]
        else:
            SA, VA, VB, tc = np.asarray(anchorA[0], float), v[:3], v[3:6], v[6]
        g = v[-1] if bounce else G
        Eb = fpos(SA, VA, t0A, [tc], g=g)[0]
        return SA, VA, Eb, VB, tc, g

    def positions(v, times):
        SA, VA, Eb, VB, tc, g = unpack(v)
        return np.where((times <= tc)[:, None], fpos(SA, VA, t0A, times, g=g), fpos(Eb, VB, tc, times, g=g))

    def res(v):
        SA, VA, Eb, VB, tc, g = unpack(v)
        r = [(project(P, positions(v, tt)) - pp).ravel()]
        if free_a:
            r.append([(SA[2] - R_BALL) / 0.25])
            r.append(reach_res(SA, t0A, reachA))
        if bounce:
            r.append([(Eb[2] - R_BALL) / 0.01, (g - G) / spin_sd])
        return np.concatenate([np.atleast_1d(np.asarray(x, float)) for x in r if len(np.atleast_1d(x))])
    tc0 = tB[0]
    if free_a:
        x0 = np.r_[guessA[0], guessA[1], guessB[1], tc0]
        lo, hi = np.r_[LO_S, LO_V, LO_V, tc_lo], np.r_[HI_S, HI_V, HI_V, tc_hi]
    else:
        x0 = np.r_[guessA[1], guessB[1], tc0]
        lo, hi = np.r_[LO_V, LO_V, tc_lo], np.r_[HI_V, HI_V, tc_hi]
    if bounce:
        x0, lo, hi = np.r_[x0, G], np.r_[lo, spin[0]], np.r_[hi, spin[1]]
    sol = least_squares(res, np.clip(x0, lo + 1e-9, hi - 1e-9), bounds=(lo, hi))
    SA, VA, Eb, VB, tc, g = unpack(sol.x)
    XA, XB = positions(sol.x, tA), positions(sol.x, tB)
    eA = np.hypot(*(project(P, XA) - pxA).T)
    eB = np.hypot(*(project(P, XB) - pxB).T)
    rms = np.sqrt(np.mean(np.r_[eA, eB[1:]] ** 2))
    return rms, (XA, eA, (SA, VA, t0A)), (XB, eB, (Eb, VB, tc)), g


def fit_drag_one(P, t, px, prm):
    """one flight with its own drag k (start, velocity, k free): for estimating k"""
    S0, V0, t0 = prm

    def res(v):
        return (project(P, fpos(v[:3], v[3:6], t[0], t, k=v[6])) - px).ravel()
    x0 = np.r_[fpos(S0, V0, t0, [t[0]])[0], fvel(S0, V0, t0, t[0] + 0.01), 0.05]
    lo, hi = np.r_[LO_S, LO_V, 0.0], np.r_[HI_S, HI_V, 0.5]
    s = least_squares(res, np.clip(x0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi))
    e = np.hypot(*s.fun.reshape(-1, 2).T)
    return s.x[6], np.sqrt(np.mean(e ** 2)), np.linalg.norm(s.x[3:6])


RINK = [40.0, 20.0]      # (L, W) of the game being fitted (set by run)


def ok(err, X, rms, max_px, flight=False, vmax=40.0, zmax=6.0, fps=25, t=None):
    if not (np.sqrt(np.mean(err ** 2)) <= rms and err.max() <= max_px):
        return False
    if flight:
        # physically plausible: above the floor, not higher than zmax, not faster than vmax
        # (per second between the detections: frames may be missing), over the rink (+- 6 m)
        dt = np.diff(t) if t is not None and len(t) == len(X) else np.full(len(X) - 1, 1 / fps)
        v = (np.linalg.norm(np.diff(X, axis=0), axis=1) / np.maximum(dt, 1e-3)).max() if len(X) > 1 else 0
        return (X[:, 2].min() >= -0.05 and X[:, 2].max() <= zmax and v <= vmax
                and X[:, 0].min() >= -6 and X[:, 0].max() <= 46 and X[:, 1].min() >= -6 and X[:, 1].max() <= 23)
    # rolling stays inside the boards
    return X[:, 0].min() >= -0.5 and X[:, 0].max() <= RINK[0] + 0.5 and X[:, 1].min() >= -0.5 \
        and X[:, 1].max() <= RINK[1] + 0.5


def segment_run(P, t, px, a):
    """greedy split of one run (t in s, px pixels) into segments [i0, i1, kind, X, params,
    anchored]. A flight right after another segment starts at that segment's last position (a
    launch from the floor after rolling; a deflection / bounce after a flight, refined in
    classify_breaks: there the contact may also fall after the shared frame, so the start one
    frame later on the old flight's path is tried too): only its velocity is fitted."""
    n = len(t)
    segs = []
    i = 0
    while i < n - 1:
        best = None
        prev = segs[-1] if segs and segs[-1][1] - 1 == i else None
        # the previous segment ended a moment ago (frames without a detection in between)
        near = segs[-1] if prev is None and segs and t[i] - t[segs[-1][1] - 1] <= 0.3 else None
        # rolling: grow while it fits
        j = min(i + a.min_n, n)
        if j - i >= 3:
            while j <= n:
                X, err, k = fit_roll(P, t[i:j], px[i:j])
                if not ok(err, X, a.rms, a.max_px):
                    break
                best = (j, "roll", X, np.sqrt(np.mean(err ** 2)), None, i, False, None)
                j += 1
        # flight starts to try: (first index, anchor)
        starts = []
        if prev is not None:
            starts = [(i, (prev[3][-1], t[i]))]
            if prev[2] == "flight" and i + 1 < n:
                starts.append((i + 1, {"path": prev[4], "lo": t[i], "hi": t[i + 1]}))
        elif near is not None and near[2] == "roll":
            # across a gap after rolling: launched from where the ball rolled, some time in the gap
            # (after a flight, extrapolating a short piece over the gap went wrong: the free start
            # below, reachable from the last position, is used instead)
            starts = [(i, {"point": near[3][-1], "lo": t[near[1] - 1], "hi": t[i]})]
        # a free start (weak floor prior) only if no continuous one works; shortly after a
        # known position it must be reachable from there (<= 40 m/s), and may carry spin
        starts.append((i, None))
        reach = None
        if near is not None:
            reach = (near[3][-1], t[near[1] - 1])
        elif prev is not None:
            reach = (prev[3][-1], t[i])
        anchored_flight = False
        for s0, anchor in starts:
            if anchor is None and anchored_flight:
                continue
            j = min(s0 + a.min_flight, n)
            guess = None
            if j - s0 < a.min_flight:
                continue
            while j <= n:
                if anchor is None and reach is not None:
                    X, err, prm = fit_flight(P, t[s0:j], px[s0:j], None if guess is None else guess[:2] + (guess[2],),
                                             None, reach=reach, spin=True)
                else:
                    X, err, prm = fit_flight(P, t[s0:j], px[s0:j], guess, anchor)
                if not ok(err, X, a.rms, a.max_px, flight=True, fps=a.fps, t=t[s0:j]):
                    break
                guess = prm
                rms = np.sqrt(np.mean(err ** 2))
                # a flight wins if it reaches further, or as far with a clearly better fit
                moved = np.ptp(px[s0:j], axis=0).max() >= a.min_move_px
                if moved and X[:, 2].max() >= a.min_height and (
                        best is None or j > best[0] or (j == best[0] and best[1] == "roll" and rms < 0.7 * best[3])):
                    best = (j, "flight", X, rms, prm, s0, anchor is not None, reach if anchor is None else None)
                    anchored_flight |= anchor is not None
                j += 1
        if best is None:
            i += 1
            continue
        j, kind, X, _, prm, s0, anchored, reach_used = best
        segs.append([s0, j, kind, X, prm, anchored, reach_used])
        i = j - 1 if j - s0 > 2 else j      # the break point starts the next segment
    return segs


def classify_breaks(P, t, px, segs, frames, players, a):
    """continuity at the breaks of one run (segments share their break point):
       flight -> flight: bounce (the break on the floor, then rising again, about the same
           direction, not faster) or deflection (block, stick, board: any height, any new
           direction); both fitted jointly, bounce only if it fits about as well (a player
           within 1.5 m of the break: it must fit at least as well)
       flight -> roll: landing (the flight refitted to end where the rolling starts)
       roll -> flight / roll -> roll: contact on the floor (pass, shot, stick)
    Returns the event kind per break (index k = break before segment k)."""
    kinds = ["start"]
    for k in range(1, len(segs)):
        A, B = segs[k - 1], segs[k]
        if B[0] - (A[1] - 1) > 1:          # sharing the break point or right next to each other
            kinds.append("contact")
            continue
        if A[2] == "flight" and B[2] == "flight":
            iA, iB = slice(A[0], A[1]), slice(A[1] - 1, B[1])
            anchorA = (A[4][0], A[4][2]) if A[5] else None
            fits = {}
            for bounce in (False, True):
                fits[bounce] = joint_ff(P, t[iA], px[iA], t[iB], px[iB], anchorA, A[4], B[4], bounce,
                                        reachA=A[6] if anchorA is None else None)
            rd, (XA_d, eA_d, pA_d), (XB_d, eB_d, pB_d), _ = fits[False]
            rb, (XA_b, eA_b, pA_b), (XB_b, eB_b, pB_b), g_b = fits[True]
            vin = fvel(pA_b[0], pA_b[1], pA_b[2], pB_b[2])
            vout = pB_b[1]
            ang = np.degrees(np.arccos(np.clip(np.dot(vin[:2], vout[:2]) /
                                               max(1e-6, np.linalg.norm(vin[:2]) * np.linalg.norm(vout[:2])), -1, 1)))
            sane = vin[2] < 0 and vout[2] > 0 and ang < 35 and np.linalg.norm(vout) <= 1.1 * np.linalg.norm(vin)
            Eb = pB_d[0]          # where the deflection fit puts the break
            _, dist, _, _ = nearest(players, int(frames[B[0]]), Eb[0], Eb[1])
            factor = 1.0 if dist <= 1.5 else 1.15
            good_b = sane and ok(eA_b, XA_b, a.rms, a.max_px, True, fps=a.fps, t=t[iA]) and \
                ok(eB_b, XB_b, a.rms, a.max_px, True, fps=a.fps, t=t[iB]) and rb <= factor * rd + 0.2
            good_d = ok(eA_d, XA_d, a.rms, a.max_px, True, fps=a.fps, t=t[iA]) and \
                ok(eB_d, XB_d, a.rms, a.max_px, True, fps=a.fps, t=t[iB])
            sh = 1 if B[0] == A[1] else 0      # B's arrays start one frame early
            XB_b, XB_d = XB_b[sh:], XB_d[sh:]
            if good_b:
                A[3], A[4], B[3], B[4] = XA_b, pA_b, XB_b, pB_b
                B[5] = True
                kinds.append("bounce")
            elif good_d:
                A[3], A[4], B[3], B[4] = XA_d, pA_d, XB_d, pB_d
                B[5] = True
                kinds.append("deflection")
            else:
                kinds.append("contact")
        elif A[2] == "flight" and B[2] == "roll":
            iA = slice(A[0], A[1])
            anchorA = (A[4][0], A[4][2]) if A[5] else None
            X, err, prm = fit_flight(P, t[iA], px[iA], A[4], anchorA, end=(B[3][0], t[B[0]]))
            if ok(err, X, a.rms, a.max_px, True, fps=a.fps, t=t[iA]):
                A[3], A[4] = X, prm
                kinds.append("landing")
            else:
                kinds.append("contact")
        else:
            kinds.append("contact")
    return kinds


def check_breaks(P, t, px, segs, kinds, frames, players, a, tol=0.5, turn_deg=30.0):
    """physical possibility of every break between two segments of a run:
      (a) continuity: where one ends and the next begins (shared frame: the same point; next
          frame: reachable at <= 40 m/s) the 3D positions must agree within tol m
      (b) a change of direction (> turn_deg, or speed x2 / x0.5) needs a cause at the break:
          the floor (<= 0.3 m), a player within reach (<= 1.5 m on the floor, <= 2.2 m high)
          or the boards (within 1 m, <= 1.2 m high)
    At an impossible break the culprit is the flight next to it with less support (its other
    break checked and possible) or, on a tie, the more energetic one (faster / higher: the calmer
    explanation stays; "the shorter one" dropped the right piece at DRY 26088): refitted
    between its neighbors (start where the one before ends, end where the one after begins,
    when those are rolling); if that fails too, the calmer explanation: rolling if it fits,
    else no height ("none"). Repeated until every break is possible.
    Returns the number of flights refitted / dropped."""

    def vel(X, tt, end):
        if len(X) < 2:
            return np.zeros(3)
        return (X[-1] - X[-2]) / max(tt[-1] - tt[-2], 1e-3) if end else (X[1] - X[0]) / max(tt[1] - tt[0], 1e-3)

    def bad(k):
        A, B = segs[k - 1], segs[k]
        if B[0] - (A[1] - 1) > 1 or "none" in (A[2], B[2]):
            return False                        # not adjacent, or one side has no height
        tA, tB = t[A[0]:A[1]], t[B[0]:B[1]]
        EA, SB = A[3][-1], B[3][0]
        dt = tB[0] - tA[-1]
        if np.linalg.norm(EA - SB) > tol + 40.0 * max(dt, 0.0):
            return True
        vA, vB = vel(A[3], tA, True), vel(B[3], tB, False)
        nA, nB = np.linalg.norm(vA), np.linalg.norm(vB)
        if nA < 1.0 or nB < 1.0:
            return False                        # (nearly) still: any direction is fine
        ang = np.degrees(np.arccos(np.clip(vA @ vB / (nA * nB), -1, 1)))
        if ang <= turn_deg and 0.5 <= nB / nA <= 2.0:
            return False
        z = 0.5 * (EA[2] + SB[2])
        if z <= 0.3:
            return False
        x, y = 0.5 * (EA[0] + SB[0]), 0.5 * (EA[1] + SB[1])
        _, dist, _, _ = nearest(players, int(frames[B[0]]), x, y)
        if dist <= 1.5 and z <= 2.2:
            return False
        if (x <= 1 or x >= 39 or y <= 1 or y >= 19) and z <= 1.2:
            return False
        return True

    def neighbours(k):
        prev_ = segs[k - 1] if k > 0 and segs[k - 1][1] - 1 >= segs[k][0] - 1 else None
        next_ = segs[k + 1] if k + 1 < len(segs) and segs[k + 1][0] <= segs[k][1] else None
        return prev_, next_

    def broken(k):
        return (k > 0 and bad(k)) or (k + 1 < len(segs) and bad(k + 1))

    def support(j, k):
        # the flight's other break (not k): a checked, possible break supports it
        other = j if j == k - 1 else k + 1      # the break before segment i has index i
        if not 0 < other < len(segs):
            return 0
        A_, B_ = segs[other - 1], segs[other]
        if B_[0] - (A_[1] - 1) > 1 or "none" in (A_[2], B_[2]):
            return 0
        return 0 if bad(other) else 1

    def energy(j):
        X = segs[j][3]
        tt = t[segs[j][0]:segs[j][1]]
        v = (np.linalg.norm(np.diff(X, axis=0), axis=1) / np.maximum(np.diff(tt), 1e-3)).max() if len(X) > 1 else 0
        return 0.5 * v ** 2 + G * np.nanmax(X[:, 2])

    n_fix = n_drop = 0
    for _ in range(len(segs) + 1):
        # the culprit at an impossible break: of the flights next to it, the shorter one
        culprit = None
        for k in range(1, len(segs)):
            if not bad(k):
                continue
            cands = [j for j in (k - 1, k) if segs[j][2] == "flight"]
            if cands:
                culprit = min(cands, key=lambda j: (support(j, k), -energy(j)))
                break
        if culprit is None:
            break
        k = culprit
        S = segs[k]
        i0, i1 = S[0], S[1]
        tt, pp = t[i0:i1], px[i0:i1]
        prev_, next_ = neighbours(k)
        anchor = (prev_[3][-1], t[prev_[1] - 1]) if prev_ is not None and prev_[2] == "roll" else None
        end = (next_[3][0], t[next_[0]]) if next_ is not None and next_[2] == "roll" else None
        if anchor is not None or end is not None:
            old = (S[3], S[4])
            X, err, prm = fit_flight(P, tt, pp, None, anchor, end=end)
            if ok(err, X, a.rms, a.max_px, True, fps=a.fps, t=tt) and X[:, 2].max() >= a.min_height:
                S[3], S[4] = X, prm
                if not broken(k):
                    n_fix += 1
                    continue
                S[3], S[4] = old
        Xr, er, _ = fit_roll(P, tt, pp)
        if ok(er, Xr, a.rms, a.max_px):
            S[2], S[3] = "roll", Xr
        else:
            S[2] = "none"
        for j in (k, k + 1):
            if j < len(kinds) and kinds[j] in ("bounce", "deflection", "landing"):
                kinds[j] = "contact"
        n_drop += 1
    # line of sight: a flight whose detections, read as rolling, move slowly while the flight
    # needs far more speed (towards / away from the camera, rising along the ray), and that no
    # bounce / landing / deflection supports, is the less calm explanation -> rolling or none
    for k, S in enumerate(segs):
        if S[2] != "flight":
            continue
        tt, pp = t[S[0]:S[1]], px[S[0]:S[1]]
        fp = floor_point(P, pp, np.full(len(pp), R_BALL))
        dt = np.maximum(np.diff(tt), 1e-3)
        v_floor = np.median(np.linalg.norm(np.diff(fp, axis=0), axis=1) / dt) if len(tt) > 1 else 0
        v_fit = np.median(np.linalg.norm(np.diff(S[3], axis=0), axis=1) / dt) if len(tt) > 1 else 0
        supported = any(kinds[j] in ("bounce", "landing", "deflection")
                        for j in (k, k + 1) if j < len(kinds))
        if v_floor <= 8.0 and v_fit > 2.0 * max(v_floor, 0.5) and not supported:
            Xr, er, _ = fit_roll(P, tt, pp)
            S[2], S[3] = ("roll", Xr) if ok(er, Xr, a.rms, a.max_px) else ("none", S[3])
            n_drop += 1
    return n_fix, n_drop


def flight_search(P, path, peaks, anchors, a, window_s=1.5, offsets=(0, 3, 6), tol=4.0, min_in=5,
                  first=12):
    """flights the path missed: from a known launch point on the floor (anchor: frame, 3D
    point; the end of a rolling / still ball, when the path has no ball right after it) look
    through the detector peaks of the next window_s (top 3 per frame, score >= 0.25) for a
    parabola starting there (launch 0-6 frames after the anchor; a ball lying still: up to
    40 frames, it may be hit a while after it was last seen): two peaks (the first within
    `first` frames of the launch) fix the velocity, the hypothesis with most frames having a
    peak within tol px wins (>= min_in, rising >= min_height, physically plausible, agreeing
    with the path's own detections). Returns (frames, X, pixels, n_inliers, launch frame)."""
    found = []
    det = path[path.src == "det"].set_index("frame")
    pk = peaks[(peaks.score >= 0.25) & (peaks["rank"] < 3)]
    PF, PX = pk.frame.to_numpy(), pk[["x", "y"]].to_numpy(float)
    W = int(window_s * a.fps)
    for fa, Xa, v_end in anchors:
        if len(det.index[(det.index > fa) & (det.index <= fa + 3)]):
            continue          # the path has the ball right after: nothing missed
        # a ball lying still (free hit) may be hit a while after it was last seen
        offs = tuple(range(0, 41, 3)) if v_end < 0.5 else offsets
        lo, hi = np.searchsorted(PF, [fa + 1, fa + max(offs) + W + 1])
        F, X2 = PF[lo:hi], PX[lo:hi]
        if len(np.unique(F)) < min_in:
            continue
        T = F / a.fps
        best = None
        for off in offs:
            t0 = (fa + off) / a.fps
            ok_ = (F > fa + off) & (F <= fa + off + W)
            idx = np.flatnonzero(ok_)
            if len(np.unique(F[idx])) < min_in:
                continue
            tt = T - t0
            # per peak: two rows of the linear system in V and the right-hand side
            rows, rhs = [], []
            for k in range(len(F)):
                c = Xa + np.array([0, 0, -0.5 * G * tt[k] ** 2])
                rr, bb = [], []
                for row, w in ((P[0], X2[k, 0]), (P[1], X2[k, 1])):
                    r3 = row[:3] - w * P[2, :3]
                    rr.append(r3 * tt[k])
                    bb.append(-(r3 @ c) - (row[3] - w * P[2, 3]))
                rows.append(rr)
                rhs.append(bb)
            rows, rhs = np.array(rows), np.array(rhs)
            for i1 in idx[F[idx] <= fa + off + first]:
                i2s = idx[(F[idx] - F[i1] >= 2) & (F[idx] - F[i1] <= 15)]
                for i2 in i2s:
                    A_ = np.r_[rows[i1], rows[i2]]
                    b_ = np.r_[rhs[i1], rhs[i2]]
                    V = np.linalg.lstsq(A_, b_, rcond=None)[0]
                    if np.abs(V).max() > 40:
                        continue
                    Xk = fpos_vac(Xa, V, t0, T[idx])
                    if Xk[:, 2].min() < -0.1:
                        Xk_ok = Xk[:, 2] >= -0.1
                    else:
                        Xk_ok = np.ones(len(idx), bool)
                    d = np.hypot(*(project(P, Xk) - X2[idx]).T)
                    hit = (d <= tol) & Xk_ok
                    n_in = len(np.unique(F[idx][hit]))
                    if n_in >= min_in and (best is None or n_in > best[0]):
                        best = (n_in, off, V, idx[hit])
        if best is None:
            continue
        n_in, off, V, hits = best
        # one peak per frame: the closest
        t0 = (fa + off) / a.fps
        pr_h = project(P, fpos_vac(Xa, V, t0, T[hits]))
        dd = np.hypot(*(pr_h - X2[hits]).T)
        order = np.lexsort((dd, F[hits]))
        hs = hits[order]
        keep = np.r_[True, F[hs][1:] != F[hs][:-1]]
        hs = hs[keep]
        X, err, prm = fit_flight(P, T[hs], X2[hs], (Xa, V, t0), (Xa, t0))
        fr = np.arange(fa + off, F[hs].max() + 1)
        Xall = fpos(prm[0], prm[1], prm[2], fr / a.fps)
        if not ok(err, X, a.rms, a.max_px, True, fps=a.fps, t=T[hs]) or Xall[:, 2].max() < a.min_height:
            continue
        pr = project(P, Xall)
        clash = [f for k, f in enumerate(fr) if f in det.index and
                 np.hypot(det.x[f] - pr[k, 0], det.y[f] - pr[k, 1]) > 3 * tol]
        if clash:
            continue
        found.append((fr, Xall, pr, len(hs), fa + off))
    return found



def build(P, path, peaks, players, a):
    """path table -> (flight table, events table, summary dict)"""
    global K_DRAG
    K_DRAG = a.drag
    path = path.reset_index(drop=True).copy()
    det = path[path.src == "det"]
    run_id = (det.frame.diff() > 3).cumsum()
    path["z"] = np.nan
    path["seg"] = -1
    path["kind"] = "none"
    path["speed"] = np.nan
    events, anchors = [], []
    n_refit = n_dropped = seg_no = 0
    for _, r in det.groupby(run_id):
        if len(r) < 3:
            continue
        t = (r.frame.to_numpy() - r.frame.iat[0]) / a.fps + r.frame.iat[0] / a.fps
        px = r[["x", "y"]].to_numpy(float)
        frames = r.frame.to_numpy()
        segs = segment_run(P, t, px, a)
        kinds = classify_breaks(P, t, px, segs, frames, players, a) if segs else []
        if segs:
            nf, nd = check_breaks(P, t, px, segs, kinds, frames, players, a)
            n_refit += nf
            n_dropped += nd
        for k, (i0, i1, kind, X, prm, *_) in enumerate(segs):
            idx = r.index[i0:i1]
            if kind == "none":
                X = np.c_[floor_point(P, px[i0:i1], np.full(i1 - i0, R_BALL))[:, :2], np.full(i1 - i0, np.nan)]
            path.loc[idx, ["x_m", "y_m", "z"]] = X
            path.loc[idx, "seg"] = seg_no
            path.loc[idx, "kind"] = kind
            dt = np.diff(t[i0:i1])
            v = np.linalg.norm(np.diff(X, axis=0), axis=1) / np.maximum(dt, 1e-3)
            path.loc[idx, "speed"] = np.r_[v[:1], v] if len(v) else np.nan
            v_in = np.nan
            if k > 0 and len(segs[k - 1][3]) > 1:
                pX = segs[k - 1][3]
                v_in = np.linalg.norm(pX[-1] - pX[-2]) * a.fps
            events.append((int(frames[i0]), kinds[k], v_in, v[0] if len(v) else np.nan,
                           round(float(X[0, 2]), 2)))
            seg_no += 1
        if segs and segs[-1][2] == "roll":
            Xr = segs[-1][3]
            v_end = np.linalg.norm(Xr[-1] - Xr[-2]) * a.fps if len(Xr) > 1 else 0.0
            anchors.append((int(frames[segs[-1][1] - 1]), Xr[-1], v_end))
    n_found = 0
    if a.search and anchors and peaks is not None:
        for fr, X, pr, n_in, f_launch in flight_search(P, path, peaks, anchors, a):
            known = set(path.frame[path.frame.isin(fr)])
            add = pd.DataFrame({"frame": [f for f in fr if f not in known]})
            path = pd.concat([path, add], ignore_index=True).sort_values("frame").reset_index(drop=True)
            path["frame"] = path.frame.astype(int)
            m = path.frame.isin(fr)
            k = (path.frame[m] - fr[0]).to_numpy().astype(int)
            path.loc[m, ["x", "y"]] = pr[k]
            path.loc[m, ["x_m", "y_m", "z"]] = X[k]
            path.loc[m, "src"] = "flight"
            path.loc[m, "kind"] = "flight"
            path.loc[m, "seg"] = seg_no
            v = np.linalg.norm(np.diff(X, axis=0), axis=1) * a.fps
            path.loc[m, "speed"] = np.r_[v[:1], v][k]
            events.append((int(f_launch), "launch (found)", np.nan, float(v[0]) if len(v) else np.nan, 0.04))
            seg_no += 1
            n_found += 1
    fl = path.z.notna()
    s = project(P, np.c_[path.x_m, path.y_m, np.zeros(len(path))])
    path["sx"], path["sy"] = np.where(fl, s[:, 0], np.nan), np.where(fl, s[:, 1], np.nan)
    path = path.round({"x": 1, "y": 1, "x_m": 2, "y_m": 2, "z": 2, "sx": 1, "sy": 1, "speed": 1})
    ev = pd.DataFrame(events, columns=["frame", "kind", "speed_in", "speed_out", "height"]).round(1)
    ev = ev.sort_values("frame")
    return path, ev, {"segments": seg_no, "found": n_found, "refit": n_refit, "dropped": n_dropped}


def run(game, log=print, **opts):
    a = Params(**{k: v for k, v in opts.items() if k in Params.__dataclass_fields__})
    if a.fps is None:
        a.fps = GameClock.of(game).fps
    geo = Geom.of(game)
    RINK[:] = geo.rink.size
    P = geo.camera()
    players = players_by_frame(pd.read_csv(game.path("players"), usecols=["frame", "player", "x_m", "y_m"]))
    path = pd.read_csv(game.path("ball_path"))
    peaks = pd.read_csv(game.path("ball_det")) if a.search else None
    if peaks is not None:
        peaks = peaks[peaks.score >= 0.15]
    out, ev, info = build(P, path, peaks, players, a)
    out.to_csv(game.out("ball_flight"), index=False)
    ev.to_csv(game.out("ball_flight_events"), index=False)
    d = out[out.src == "det"]
    c, e = d.kind.value_counts(), ev.kind.value_counts()
    log(f"{len(d)} detected frames: rolling {c.get('roll', 0) / len(d):.0%}, flying "
        f"{c.get('flight', 0) / len(d):.0%}, not fitted {c.get('none', 0) / len(d):.0%}; "
        f"{info['segments']} segments; bounces {e.get('bounce', 0)}, deflections {e.get('deflection', 0)}, "
        f"landings {e.get('landing', 0)}, found by the search {info['found']}; impossible breaks: "
        f"{info['refit']} refitted, {info['dropped']} dropped; max height {out.z.max():.1f} m")
    return out, ev
