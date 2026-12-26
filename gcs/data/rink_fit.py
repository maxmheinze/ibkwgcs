"""Precise rink from the floor markings (port of calibrate_rink.py): the person clicks known
markings (IFF large field 40 x 20 m, or the game's own rink size: Dims); the fit moves the four
rink corners of the rink-corners file as far as the clicks require (least squares in pixels, a
weak pull back to the start keeps what few clicks cannot determine). Output:
setup/rink_precise.json in the old format.

Point names stay those of the large field (they are the keys in saved files): "front" = the
bench side (y = 0), "left" = the goal at x = 0. display_name() words them for a camera behind a
goal (near / far goal, bench side / far side)."""
import cv2
import numpy as np
from scipy.optimize import least_squares

from ..core.geometry import GOAL_DEPTH, LARGE

L, W = 40.0, 20.0                     # the large field (old callers)
CORNERS_M = np.array([[0, W], [0, 0], [L, 0], [L, W]], float)
PRIOR = 0.05      # a corner moved by 20 px costs as much as a 1 px click error

FIRST = ["center line at back boards", "left crease, center-side corner, front side",
         "right crease, center-side corner, front side", "left face-off dot, back",
         "right face-off dot, back", "center spot", "left face-off dot, front",
         "right face-off dot, front"]


def corners_m(D=LARGE):
    return np.array([[0, D.W], [0, 0], [D.L, 0], [D.L, D.W]], float)


def all_points(D=LARGE):
    Lx, Wy, gl, my = D.L, D.W, D.goal_line, D.GY
    a0, ay0, a1, ay1 = D.area(True)
    c0, cy0, c1, cy1 = D.crease(True)
    dot = min(1.5, Wy * 0.075)
    P = [("center line at back boards", Lx / 2, Wy), ("center spot", Lx / 2, my),
         ("center line at front boards", Lx / 2, 0)]
    for side, x0, s in (("left", 0.0, 1), ("right", Lx, -1)):
        def X(d):
            return x0 + s * d
        P += [(f"{side} crease, back corner, front side", X(a0), ay0),
              (f"{side} crease, center-side corner, front side", X(a1), ay0),
              (f"{side} crease, center-side corner, back side", X(a1), ay1),
              (f"{side} crease, back corner, back side", X(a0), ay1),
              (f"{side} goalkeeper area, goal line, front side", X(c0), cy0),
              (f"{side} goalkeeper area, center-side, front side", X(c1), cy0),
              (f"{side} goalkeeper area, center-side, back side", X(c1), cy1),
              (f"{side} goalkeeper area, goal line, back side", X(c0), cy1),
              (f"{side} face-off dot, front", X(gl), dot),
              (f"{side} face-off dot, back", X(gl), Wy - dot)]
    P += [("center face-off dot, front (if painted)", Lx / 2, dot),
          ("center face-off dot, back (if painted)", Lx / 2, Wy - dot),
          ("board corner back-left (where straight boards would meet)", 0, Wy),
          ("board corner back-right", Lx, Wy),
          ("board corner front-left", 0, 0), ("board corner front-right", Lx, 0)]
    return [(n, round(float(x), 3), round(float(y), 3)) for n, x, y in P]


def points(D=LARGE):
    """(name, x_m, y_m), well spread ones first"""
    P = all_points(D)
    return [q for n in FIRST for q in P if q[0] == n] + [q for q in P if q[0] not in FIRST]


def display_name(name, near=None):
    """the point's name for the person: as it is for a side camera; for a camera behind a goal
    (near = 'left' | 'right': the goal in front of it) near / far goal and bench side / far side,
    and "goal area" for the 4 x 5 m box"""
    n = name.replace("crease", "goal area")
    if near is None:
        return n
    far = "right" if near == "left" else "left"
    for a, b in ((f"{near} ", "near-goal "), (f"{far} ", "far-goal "), ("front side", "bench side"),
                 ("back side", "far side"), ("back boards", "far boards"), ("front boards", "bench-side boards")):
        n = n.replace(a, b)
    import re
    n = re.sub(r", front( \(if painted\))?$", r", bench side\1", n)
    n = re.sub(r", back( \(if painted\))?$", r", far side\1", n)
    n = n.replace("board corner back-left", "board corner far side, x = 0").replace(
        "board corner back-right", "board corner far side, x = L").replace(
        "board corner front-left", "board corner bench side, x = 0").replace(
        "board corner front-right", "board corner bench side, x = L")
    return n


def model_lines(n=20, D=LARGE):
    """polylines of the markings in meters, densified (long lines bend near the frame edge)"""
    Lx, Wy = D.L, D.W
    out = [[(0, 0), (Lx, 0), (Lx, Wy), (0, Wy), (0, 0)], [(Lx / 2, 0), (Lx / 2, Wy)]]
    for left in (True, False):
        a0, ay0, a1, ay1 = D.area(left)
        c0, cy0, c1, cy1 = D.crease(left)
        out.append([(a0, ay0), (a1, ay0), (a1, ay1), (a0, ay1), (a0, ay0)])
        out.append([(c0, cy0), (c1, cy0), (c1, cy1), (c0, cy1), (c0, cy0)])
    dense = []
    for pl in out:
        pts = []
        for (x1, y1), (x2, y2) in zip(pl[:-1], pl[1:]):
            pts += [(x1 + s * (x2 - x1), y1 + s * (y2 - y1)) for s in np.linspace(0, 1, n)]
        dense.append(pts)
    return dense


def grid_lines(D=LARGE):
    return [[(x, 0), (x, D.W)] for x in np.arange(5, D.L, 5)] + [[(0, y), (D.L, y)] for y in np.arange(5, D.W, 5)]


def homography4(src, dst):
    """exact homography from 4 point pairs in float64 (cv2 works in float32: too coarse for the
    optimizer's small steps)"""
    A, rhs = [], []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); rhs.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); rhs.append(v)
    h = np.linalg.solve(np.array(A, float), np.array(rhs, float))
    return np.append(h, 1.0).reshape(3, 3)


def to_px(H, pts):
    p = np.array(pts, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(p, H).reshape(-1, 2)


def fit(H0, clicks, D=LARGE):
    """clicks {point index: [x, y] px} -> (H m->px, {index: error in meters})"""
    P = points(D)
    CM = corners_m(D)
    idx = sorted(clicks)
    if not idx:
        return np.array(H0, float), {}
    C0 = to_px(H0, CM)
    src = np.array([[P[k][1], P[k][2]] for k in idx], np.float64)
    dst = np.array([clicks[k] for k in idx], np.float64)

    def H_of(c):
        return homography4(CM, c.reshape(4, 2))

    def resid(c):
        return np.r_[(to_px(H_of(c), src) - dst).ravel(), PRIOR * (c - C0.ravel())]

    sol = least_squares(resid, C0.ravel(), method="lm")
    H = H_of(sol.x)
    back = to_px(np.linalg.inv(H), dst)
    return H, {k: float(np.hypot(*(back[j] - src[j]))) for j, k in enumerate(idx)}


def start_H(rink):
    return np.array(rink["H_m_to_px"], float)


def clicks_of(precise, D=LARGE):
    """saved points of a precise file -> clicks by index"""
    names = [n for n, _, _ in points(D)]
    return {names.index(q["name"]): list(q["px"]) for q in (precise or {}).get("points", []) if q["name"] in names}


def result(H, res, clicks, video_name, frame_size, time_s, D=LARGE, corner_order=None):
    """the rink_precise.json content (old format)"""
    P = points(D)
    Hinv = np.linalg.inv(H)
    cm = corners_m(D).tolist()
    cpx = to_px(H, cm)
    poly = [[round(float(x), 1), round(float(y), 1)] for x, y in cpx]
    return {"video": video_name, "frame_size": list(frame_size), "time_s": time_s, "rink_size_m": [D.L, D.W],
            "corner_order": corner_order or ["back-left", "front-left", "front-right", "back-right"],
            "corners_px": poly, "corners_m": cm,
            "H_m_to_px": (H / H[2, 2]).tolist(), "H_px_to_m": (Hinv / Hinv[2, 2]).tolist(),
            "rink_polygon": poly,
            "points": [{"name": P[k][0], "m": [P[k][1], P[k][2]],
                        "px": [round(clicks[k][0], 1), round(clicks[k][1], 1)],
                        "error_m": round(res.get(k, 0.0), 3)} for k in sorted(clicks)]}


def moved(start_rink, H, D=LARGE):
    """how far the same pixel lands elsewhere on the rink than with the start file (mean, max m)"""
    probe = np.array([[x, y] for x in np.linspace(0, D.L, 5) for y in (0, D.W / 2, D.W)], float)
    d = np.hypot(*(to_px(np.array(start_rink["H_px_to_m"], float), to_px(H, probe)) - probe).T)
    return float(d.mean()), float(d.max())
