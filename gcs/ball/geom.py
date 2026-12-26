"""Ball geometry of a game: video pixels <-> rink meters (the precise rink calibration) and
the 3x4 camera for the height fit (lens profile + how the video was straightened + the rink
homography -> camera position and angle).

Only the main camera (the straightened game video). The October-2026 second-camera geometry of
the old pipeline (ball_geom.py --alt) is not part of the Studio.
"""
import numpy as np

from ..core.geometry import Rink
from ..video import lens as L

R_BALL = 0.036


class Geom:
    def __init__(self, rink, K=None):
        self.rink = rink
        self.K = K
        self._P = None

    @classmethod
    def of(cls, game):
        rink = Rink.load(game.path("rink_precise"))
        st = game.settings()
        K = None
        try:
            p = L.get(st["camera"], game.config)
            u = st.get("undistort") or {}
            sw, sh = u.get("source_size") or (p["w"], p["h"])
            ow, oh = rink.frame_size if rink.frame_size[0] else (sw, sh)
            K = L.output_K(p, sw, sh, ow, oh, u.get("balance", 1.0), u.get("zoom", 1.0), u.get("vpos", 0.5))
        except (KeyError, L.LensError):
            pass
        return cls(rink, K)

    def to_m(self, x, y, frames=None):
        q = self.rink.to_m(np.c_[np.asarray(x, float), np.asarray(y, float)])
        return q[:, 0], q[:, 1]

    def to_px(self, xm, ym, frames=None):
        q = self.rink.to_px(np.c_[np.asarray(xm, float), np.asarray(ym, float)])
        return q[:, 0], q[:, 1]

    def camera(self):
        """3x4 projection: rink meters (z up) -> video pixels. Pose from the homography, refined
        so the floor plane matches it exactly on a grid (port of ball_flight.camera)"""
        if self._P is not None:
            return self._P
        if self.K is None:
            raise ValueError("no lens profile for this game: Game settings > Camera")
        import cv2
        from scipy.optimize import least_squares
        K, H = self.K, self.rink.Hinv
        B = np.linalg.inv(K) @ H
        lam = 2 / (np.linalg.norm(B[:, 0]) + np.linalg.norm(B[:, 1]))
        r1, r2, t = lam * B[:, 0], lam * B[:, 1], lam * B[:, 2]
        if t[2] < 0:
            r1, r2, t = -r1, -r2, -t
        Rm = np.c_[r1, r2, np.cross(r1, r2)]
        u, _, vt = np.linalg.svd(Rm)
        Rm = u @ vt
        if (-Rm.T @ t)[2] < 0:
            Rm[:, 2] *= -1
        L_, W_ = self.rink.size
        grid = np.array([(x, y) for x in np.linspace(0, L_, 9) for y in np.linspace(0, W_, 5)], float)
        hp = self.rink.to_px(grid)

        def res(v):
            Rv, _ = cv2.Rodrigues(v[:3])
            q = np.c_[grid, np.zeros(len(grid)), np.ones(len(grid))] @ (K @ np.c_[Rv, v[3:]]).T
            return (q[:, :2] / q[:, 2:] - hp).ravel()
        rv, _ = cv2.Rodrigues(Rm)
        sol = least_squares(res, np.r_[rv.ravel(), t])
        Rv, _ = cv2.Rodrigues(sol.x[:3])
        self._P = K @ np.c_[Rv, sol.x[3:]]
        return self._P


def players_by_frame(players):
    """{frame: rows (player, x_m, y_m)} from a players table"""
    p = players[["frame", "player", "x_m", "y_m"]]
    return {f: q for f, q in p.groupby("frame")}


def nearest(P, f, x, y):
    q = P.get(f)
    if q is None or not len(q):
        return None, np.inf, 0.0, 0.0
    dist = np.hypot(q.x_m.to_numpy() - x, q.y_m.to_numpy() - y)
    k = int(np.argmin(dist))
    return q.player.iat[k], dist[k], x - q.x_m.iat[k], y - q.y_m.iat[k]
