"""Rink geometry and time helpers shared by many steps.

Rink: L x W m per game (Dims; the large field 40 x 20 is the default). x 0-L along the length from
the left end, y 0 (front boards / bench side) - W. Goals at x = goal_line and L - goal_line, y = W/2.
With the main camera behind a goal the same convention holds: the benches are at y = 0 and the
camera stands behind the goal at x = 0 (benches on its right) or x = L (benches on its left). Rink files (setup/rink.json,
rink_precise.json) hold H_px_to_m / H_m_to_px for the game video's pixels.
"""
import json

import numpy as np

RINK_L, RINK_W = 40.0, 20.0          # the large field: the default (old games, IBKW)
GOAL_X = (3.5, 36.5)
GOAL_Y = 10.0

# rink presets (game.json "rink"); every number can be changed per game
RINK_PRESETS = {
    "large": {"length": 40.0, "width": 20.0, "goal_line": 3.5, "area_depth": 4.0, "area_width": 5.0},
    "small": {"length": 24.0, "width": 14.0, "goal_line": 2.85, "area_depth": 3.0, "area_width": 4.0},
}
GOAL_DEPTH = 0.65                    # goal cage behind the goal line
GOAL_W = {"large": 1.6, "small": 0.9}   # goal mouth (m): large goals 160 x 115 cm, small goals 90 x 60 cm


class Dims:
    """size of one game's rink (m): x 0 - L along the length, y 0 (bench side / front boards) - W.
    Goals at x = goal_line and L - goal_line, y = W / 2. Large field 40 x 20 = the old constants."""

    def __init__(self, length=40.0, width=20.0, goal_line=3.5, area_depth=4.0, area_width=5.0, goal_w=1.6):
        self.L, self.W = float(length), float(width)
        self.goal_line = float(goal_line)
        self.area_depth, self.area_width = float(area_depth), float(area_width)
        self.goal_w = float(goal_w)

    @property
    def GX(self):
        return (self.goal_line, self.L - self.goal_line)

    @property
    def GY(self):
        return self.W / 2.0

    @property
    def mid(self):
        return (self.L / 2.0, self.W / 2.0)

    @property
    def large(self):
        return abs(self.L - 40.0) < 1e-6 and abs(self.W - 20.0) < 1e-6 and abs(self.goal_line - 3.5) < 1e-6

    def area(self, left=True):
        """goal area rectangle (x0, y0, x1, y1): from the back of the goal cage, area_depth long"""
        x0 = self.goal_line - GOAL_DEPTH
        x1 = x0 + self.area_depth
        y0, y1 = self.GY - self.area_width / 2, self.GY + self.area_width / 2
        return (x0, y0, x1, y1) if left else (self.L - x1, y0, self.L - x0, y1)

    def crease(self, left=True):
        """goalkeeper area: 1 x 2.5 m in front of the goal line (large field); scaled on others"""
        k = min(1.0, self.W / 20.0)
        x0, x1 = self.goal_line, self.goal_line + 1.0 * k
        y0, y1 = self.GY - 1.25 * k, self.GY + 1.25 * k
        return (x0, y0, x1, y1) if left else (self.L - x1, y0, self.L - x0, y1)

    def as_dict(self):
        return {"length": self.L, "width": self.W, "goal_line": self.goal_line,
                "area_depth": self.area_depth, "area_width": self.area_width, "goal_w": self.goal_w}

    def __repr__(self):
        return f"Dims({self.L:g} x {self.W:g} m, goal line {self.goal_line:g})"


LARGE = Dims()


def dims(src=None):
    """Dims of a game: a Game (its settings), a game.json dict, or None (the large field)"""
    if src is None:
        return LARGE
    if hasattr(src, "settings") and callable(src.settings):
        src = src.settings()
    r = (src or {}).get("rink") or {}
    base = RINK_PRESETS.get(r.get("preset") or "large", RINK_PRESETS["large"])
    v = {k: float(r.get(k) if r.get(k) is not None else base[k]) for k in base}
    from .settings import play
    return Dims(**v, goal_w=GOAL_W["small" if play(src)["small_goals"] else "large"])


def corner_targets(D, place="side", bench="right"):
    """(corner names in click order, their rink meters) for the rink-corners tool.
    side camera: back-left, front-left, front-right, back-right (as before).
    behind a goal: near-left, far-left, far-right, near-right as the camera sees them; the
    benches go to y = 0 (camera behind x = 0 with the benches on its right, else behind x = L)."""
    L, W = D.L, D.W
    if place != "behind":
        return (["back-left", "front-left", "front-right", "back-right"], [[0, W], [0, 0], [L, 0], [L, W]])
    names = ["near-left", "far-left", "far-right", "near-right"]
    if bench == "right":
        return names, [[0, W], [L, W], [L, 0], [0, 0]]
    return names, [[L, 0], [0, 0], [0, W], [L, W]]


def rink_dims(rink_data, fallback=None):
    """Dims a rink file was made with (rink_size_m), else the fallback / the large field"""
    fb = fallback or LARGE
    sz = (rink_data or {}).get("rink_size_m")
    if not sz or (abs(sz[0] - fb.L) < 1e-6 and abs(sz[1] - fb.W) < 1e-6):
        return fb
    return Dims(sz[0], sz[1], fb.goal_line, fb.area_depth, fb.area_width, fb.goal_w)


def odd(x):
    """nearest odd whole number >= 1, for centered windows (odd(0.5 * 30) = 15)"""
    return max(1, int(round(x)) // 2 * 2 + 1)


class Rink:
    def __init__(self, data):
        self.data = data
        self.H = np.array(data["H_px_to_m"], float)
        self.Hinv = np.array(data["H_m_to_px"], float) if "H_m_to_px" in data else np.linalg.inv(self.H)
        self.frame_size = tuple(data.get("frame_size", (0, 0)))
        self.size = tuple(float(v) for v in (data.get("rink_size_m") or (RINK_L, RINK_W)))   # (L, W) m

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as fh:
            return cls(json.load(fh))

    @staticmethod
    def _apply(H, pts):
        p = np.asarray(pts, float).reshape(-1, 2)
        q = np.c_[p, np.ones(len(p))] @ H.T
        return q[:, :2] / q[:, 2:3]

    def to_m(self, px):
        """pixel points (N, 2) -> rink meters (same as cv2.perspectiveTransform)"""
        return self._apply(self.H, px)

    def to_px(self, m):
        return self._apply(self.Hinv, m)

    def feet_m(self, x1, y1, x2, y2):
        """player position = bottom center of the box, in meters"""
        return self.to_m(np.c_[(np.asarray(x1) + np.asarray(x2)) / 2, np.asarray(y2)])
