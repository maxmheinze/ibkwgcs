"""Back end of the shot tagging page (port of shot_tag.py; the page is gcs/ui/web/shots.html,
unchanged in use): game info (clock, goals with the scorer from Floorballflash, the rink band and
the goal close-ups), player positions in chunks, and saving shots/shots.json (old shots_<g>.json).

October games can tag on the second camera's straightened view (altview: setup/altview.json +
the alt4k video), as the old --alt."""
import json
import threading

import numpy as np
import pandas as pd

from ..clock.model import GameClock
from ..core import ffmpeg
from ..core.settings import game_fps

_cache = {}
_lock = threading.Lock()


def session(game, alt=False):
    """one tagging session per game (positions are loaded once: ~1 s for a game)"""
    key = (str(game.dir), alt)
    mt = tuple(game.path(k).stat().st_mtime if game.exists(k) else 0 for k in ("players", "clock", "rink_precise"))
    with _lock:
        s = _cache.get(key)
        if s is None or s.mt != mt:
            s = _cache[key] = ShotGame(game, alt)
            s.mt = mt
        return s


class ShotGame:
    def __init__(self, game, alt=False):
        self.game = game
        self.view = None
        if alt:
            from ..render import altview as AV
            self.AV = AV
            self.view = AV.load(game)
            self.video_key = "alt4k"
            self.fps = float(self.view["fps"])
            self.W, self.H = self.view["size"]
        else:
            self.video_key = "video"
            info = ffmpeg.probe(game.path("video"))
            self.fps = game_fps(game)
            self.W, self.H = info["width"], info["height"]
        self.clock = game.read_json("clock")
        self.clock.setdefault("fps", game_fps(game))
        self.gc = GameClock(self.clock)
        if self.view is not None:
            self.H_m2p = self.H_p2m = np.eye(3)
        else:
            rink = game.read_json("rink_precise" if game.exists("rink_precise") else "rink")
            self.H_m2p = np.array(rink["H_m_to_px"], float)
            self.H_p2m = np.array(rink["H_px_to_m"], float)
        self._pos = None
        self.lock = threading.Lock()

    # ---------- positions: per frame [team (0 ours / 1 theirs), number, x, y (feet px), height px, x_m, y_m]
    def positions(self):
        if self._pos is None:
            p = pd.read_csv(self.game.path("players"),
                            usecols=["frame", "team", "player", "x_m", "y_m", "x1", "y1", "x2", "y2"],
                            dtype={"player": str})
            p = p[p.team.isin(["own", "opp"])]
            if self.view is not None:     # second camera: from the rink positions
                p = p.dropna(subset=["x_m", "y_m"])
                starts = [pc["frames"][0] for pc in self.view["pieces"][1:]]
                piece = np.searchsorted(starts, p.frame.to_numpy(), side="right")
                ft, hd = np.zeros((len(p), 2)), np.zeros((len(p), 2))
                for k in np.unique(piece):
                    m = piece == k
                    ft[m] = self.AV.project(self.view, np.c_[p.x_m[m], p.y_m[m], np.zeros(m.sum())], k)
                    hd[m] = self.AV.project(self.view, np.c_[p.x_m[m], p.y_m[m], np.full(m.sum(), 1.8)], k)
                fx = pd.Series(ft[:, 0], index=p.index)
                fy = pd.Series(ft[:, 1], index=p.index)
                hh = pd.Series(ft[:, 1] - hd[:, 1], index=p.index)
                miss = pd.Series(False, index=p.index)
            else:
                fx = (p.x1 + p.x2) / 2
                fy = p.y2
                hh = p.y2 - p.y1
                miss = fx.isna()
            if miss.any():                # interpolated rows: feet from the rink position
                q = np.c_[p.x_m[miss], p.y_m[miss], np.ones(miss.sum())] @ self.H_m2p.T
                fx[miss] = q[:, 0] / q[:, 2]
                fy[miss] = q[:, 1] / q[:, 2]
            med = hh.groupby(p.player).transform("median")
            hh = hh.fillna(med).fillna(100)
            d = pd.DataFrame({"frame": p.frame, "t": (p.team == "opp").astype(int), "n": p.player,
                              "x": fx.round(0), "y": fy.round(0), "h": hh.round(0),
                              "xm": p.x_m.round(2), "ym": p.y_m.round(2)})
            d = d.sort_values("frame")
            self._pos = (d, d.frame.to_numpy())
        return self._pos

    def pos_chunk(self, f0, f1):
        d, fr = self.positions()
        a, b = np.searchsorted(fr, f0), np.searchsorted(fr, f1, side="right")
        out = {}
        for r in d.iloc[a:b].itertuples(index=False):
            out.setdefault(int(r.frame), []).append(
                [int(r.t), r.n, int(r.x), int(r.y), int(r.h), float(r.xm), float(r.ym)])
        return out

    # ---------- the rink band for the main view, the slots for the close-ups
    def m2p(self, x, y):
        if self.view is not None:
            return self.AV.project(self.view, np.array([[x, y, 0.0]]))[0]
        q = self.H_m2p @ [x, y, 1.0]
        return q[:2] / q[2]

    def player_height(self, sel):
        d, _ = self.positions()
        h = d.h[sel(d)]
        return float(h.median()) if len(h) else 100.0

    def _dims(self):
        from ..core.geometry import dims
        from ..core.settings import near_goal
        return dims(self.game), near_goal(self.game.settings())

    def band(self):
        D, near = self._dims()
        L_, W_ = D.L, D.W
        if near is not None:             # camera behind a goal: the far end at the top, the near end at the bottom
            xn, xf = (0.0, L_) if near == "left" else (L_, 0.0)
            hf = self.player_height(lambda d: (d.xm - xn).abs() < L_ / 4)
            hb = self.player_height(lambda d: (d.xm - xf).abs() < L_ / 4)
            out = [self.m2p(x, y) for x in np.linspace(0, L_, 21) for y in (0.0, W_)]
            ys = [q[1] for q in out]
            return [int(max(0, min(ys) - 2.0 * hb)), int(min(self.H, max(ys) + 0.3 * hf))]
        hb = self.player_height(lambda d: d.ym > W_ * 0.75)
        hf = self.player_height(lambda d: d.ym < W_ * 0.25)
        back = min(self.m2p(0, W_)[1], self.m2p(L_, W_)[1])
        a, b = self.m2p(0, 0), self.m2p(L_, 0)
        fy = [a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0]) for x in (0, self.W)]
        if self.view is not None:        # cylinder: the boards are curves
            xs = np.linspace(0, L_, 41)
            back = min(self.m2p(x, W_)[1] for x in xs)
            fy = [max(self.m2p(x, 0)[1] for x in xs)]
        y0 = max(0, back - 2.0 * hb)
        y1 = min(self.H, max(fy) + 0.3 * hf)
        return [int(y0), int(y1)]

    def goal_boxes(self):
        D, near = self._dims()
        out = []
        reach, half = 11.0 * D.L / 40.0, 5.5 * D.W / 20.0
        ya, yb = D.GY - half, D.GY + half
        at0, at1 = (0.3, 0.7) if near is None else (0.5, 0.5)
        for xs, gx, at in (((0.0, reach), D.GX[0], at0), ((D.L - reach, D.L), D.GX[1], at1)):
            px = np.array([self.m2p(x, y) for x in xs for y in (ya, yb)])
            x0, y0 = px.min(0)
            x1, y1 = px.max(0)
            g = self.m2p(gx, D.GY)[0]
            x0, x1 = g - at * (x1 - x0), g + (1 - at) * (x1 - x0)
            h = self.player_height(lambda d: (d.xm >= xs[0]) & (d.xm <= xs[1]) & (d.ym > ya - 0.5) & (d.ym < yb + 0.5))
            y0 -= 1.3 * h
            y1 += 0.1 * h
            out.append([float(x0), float(y0), float(x1), float(y1), float(g), float(self.m2p(gx, D.GY)[1])])
        return out

    # ---------- shots
    def load(self):
        return self.game.read_json("shots") if self.game.exists("shots") else {"shots": []}

    def save(self, data):
        for s in data.get("shots", []):
            s.pop("cand", None)
        with self.lock:
            from ..ui.tools import save
            save(self.game, "shots", data)

    def goals(self):
        """goals of the game clock with the scorer from Floorballflash (matched by team, period and
        game time, as the old scorers_<g>.json)"""
        sc = (self.game.read_json("flash") if self.game.exists("flash") else {}).get("goals", [])
        d, fr = self.positions()
        out = []
        for gl in self.clock.get("goals", []):
            t, k = self.gc.display([gl["frame"]])
            t, k = float(t[0]), int(k[0])
            gf = gl.get("scored", gl["frame"])
            best = None
            for s in sc:
                if s["team"] == gl["team"] and s["period"] == k:
                    dd = abs(s["game_s"] - t)
                    if dd <= 20 and (best is None or dd < best[0]):
                        best = (dd, s)
            scorer = best[1]["scorer"] if best else None
            f = int(gf - 0.6 * self.fps)
            a, b = np.searchsorted(fr, f), np.searchsorted(fr, f, side="right")
            ps = d.iloc[a:b]
            ps = ps[ps.ym >= 0.75]
            xm = ym = None
            if gl["team"] == "own" and scorer is not None:
                m = ps[ps.n == scorer]
                if len(m):
                    xm, ym = float(m.xm.iloc[0]), float(m.ym.iloc[0])
            elif gl["team"] == "opp":
                m = ps[ps.t == 1]
                if len(m):
                    from ..core.settings import defends
                    D, _ = self._dims()
                    ours = D.GX[1] if defends(self.game.settings(), k) == "right" else D.GX[0]
                    j = np.argmin(np.hypot(m.xm - ours, m.ym - D.GY))     # their scorer: nearest our goal
                    xm, ym = float(m.xm.iloc[j]), float(m.ym.iloc[j])
            out.append({"frame": int(gl["frame"]), "team": gl["team"], "period": k,
                        "game_s": round(t, 1), "scorer": scorer, "x_m": xm, "y_m": ym})
        return out

    def info(self):
        q = self.clock["periods"]
        return {"game": self.game.id, "fps": self.fps, "video_key": self.video_key, "periods": [
            {"start": p["start_frame"], "end": p["end_frame"], "running": p["running"],
             "stops": p["stops"], "types": p.get("types") or [None] * len(p["stops"]),
             "len": p["game_seconds"]} for p in q],
            "goals": self.goals(), "goal_boxes": self.goal_boxes(), "band": self.band(),
            "W": self.W, "H": self.H, "H_p2m": self.H_p2m.tolist(), "shots": self.load()["shots"],
            "rink": self._dims()[0].as_dict(), "we_defend": self.game.settings()["periods"]["we_defend"],
            "camera": "behind" if self._dims()[1] else "side"}


def parity_info(old_info, new_info):
    """test helper: the fields both versions compute"""
    keys = ("fps", "periods", "goals", "goal_boxes", "band", "W", "H", "H_p2m")
    return {k: json.dumps(old_info[k], sort_keys=True) == json.dumps(new_info[k], sort_keys=True) for k in keys}
