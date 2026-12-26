"""The game clock of one game (clock/gameclock.json), as an object.

The file (unchanged format, so old games load):
  fps, periods: [{start_frame, end_frame, start_seconds, stops: [[f0, f1]...],
                  running: [[f0, f1, game_s at f0]...], game_seconds, types}], goals: [{frame,
  team, period, scored?}], period_length (s, default 1200), reviewed, us, ...

    c = GameClock.load(path)
    per, gs = c.game_time(frames)    # vectorised; gs NaN while stopped / outside periods
    t, per = c.display(frames)       # what a scoreboard shows: never blank
    f = c.frame_at(period, game_s)   # inverse: first frame showing that time
"""
import json

import numpy as np

from ..core.layout import write_json


class GameClock:
    def __init__(self, data, fps=None, period_length=None):
        """fps, period_length (s): for files without them (from the game settings)"""
        self.data = data
        if not data.get("fps"):
            if not fps:
                raise ValueError("game clock without fps: pass the game's fps")
            data["fps"] = fps
        self.fps = float(data["fps"])
        self.periods = data["periods"]
        self.period_length = float(data.get("period_length") or period_length or 1200.0)
        run = [(k, f0, f1, t0) for k, q in enumerate(self.periods, 1) for f0, f1, t0 in q["running"]]
        run.sort(key=lambda r: r[1])
        self._rk = np.array([r[0] for r in run], int)
        self._rf0 = np.array([r[1] for r in run], float)
        self._rf1 = np.array([r[2] for r in run], float)
        self._rt0 = np.array([r[3] for r in run], float)
        self._ps = np.array([q["start_frame"] for q in self.periods], float)
        self._pe = np.array([q["end_frame"] for q in self.periods], float)

    @classmethod
    def load(cls, path, fps=None, period_length=None):
        with open(path, encoding="utf-8") as fh:
            return cls(json.load(fh), fps, period_length)

    @classmethod
    def of(cls, game):
        from ..core.settings import period_seconds
        st = game.settings()
        return cls.load(game.path("clock"), st.get("fps"), period_seconds(st))

    def save(self, path):
        write_json(path, self.data)

    @property
    def goals(self):
        return self.data.get("goals", [])

    # ------------------------------------------------------------ frame -> time
    def period_of(self, frames):
        """period number (1..) of each frame inside a period (running or stopped), else 0"""
        f = np.asarray(frames, float)
        per = np.zeros(f.shape, int)
        for k in range(len(self.periods)):
            per[(f >= self._ps[k]) & (f < self._pe[k])] = k + 1
        return per

    def game_time(self, frames):
        """(period, game seconds since the period start) per frame; seconds NaN while the
        clock is stopped, period 0 outside all periods. Same as the old gameclock.game_time,
        but a stop counts to its period even where it reaches past the period's end."""
        f = np.asarray(frames, float)
        gs = np.full(f.shape, np.nan)
        per = np.zeros(f.shape, int)
        i = np.searchsorted(self._rf0, f, side="right") - 1
        ok = (i >= 0) & (f < self._rf1[np.clip(i, 0, None)])
        ii = i[ok]
        gs[ok] = self._rt0[ii] + (f[ok] - self._rf0[ii]) / self.fps
        per[ok] = self._rk[ii]
        for k, q in enumerate(self.periods, 1):
            for f0, f1 in q["stops"]:
                per[(f >= f0) & (f < f1)] = k
        return per, gs

    def display(self, frames):
        """(seconds shown, period) per frame, never blank: running clock; while stopped the
        time it stopped at; before a period 0:00 of it; after the last one its final time;
        never past the nominal period length. (old: overlay.clock_seconds, one frame a call)"""
        f = np.asarray(frames, float)
        per, gs = self.game_time(f)
        t = gs.copy()
        # stopped inside a period: time at the end of the last running stretch before f
        stopped = (per > 0) & ~np.isfinite(gs)
        if stopped.any():
            i = np.searchsorted(self._rf0, f[stopped], side="right") - 1
            j = np.clip(i, 0, None)
            same = (i >= 0) & (self._rk[j] == per[stopped])
            v = np.where(same, self._rt0[j] + (np.minimum(f[stopped], self._rf1[j]) - self._rf0[j]) / self.fps, 0.0)
            t[stopped] = v
        out = per == 0
        if out.any():
            fo = f[out]
            kk = np.empty(fo.shape, int)
            tt = np.empty(fo.shape, float)
            for n, x in enumerate(fo):
                after = np.flatnonzero(x >= self._pe)
                before = np.flatnonzero(x < self._ps)
                if len(before) and (not len(after) or self._ps[before[0]] - x < x - self._pe[after[-1]]):
                    kk[n], tt[n] = before[0] + 1, 0.0
                else:
                    k = after[-1] + 1 if len(after) else 1
                    kk[n], tt[n] = k, self.periods[k - 1]["game_seconds"]
            per[out], t[out] = kk, tt
        return np.clip(t, 0.0, self.period_length), per

    def text(self, frame):
        t, k = self.display([frame])
        s = int(t[0])
        return f"{s // 60:02d}:{s % 60:02d}", int(k[0])

    # ------------------------------------------------------------ time -> frame
    def frame_at(self, period, game_s):
        """first frame at which the clock of `period` shows game_s (float frame; the end of a
        running stretch when game_s falls exactly on a stop); None if outside"""
        for f0, f1, t0 in self.periods[period - 1]["running"]:
            t1 = t0 + (f1 - f0) / self.fps
            if t0 <= game_s <= t1 + 1e-9:
                return f0 + (game_s - t0) * self.fps
        return None

    def running_frames(self):
        """number of frames the clock runs, per period"""
        return [sum(f1 - f0 for f0, f1, _ in q["running"]) for q in self.periods]

    def goal_frame(self, g):
        """the moment of a goal: its clock stop, or "scored" when it fell later (penalty shot)"""
        return g.get("scored", g["frame"])

    # ------------------------------------------------------------ editing
    def rebuild_period(self, k):
        """running stretches and the period's game seconds from its stops (after editing stops)"""
        q = self.periods[k - 1]
        gop = round(0.4 * self.fps)
        q["stops"] = sorted([list(map(int, s)) for s in q["stops"]])
        for s in q["stops"]:
            if q["end_frame"] - s[1] < gop:
                s[1] = q["end_frame"]
            if s[0] - q["start_frame"] < gop:
                s[0] = q["start_frame"]
        seg, t, f = [], float(q.get("start_seconds", 0.0)), q["start_frame"]
        for a0, a1 in q["stops"] + [[q["end_frame"], q["end_frame"]]]:
            if a0 > f:
                seg.append([int(f), int(a0), round(t, 2)])
                t += (a0 - f) / self.fps
            f = max(f, a1)
        q["running"], q["game_seconds"] = seg, round(t, 1)
        self.__init__(self.data, period_length=self.period_length)
        return q
