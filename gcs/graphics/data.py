"""Everything the cards read, loaded once per game, positions turned so that we attack x = 0
in every period (settings.normalise_xy: the old cards' convention)."""
import json
from functools import cached_property

import numpy as np
import pandas as pd

from ..clock.model import GameClock
from ..core.settings import normalise_xy, output_style, us
from ..data import lineup as LU


class GameData:
    def __init__(self, game):
        self.game = game
        self.st = game.settings()
        self.clock = GameClock.of(game)
        self.fps = self.clock.fps
        self.lines = LU.load(game.path("lineup")) if game.exists("lineup") else None
        self.flash = json.loads(game.path("flash").read_text(encoding="utf-8")) if game.exists("flash") else {}
        self.us_name, self.us_short = us(self.st, game.config)
        opp = self.st["opponent"]
        self.them_name = opp.get("name") or opp.get("short")
        self.them_short = opp.get("short") or "OPP"
        self.style = output_style(self.st, config=game.config)
        from ..core.geometry import dims
        from . import card
        self.D = dims(self.st)              # the game's rink; drawings scale it into the 40 x 20 layout
        card.set_rink(self.D)

    def turn(self, df, x="x_m", y="y_m"):
        df = df.copy()
        per = self.clock.display(df.frame.to_numpy())[1]
        df[x], df[y] = normalise_xy(self.st, df[x], df[y], per)
        return df

    def title(self, score=True):
        s = self.st.get("score")
        t = f"{self.us_name} – {self.them_name}"
        return f"{t} {s}" if s and score else t

    @cached_property
    def players(self):
        p = pd.read_csv(self.game.path("players"), dtype={"player": str})
        return self.turn(p)

    @cached_property
    def shifts(self):
        return pd.read_csv(self.game.path("shifts"), dtype={"player": str}) if self.game.exists("shifts") else None

    @cached_property
    def shots(self):
        if not self.game.exists("shots"):
            return None
        from ..shots.load import load as load_shots
        sh = pd.DataFrame(load_shots(self.game))
        sh = sh[sh.outcome.notna()].copy()
        sh["shooter"] = sh.shooter.astype(object)
        has = sh.x_m.notna()
        x, y = normalise_xy(self.st, sh.x_m.fillna(0), sh.y_m.fillna(0), sh.period.fillna(1).astype(int))
        sh["x_m"], sh["y_m"] = np.where(has, x, np.nan), np.where(has, y, np.nan)
        return sh

    @cached_property
    def flight(self):
        return self.turn(pd.read_csv(self.game.path("ball_flight"))) if self.game.exists("ball_flight") else None

    def has_ball(self):
        return self.game.exists("ball_flight") and (self.game.path("ball_events") / "passes.csv").exists()

    def events(self, name):
        return pd.read_csv(self.game.path("ball_events") / f"{name}.csv",
                           dtype={"player": str, "from": str, "to": str, "owner": str, "blocked_by": str})

    @cached_property
    def running(self):
        """running-clock frames with period, game_s and the (turned) ball"""
        rows = [(k, int(f0), int(f1), float(s0)) for k, q in enumerate(self.clock.periods, 1)
                for f0, f1, s0 in q["running"]]
        fr = np.concatenate([np.arange(f0, f1) for _, f0, f1, _ in rows])
        per = np.concatenate([np.full(f1 - f0, k) for k, f0, f1, _ in rows])
        gs = np.concatenate([s0 + (np.arange(f0, f1) - f0) / self.fps for _, f0, f1, s0 in rows])
        R = pd.DataFrame({"frame": fr, "period": per, "game_s": gs})
        if self.flight is not None:
            R = R.merge(self.flight[["frame", "x_m", "y_m", "z", "kind", "src", "speed", "seg"]], how="left")
        return R
