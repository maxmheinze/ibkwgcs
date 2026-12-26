"""Tagged shots with positions from the current data (#22b).

A shot tagged while its shooter had no track keeps "no position" in shots.json; labels improve
later. Every reader takes the shots from here: a shot without a manual position (manual: true)
and without x_m / y_m gets the shooter's position from players.csv at the shot frame (nearest
row within 0.5 s); shots.json itself is never changed. Tagged positions stay as they are."""
import json

import numpy as np
import pandas as pd

WINDOW_S = 0.5


def fill_positions(shots, players, fps, log=None):
    """shots (list of dicts) -> same list, missing shooter positions filled (filled_from: 'players')"""
    need = [s for s in shots if s.get("x_m") is None and not s.get("manual") and s.get("shooter")
            and s.get("team") == "own"]
    if not need or players is None:
        return shots
    by = {k: (d.frame.to_numpy(), d[["x_m", "y_m"]].to_numpy())
          for k, d in players.dropna(subset=["x_m", "y_m"]).sort_values("frame").groupby(players.player.astype(str))}
    w = WINDOW_S * fps
    filled, missing = 0, []
    for s in need:
        f = s.get("shot_frame", s["frame"])
        fr, xy = by.get(str(s["shooter"]), (None, None))
        if fr is not None and len(fr):
            i = int(np.clip(np.searchsorted(fr, f), 1, len(fr) - 1)) if len(fr) > 1 else 0
            j = i - 1 if len(fr) > 1 and abs(fr[i - 1] - f) <= abs(fr[i] - f) else i
            if abs(fr[j] - f) <= w:
                s["x_m"], s["y_m"] = round(float(xy[j, 0]), 2), round(float(xy[j, 1]), 2)
                s["filled_from"] = "players"
                filled += 1
                continue
        missing.append(s)
    if log:
        log(f"shot positions: {filled} filled from the current positions"
            + (f", {len(missing)} still without one (tag them by hand)" if missing else ""))
    return shots


def load(game, log=None):
    """the game's tagged shots (list of dicts), positions filled from players.csv"""
    with open(game.path("shots"), encoding="utf-8") as fh:
        shots = json.load(fh)["shots"]
    if any(s.get("x_m") is None for s in shots) and game.exists("players"):
        from ..core.settings import game_fps
        pl = pd.read_csv(game.path("players"), dtype={"player": str}, usecols=["frame", "team", "player", "x_m", "y_m"])
        shots = fill_positions(shots, pl[pl.team == "own"], game_fps(game), log)
    return shots
