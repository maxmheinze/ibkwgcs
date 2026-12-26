"""The game's numbers as CSV tables (opens in Excel / Numbers / LibreOffice): shifts, per player,
shots, ball. Only what the game has."""
import shutil
from pathlib import Path

SETS = {
    "shifts": [("shifts", "shifts.csv"), ("shift_players", "players.csv")],
    "shots": [("shot_table", "shots.csv"), ("shot_players", "shots_per_player.csv"), ("xg", "xg.csv")],
    "ball": [("ball_players", "ball_per_player.csv"), ("ball_lines", "ball_per_line.csv"), ("ball_teams", "ball_teams.csv")],
}


def run(game, dest, sets=None, log=print, **_):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for s in (sets or SETS):
        for key, name in SETS[s]:
            if game.exists(key):
                shutil.copy2(game.path(key), dest / name)
                n += 1
    log(f"{n} tables -> {dest}")
