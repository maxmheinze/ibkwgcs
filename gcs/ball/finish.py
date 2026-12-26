"""Ball, after the person's steps: path -> flights / height -> events -> stats (the old
`ball_game.sh finish` without the cards: those are a media export now)."""
from . import events, flight, path, stats


def run(game, log=print, **opts):
    log("ball path")
    path.run(game, log, **opts)
    log("flights and height")
    flight.run(game, log, **opts)
    log("possession and passes")
    events.run(game, log, **opts)
    stats.run(game, log, **opts)
