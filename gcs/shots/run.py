"""Step glue for the shot numbers."""
from . import stats, table


def stats_and_table(game, log=print, **opts):
    stats.run(game, log, **opts)
    table.run(game, log, **opts)
