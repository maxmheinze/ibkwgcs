# Overnight run

All automatic processing of a game in one go, after [Prepare video](prepare-video.md) and the
setup by hand ([rink corners](rink-corners.md), [play periods](play-periods.md); the
[lineup](lineup.md) and [match record](match-record.md) improve the identification).

| Step | Tool page | Time (1 h game, 4K, Apple M-series) |
|---|---|---|
| Player detection | [Detection and tracking](tracking.md) | 2.5–3.5 h |
| Jersey colors | [Detection and tracking](tracking.md) | 15 min |
| Tracking | [Detection and tracking](tracking.md) | 5 min |
| Scoreboard area, Scoreboard: clock, score, period | [Scoreboard reading](scoreboard.md) | 10–20 min |
| Team colors, Training labels, Crops / numbers / thumbnails, Identification network, Proposal per track, Review clips | [Player identification](identification.md) | 1–1.5 h |
| Ball detection | [Ball detection](ball.md) | 1–2 h |

## GUI

**Tools → Overnight run → Start**. The list shows each step's state; the job pane the live log.

- The computer is kept awake while it runs. A laptop: plugged in, lid open.
- If it stops (restart, power cut, **Stop**), **Start** again: detection, number reading and
  the ball continue where they stopped; finished steps are skipped.
- If a network is missing (*This computer → Networks*), it asks before starting.
- **Where to look first** (below) is the quality report once the run is done: e.g. how much of
  the game the scoreboard was readable, how many tracks are unsure. Green = fine, orange = have a
  look, red = something is wrong.
- **Color groups**: the team colors are named automatically (our team, opponent, referee,
  goalies) from earlier games against the same opponent or from the jersey colors. If it is
  unsure, a pencil shows: **Check** and name the groups ([Player identification](identification.md#color-groups-you)),
  then **Start** again.

## CLI

```bash
gcs tool <game> overnight         # runs what is ready, in order; prints a plan first
gcs report <game>                 # the quality report
```

Or the steps one by one, e.g. `gcs run <game> detect colors track --chain`.

`caffeinate` is not needed: the Studio keeps the computer awake itself.
