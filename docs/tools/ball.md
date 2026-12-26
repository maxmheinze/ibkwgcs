# Ball detection

Finds the ball in every frame of the play periods with our own ball detector. The
[game data](game-data.md) then builds the ball path, flights, possession, touches and passes.

## GUI

**Tools → Ball detection → Run**. Uses the ball detector of *This computer → Networks*; the
default one is downloaded the first time. Takes 1–2 hours; continues where it stopped.

The [quality report](overnight.md) shows the share of frames with a ball. When it is low (below
about half), the detector doesn't see well in your hall:
[improve it for your hall](../this-computer.md#improve-the-ball-detector-for-your-hall) with a few
hundred labeled frames, then run Ball detection again.

A game where it is not wanted: **Game settings → Game → Ball data** off.

## CLI

```bash
gcs tool <game> ball
gcs set <game> ball=false         # no ball data for this game
```

## Files

`ball/det.csv.gz`

## Tips

- Works best with 4K video. White balls on a light floor and the far side of the rink are the
  hardest; the path step fills short gaps.
