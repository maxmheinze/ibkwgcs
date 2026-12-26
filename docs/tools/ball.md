# Ball detection

Finds the ball in every frame of the play periods with our own ball detector. The
[game data](game-data.md) then builds the ball path, flights, possession, touches and passes.

## GUI

**Tools → Ball detection → Run**. Needs the ball detector (*This computer → Networks*). Takes
1–2 hours; continues where it stopped.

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
