# Full game video

The whole game as one video for YouTube: a virtual camera follows the play inside the
straightened 4K picture (or the second camera's), zooms out to a resting view in the breaks,
with the scoreboard (score, game clock, period, powerplay) on top and the game sound.

Needs: game video, player positions, clock (after the checks and [game data](../tools/game-data.md)).
Renders in about the length of the game (Apple Silicon, *Web* quality).

## GUI

**Media export → Full game video**

| Option | |
|---|---|
| Camera | *As set for the game* (Game settings → Second camera → Use it in the full-game video), *Main camera*, *Second camera* |
| Camera follows | *Players*, or *Players and ball*: also keeps the ball in the picture when the play is spread wide (needs the ball data) |
| Quality | *Web (YouTube)*: H.264, 1080p, small enough to upload; *Master*: HEVC, high bitrate, for further editing |
| Scoreboard | on / off |

**Save to**: choose the `.mp4` file. **Export**. The progress is in the job pane.

## CLI

```bash
gcs export-media <game> fullgame ~/Desktop/game.mp4
gcs export-media <game> fullgame ~/Desktop/game.mp4 follow=ball camera=alt quality=master scoreboard=false
```

| Option | Values |
|---|---|
| `follow` | `players` (default), `ball` |
| `camera` | `main`, `alt` (default: the game setting) |
| `quality` | `web` (default), `master` |
| `scoreboard` | `true` (default), `false` |
| `fps` | `25` (default) |

## Tips

- The scoreboard shows the opponent abbreviation and color from the game settings and the
  powerplay bar from the Floorballflash penalties.
- After uploading to YouTube put the link into **Game settings → Game → YouTube link** before
  making the [Game Center file](gamecenter.md).
