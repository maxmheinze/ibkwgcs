# Full game with replays

The [full game video](full-game.md) with the replays of the [highlight clips](highlights.md#clip-editor-edit--highlight-clips)
shown over the live game a few seconds after each goal, so nothing of the game is missed.

## GUI

**Media export → Full game with replays**. **Edit** opens the highlight clip editor (the
replays are those clips' replay parts).

| Option | |
|---|---|
| Camera, Camera follows, Quality, Scoreboard | as in the [full game video](full-game.md) |
| Replay shown | *Large, game behind*: the replay fills most of the picture; *Small window*: in a corner |

## CLI

```bash
gcs export-media <game> fullgame_replays ~/Desktop/game_replays.mp4 replay_layout=corner
```

Options: `follow`, `camera`, `quality`, `scoreboard`, `replay_layout` (`inset`/`corner`).
