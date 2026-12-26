# Highlight reel

The goals (and any moments you add) one after the other: the play before the goal, then a
slow-motion replay, with the scoreboard and the scorer's name and number as a lower third.
16:9, 1080p, 50 fps.

## Clip editor (Edit → Highlight clips)

Without editing there is one clip per goal (10 s before to 3 s after the goal, with a
slow-motion replay of the last seconds). **Edit** opens the clip editor:

- The list of clips at the bottom; click one to go there.
- **Start = now** / **End = now**: the clip's start and end at the video position.
- **Replay from now** / **Replay to now**: the part shown again in slow motion; **No replay**.
- **Replay speed**: 0.25×, 0.33×, 0.5×, 0.75×.
- **Play the clip**, **Play the replay part** (at its speed) to check.
- **New clip here**: an own clip (a save, a nice pass) at the video position.
- **Earlier / Later** change the order, **Remove** takes a clip out, **Back to one per goal**
  starts over.
- Keys: **← →** 1 s, **, .** one frame, **Space** play.
- **Save**. The same clips are used by the [full game with replays](full-game-replays.md).

Times are on the game video. The replays are cut from the camera original in its full frame
rate (e.g. 100 fps → smooth slow motion) when it is there.

## GUI

**Media export → Highlight reel**

| Option | |
|---|---|
| Scoreboard | on / off |
| Goal scorer name + number | the lower third (names from Floorballflash) |
| Scoreboard during replays | off: hidden during each replay |
| Name + number appears | *2 s after the goal*, *at the replay*, *at clip start* |
| Replay sound | *Game sound continues*, *Slowed sound*, *Off* |
| Between clips | *Flash* (white flash), *Cut* |

**Save to** a `.mp4`, **Export**.

## CLI

```bash
gcs export-media <game> highlights ~/Desktop/goals.mp4
gcs export-media <game> highlights ~/Desktop/goals.mp4 scorer=false replay_sound=slowed transition=cut slowmo=0.33
```

Options: `scoreboard`, `scorer` (`true`/`false`), `replay_scoreboard` (`true`/`false`),
`lower_third_at` (`goal`/`replay`/`start`), `replay_sound` (`continue`/`slowed`/`off`),
`transition` (`flash`/`cut`), `slowmo` (one speed for every replay, overrides the clips'),
`quality` (`web`/`master`). The clips are edited in the app window (`edit/reel.json`).
