# Shot tagging (you)

Every shot of both teams: moment, shooter (ours by number, theirs by position), where it was
taken from, and the outcome. Gives the shot numbers per player, the shot map, expected goals,
momentum and the shot cards. 30–60 minutes per game.

## GUI

**Tools → Shot tagging → Open**. Opens in the whole window: the video on the left (with the
tracked players), the list of shots and the current shot on the right. The goals from
Floorballflash are already listed. **H** shows the help.

With a second camera set up for shots (*Game settings → Second camera → Tag shots on it*) the
video is its straightened view.

**Tagging a shot** (the video keeps running):

1. **F** at the moment of the shot. The time is set back by your reaction delay (adjust with
   **-** / **+**, shown as *delay*); the team is guessed from the goal the play is at (**T**
   switches).
2. Shooter: **1**–**4** picks one of the numbered candidates (orange circles), or click the
   player in the picture, or **Tab**, type the number, **Enter** for anybody else
   (**Shift+Tab**: only the number, the location stays). For the opponent it picks the
   position only.
3. Outcome: **S** saved (on goal), **W** wide, **B** blocked, **X** post, **G** goal.

Ours is complete with shooter and outcome, theirs with outcome: then it is saved. Keys in any
order. **F** again before it is complete keeps it unfinished (`?` in the list).

| Key | |
|---|---|
| Space | play / pause |
| ← → | 2 s back / forward (Shift: 10 s) |
| , . | one frame |
| ↑ ↓ | playback speed |
| J / K | previous / next shot (selects it; the same keys change it) |
| O | J / K only through opponent shots |
| V | zoomed loop of the shooter around the shot (V or click: back) |
| A | skip stoppages and period breaks (on by default) |
| M | sound on / off |
| ⌫ | delete the selected shot |
| Z | undo |
| Esc | leave the selected shot |

A shot marked up to 10 s before a goal's clock stop becomes that goal. Everything is saved at
once.

## CLI

No command (tagging in the video). Afterwards:

```bash
gcs run <game> xg shot_stats momentum        # or gcs tool <game> stats
```

## Files

`shots/shots.json`

## Tips

- Two passes are faster than one careful one: first all shots with **F** + outcome while the
  video runs at 1.5×, then **O** / **J** / **K** through them for the shooters.
- A teammate can tag on their computer: send them the game folder, import it back afterwards
  ([Import and export](import-export.md)). One person at a time: shot files are not merged.
