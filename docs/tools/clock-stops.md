# Clock stops and goals (you)

The scoreboard reading finds where the game clock stops. You say what each stop was: **goal**,
**timeout**, **penalty**, **injury**, **other** (or that it was a misread). Goals give the score
over time, the goal moments for highlights and the shot tagging; penalties the powerplay bar on
the scoreboard.

## GUI

**Tools → Clock stops and goals → Open**

1. The video jumps to 4 s before the first stop without a type.
2. Watch, then click the type. It moves on to the next stop.
3. **Previous / Next stop**, **Stop start / Stop end** to look again. The table lists all stops;
   click a number to go there.
4. Right: the goals from Floorballflash (period, game time, team, scorer) to compare.
5. **Save**.

## CLI

No command (watching the video). Afterwards `gcs tool <game> stats`.

## Files

`clock/gameclock.json` (the stop types are added to it).

## Tips

- The number of *goal* stops should match the final score. If a goal is missing, the clock may
  not have stopped (check the video around Floorballflash's goal time).
- Running the scoreboard reading again would replace your types: it asks first.
