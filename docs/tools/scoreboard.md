# Scoreboard reading

Reads the game clock, the score and the period from the hall's scoreboard in the video. The
running clock maps every video frame to the game time; where the clock stops are the goals,
timeouts and penalties ([Clock stops and goals](clock-stops.md)).

| Step | What it does |
|---|---|
| Scoreboard area | Finds the scoreboard in the picture |
| Scoreboard: clock, score, period | Reads it through the whole game; gaps (a player in front of it) are filled from the frames around |

Two kinds of boards: **digits** (score, period and clock readable) and **small panel** (only
whether the clock runs; the score then comes from Floorballflash and the goals).
No scoreboard in the picture (or one that can't be read, e.g. a TV screen): choose **No
scoreboard in the picture** as the board type; you then mark the stops yourself in
[Clock stops and goals](clock-stops.md#no-scoreboard-in-the-picture).

## GUI

**Tools → Scoreboard reading → Run**.

If the area is not found (log: *scoreboard not found*), mark it by hand: **Mark** →
drag a box around the scoreboard (clock, score and period inside, a little margin), choose the
**Board type**, **Test reading** (shows what it reads), **Save**, then **Run** again.
**Earlier / Later frame** moves 30 s.

## CLI

```bash
gcs tool <game> scoreboard
```

Marking the area needs the app window.

## Files

`setup/board_area.json`, `clock/gameclock.json`; cache `board.npz`.

## Tips

- The board must be in the picture and readable in the straightened video.
- A clock that is hard to read shows up in *Where to look first* (overnight run) as a low
  readable share.
