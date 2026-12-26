# Game data

Turns the checked tracks, the clock and the shots into the numbers.

| Step | What it makes | Needs |
|---|---|---|
| Player positions | One clean position per player and frame in rink meters (opponents and referees too) | tracks, labels, precise rink, periods, clock |
| Shifts | Every shift of every player: start, end, length, distance, top speed; per player time played, shifts, distance, speed | positions, clock, lineup |
| Ball: path, passes, possession | Ball path and height, possession per team, touches (one-touch, block, deflection), passes, balls out, free hits; per player, line, team | ball detection (off with *Ball data* off) |
| Expected goals | The chance of a goal for every shot from where it was taken | shots |
| Shot numbers per player and per shot | Shots, on goal, goals, blocked per player; a table with one row per shot | shots |
| Momentum | Who is pushing over the game, every 10 s of game time | expected goals, clock (ball data improves it) |

Expected goals and momentum are *off* in a mode of play without goalies (4 on 4); saves and
save % are left empty there.

Run it after the checks, and again after every correction: only what changed is redone.

## GUI

**Tools → Game data → Run**

## CLI

```bash
gcs tool <game> stats
gcs run <game> players shifts                   # single steps
```

## Files

`data/players.csv.gz`, `data/shifts.csv`, `data/shift_players.csv`, `ball/…`, `shots/xg.csv`,
`shots/players.csv`, `shots/table.csv`, `shots/momentum.csv`. For tables to open in a
spreadsheet use the [Tables](../exports/tables.md) export.
