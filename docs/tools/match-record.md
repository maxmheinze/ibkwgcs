# Match record

The official data of the game: both teams, roster (numbers, names, goalies), goals with scorer
and assist, penalties, date, venue, competition and final score. Used by the lineup, the clock
check (goals listed next to the stops), the scoreboard's power play bar, shot tagging (goals and
scorers pre-filled), lower thirds, the graphics and the Game Center file.

Two ways to get it: **from Floorballflash** (only public data is read; nothing is written there)
or **entered by hand** for a game that is not on Floorballflash. Both end up in the same file,
and everything works the same with either.

## GUI

**Tools → Match record**

- **From Floorballflash:** enter the **Floorballflash game id** (the number at the end of the
  game's address, e.g. `…/game/17001`), **Fetch**. Fetch again after the game when the official
  report is complete (goals, penalties).
- **Which team is yours:** your side is found by your team's name (*This computer → Our team*).
  If neither team has that name, the page asks: **home** or **away**. The choice is saved for
  this game, and that team name is remembered for the next games on this computer. The side can
  be changed later on the same page.
- **Edit goals and penalties:** wrong or missing scorers, assists or penalties. Your corrections
  are kept when the data is fetched again.
- **Enter the match record by hand** (no Floorballflash game: friendly, tournament, another
  league):
  - both teams: name, abbreviation, color, and whether you play at home or away;
  - date, start time, venue, competition, number of periods, minutes per period;
  - final score (`ours:theirs`; empty = counted from the goals);
  - goals: period, time on the game clock (`mm:ss`), team, scorer and assist number, penalty
    shot, empty net;
  - penalties: period, time, team, player number, minutes, code;
  - both rosters, one player per line: number, name, and `G` for a goalie
    (`1 Alex Example G`, `9 Sam Sample`).

  **Save** also fills the game settings (teams, date, score, periods). Fetching from
  Floorballflash later keeps the goals and penalties entered here.

## CLI

```bash
gcs set <game> flash_game_id=17001
gcs tool <game> flash                     # or: gcs run <game> flash
gcs set <game> flash_us=away              # your side when neither team has your team's name
```

The match record by hand has no command; it is entered in the app window (or copied from another
game folder's `setup/flash.json`).

## Files

`setup/flash.json` in the game folder (both ways; `"source": "manual"` for one entered by hand).
`setup/flash_sides.json`: the two team names when the fetch asked for your side.
