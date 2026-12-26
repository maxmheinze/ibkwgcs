# Tables

The numbers as CSV files for a spreadsheet (Excel, Numbers, LibreOffice).

| Table set | Files |
|---|---|
| Shifts | `shifts.csv` (every shift), `players.csv` (per player: time played, shifts, distance, speed) |
| Shots | `shots.csv` (one row per shot), `shots_per_player.csv`, `xg.csv` |
| Ball | `ball_per_player.csv`, `ball_per_line.csv`, `ball_teams.csv` (touches, passes, possession) |

## GUI

**Media export → Tables**: tick the sets (all at first), **Save to** a folder, **Export**.

## CLI

```bash
gcs export-media <game> tables ~/Desktop/tables
gcs export-media <game> tables ~/Desktop/tables sets='["shifts"]'
```
