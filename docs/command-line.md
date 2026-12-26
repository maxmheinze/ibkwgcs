# Command line

Everything the app window does can also be done in a terminal with `gcs`. Both work on the same
game folders and the same game list, so you can mix them (e.g. start the overnight run from the
terminal and check the IDs in the window).

## Calling `gcs`

| Installed app | Command |
|---|---|
| Mac | `"/Applications/IBKW Game Center Studio.app/Contents/MacOS/studio" --cli` |
| Windows | `gcs` (if *Add gcs to PATH* was ticked in the installer), else `"%LOCALAPPDATA%\Programs\IBKW Game Center Studio\gcs.cmd"` |
| Linux | `./IBKW-Game-Center-Studio-<version>-linux-x86_64.AppImage --cli` |
| From the source code | `python -m gcs.cli` (inside the project folder, its venv active) |

On a Mac, make it short once:

```bash
echo 'alias gcs="\"/Applications/IBKW Game Center Studio.app/Contents/MacOS/studio\" --cli"' >> ~/.zshrc
source ~/.zshrc
```

The first call after an installation or update may set up the Python environment first (the
same as the first start of the app, shown in the terminal).

`<game>` is either the path of a game folder or the short name of a game in this computer's game
list (`gcs games` shows them; the short name is the folder name).

## Commands

### This computer

| Command | |
|---|---|
| `gcs doctor` | What this computer can do: system, ffmpeg, hardware video encoders, processing module, GPU, estimated detection time |
| `gcs install-compute` | Install / update the processing module (PyTorch, Ultralytics, EasyOCR) |
| `gcs model` | The networks this computer uses and whether they are there |
| `gcs model <detector\|ids\|ball> <file>` | Use this file for that network |
| `gcs model <detector\|ids\|ball> --default` | Back to the file in the models folder |
| `gcs train-ids <game> [<game> ...] [--iters 3000] [--fresh] [--dest file.pt]` | Train a new identification network from checked games or clear number readings ([details](this-computer.md#train-the-identification-network)) |
| `gcs train-ball <game> [<game> ...] [--minutes 20] [--fresh] [--dest file.pt]` | Train a new ball detector from the games' ball labels; compared with the current one, not used until `gcs model ball <file>` ([details](this-computer.md#improve-the-ball-detector-for-your-hall)) |
| `gcs lenses [text]` | Camera profiles, searchable (`gcs lenses action 6`); the id is in brackets |
| `gcs lens-import <file>` | Add a Gyroflow lens profile (`.json`) |

### Games

| Command | |
|---|---|
| `gcs games` | The games on this computer and their folders |
| `gcs new <folder> --date 2026-12-19 --opponent "Example FC" --short EFC --color "#1f2a5a" [--flash-id 17001] [--camera <profile id>] [--files a.MP4 b.MP4 …]` | A new game folder, added to the list |
| `gcs add <folder>` | Add an existing game folder to the list |
| `gcs files <game> <file> [<file> …]` | The camera's files of the game, in recording order |
| `gcs set <game>` | Show the game settings |
| `gcs set <game> key=value [key=value …]` | Change settings; dotted keys for nested ones, JSON values (`score=5:3`, `fps=25`, `undistort.zoom=1.05`, `alt.use=true`, `opponent.color="#c8102e"`) |
| `gcs link <game> <key> [<path>]` | A video or cache of this game is elsewhere on this computer (e.g. `gcs link mygame video /Volumes/Ext/mygame.mp4`); without a path: back to the media folder. Keys: `original` (merged camera recording), `video` (straightened game video), `view` (viewing copy), `alt_video`, `alt4k` |
| `gcs status <game>` | Every step with its state (✓ done, ~ out of date, › ready, · waiting, ✎ to do by you, - off) and what it waits for |
| `gcs report <game>` | Quality report: where to look first |

### Running steps

| Command | |
|---|---|
| `gcs tool <game> <tool> [--overwrite]` | Everything a tool does that can run now, in order. Tools: `prepare_video`, `flash`, `overnight`, `tracking`, `scoreboard`, `identify`, `ball`, `altcam`, `stats` |
| `gcs run <game> <step> [<step> …] [--overwrite] [--chain]` | Single steps by id (`gcs status` lists them; ids below). `--chain` keeps the computer awake and prints a report at the end |

`gcs tool` runs only steps that are ready or out of date (done ones are skipped); `gcs run` runs
the named steps even when they are done. A step that would replace work a person checked or
edited (e.g. `track` after the IDs were checked) refuses; `--overwrite` runs it anyway and first
copies the edited files to the game folder's `backup/`.

Step ids, in pipeline order:

| Stage | Steps |
|---|---|
| Video and setup | `merge`, `undistort`, `viewcopy`, `crop`, `flash`, (you:) `lineup`, `rink`, `periods`, `calibrate` |
| Overnight | `detect`, `colors`, `track`, `board_area`, `clock`, `team_groups`, `pseudo`, `crops`, `identify`, `assign`, `review_clips`, `ball_detect` |
| Checks | (you:) `review_ids`, then `apply_review`; (you:) `label_check`, `stops`, `shot_tag` |
| Game data | `players`, `shifts`, `ball_finish`, `xg`, `shot_stats`, `momentum` |
| Second camera | `alt_merge`, `alt_sync`, `alt_detect`, `alt_fit`, (you:) `alt_calibrate`, `altview` |

The steps marked *you* are done in the editors of the app window; the command line cannot do
them.

### Exports

| Command | |
|---|---|
| `gcs export-media --list` | The media exports, what each needs, and its options |
| `gcs export-media <game> <export> <dest> [key=value …]` | Make one. `<dest>` is a file for videos, a folder for graphics and tables. Option values are JSON: `scoreboard=false`, `languages='["de"]'`, `range='[900,60]'` |
| `gcs export <game> <dest.zip>` | The game folder as one zip, without videos (to move a game to another computer) |
| `gcs import <game> <zip or folder> [--dry-run] [--force <file> …]` | Take new and newer files from another copy of the same game |
| `gcs open <zip> <folder>` | A game this computer does not have yet, from an exported zip |
| `gcs legacy-import <old folder> <g> <new folder>` | A game from the old script-based workflow (`<g>` = its short name, e.g. `ibk_abc`) |

Exports: `fullgame`, `highlights`, `fullgame_replays`, `portrait`, `clip`, `graphics`, `tables`,
`gamecenter`, `preview`. Their options are on the export pages ([Media exports](README.md#media-exports)).

### Second camera

```bash
gcs second-camera <game> --files A001.MP4 A002.MP4      # its clips, in recording order
gcs tool <game> altcam                                  # merge, sync, detect, fit, straightened view
gcs second-camera <game> --use yes                      # full-game video from it by default
gcs second-camera <game> --shots yes                    # tag shots on its straightened view
gcs second-camera <game> --grade 0.10,1.15,1.2          # color grade: black point, gamma, saturation
```

Files from the older workflow can be brought in instead: `--video` (merged recording, linked),
`--sync alt_<g>.json`, `--pose altcam_<g>.json`, `--view <date>_<g>_alt4k.mp4`. See
[Second camera](tools/second-camera.md).

## A whole game from the terminal

```bash
gcs new ~/Floorball/2026-12-19_wien --date 2026-12-19 --opponent "Example FC" --short EFC \
    --color "#c8102e" --flash-id 17001 --camera ibkw-dji-osmo-action-6-wide-3840x2160 \
    --files /Volumes/SD/DCIM/DJI_001/*.MP4
gcs tool 2026-12-19_wien prepare_video        # merge + straighten (about as long as the game)
gcs tool 2026-12-19_wien flash
# in the app window: Lineup, Rink corners, Play periods, Precise rink
gcs run 2026-12-19_wien detect colors track board_area clock team_groups pseudo crops \
    identify assign review_clips ball_detect --chain       # or: gcs tool 2026-12-19_wien overnight
# in the app window: Check player IDs, Clock stops and goals, (Label issues), Shot tagging
gcs run 2026-12-19_wien apply_review
gcs tool 2026-12-19_wien stats
gcs export-media 2026-12-19_wien gamecenter ~/Desktop/wien.json youtube=https://youtu.be/…
gcs export-media 2026-12-19_wien graphics ~/Desktop/wien_cards languages='["de"]'
```
