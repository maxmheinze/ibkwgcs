# This computer

**GUI:** **Tools → This computer** (also reachable from the start page before there is any game).
**CLI:** `gcs doctor`, `gcs install-compute`, `gcs model`, `gcs train-ids`.

Settings here belong to the computer, not to a game.

## System

What the Studio found: operating system, Python, whether the processing module is installed,
the ffmpeg it uses, the hardware video encoders (`hevc_videotoolbox` on a Mac, `hevc_nvenc` with
an NVIDIA card, …; without one, videos are encoded on the processor, slower), and with the
processing module the compute device (`mps` = Apple GPU, `cuda` = NVIDIA, `cpu`) and an estimate
of the detection time for a one-hour 4K game.

```bash
gcs doctor
```

## Our team on this computer

Name and abbreviation of our team for new games (default IBK Währing / IBKW). A single game can
override them, and set your team color, in [Game settings → Teams](settings.md#teams). The
[match record](tools/match-record.md) finds your side on Floorballflash by this name; when you
choose a side there by hand, that team's Floorballflash name is remembered here for the next games.

## Processing module

PyTorch, Ultralytics (player detector) and EasyOCR (number reading), 1–3 GB. Needed for the
steps marked *compute*: detection, jersey colors, scoreboard reading, crops and numbers,
identification, ball detection, second-camera detection, and training. Not needed for the
editors, game data and exports.

**GUI:** **Install** (later **Update**). The log shows in the job pane below.
**CLI:** `gcs install-compute`

On Windows and Linux the right PyTorch build for the graphics card is chosen automatically
(CUDA for NVIDIA, else CPU).

## Networks

| Network | Default file | Where it comes from |
|---|---|---|
| Player detector (YOLO) | `yolo11l.pt` | Downloaded automatically the first time detection runs |
| Identification network (our team) | `ids.pt` | Trained on our own games (below); a teammate can also send you the file |
| Ball detector | `ball.pt` | Trained on our own ball labels; choose the file you received |

The default files live in the `models` folder next to the app settings (see
[Installation](install.md#the-first-start)). **Choose…** uses a file elsewhere instead;
**Default** goes back to the file in the models folder.

```bash
gcs model                                   # what is used, and whether it is there
gcs model ids ~/Downloads/net_F.pt          # use this file
gcs model ball ~/Downloads/ball_net.pt
gcs model ids --default                     # back to models/ids.pt
```

Without the identification network the overnight run stops before *Identification network*;
without the ball detector the ball steps cannot run (switch **Ball data** off in the game
settings to skip them).

## Train the identification network

The identification network recognizes our players by their look and number. It has to learn
new players, and it gets better with every checked game.

**GUI:** tick the games to learn from (games whose overnight run made the crops; those whose
IDs were checked are ticked), optionally **Start from scratch (OSNet)**, **Train**. About 35
minutes on an Apple Silicon Mac, much longer without a GPU. When done, the new network is saved
as `ids_<date>.pt` in the models folder and used from then on.

**CLI:**

```bash
gcs train-ids game_a game_b 2026-12-19_wien           # from the current network
gcs train-ids game_a game_b --fresh --iters 3000       # from OSNet (downloads it once)
gcs train-ids game_a --dest ~/Desktop/ids_test.pt      # save elsewhere, keep using the old one
```

It learns every number in the lineups of the chosen games, so a new player needs to be in the
lineup of at least one checked game. After training, run *Identification network* and *Proposal
per track* again for games that are not checked yet (`gcs run <game> identify assign
review_clips`).

## Videos and caches on this computer

The media folder: merged camera files, the straightened game video, viewing copies, crops,
thumbnails, review clips. Big (a 4K game: 30–60 GB). Point it at an external disk with
**Choose…**; games already processed keep their files where they are.

## Version and quit

The Studio's version. **Quit the Studio** is shown when the Studio runs in a browser (Linux, or
`--browser`); in the app window, close the window.
