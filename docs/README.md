# IBKW Game Center Studio: documentation

The Studio turns the recording of a floorball game from one fixed action camera into player
statistics (time played, shifts, distance, speed, shots, passes), a full-game video with a
virtual camera, highlight reels, share graphics and the upload file for the IBKW Game Center.

Every tool can be used in the app window (GUI) and from the terminal (command line). Each page
below has both.

## Start here

| Page | What it covers |
|---|---|
| [Installation and first start](install.md) | Mac, Windows, Linux; what the first start does; the processing module |
| [A new game, step by step](new-game.md) | The whole path from the camera files to the exports, in order |
| [The app window](app-window.md) | Game menu, Tools, Game settings, Media export, status symbols, jobs |
| [Game settings](settings.md) | Game, teams, rink and play, periods, camera, video files, second camera, export look |
| [This computer](this-computer.md) | Processing module, networks, training the identification network |
| [Command line](command-line.md) | How to call `gcs` with the installed app, and every command |

## Tools

In the app window: **Tools** in the top bar. Tools marked *(you)* open an editor where you do the
work. The others run steps on the computer.

| Group | Tool | |
|---|---|---|
| Video | [Prepare video](tools/prepare-video.md) | Merge the camera files, straighten, crop, viewing copy |
| Video | [Second camera](tools/second-camera.md) | Optional second camera: merge, sync, fit, straightened view |
| Video | [Second camera: rink markings](tools/second-camera-markings.md) *(you)* | Refine its position from the floor markings |
| Setup | [Match record](tools/match-record.md) | Roster, goals, penalties, result: from Floorballflash or entered by hand |
| Setup | [Lineup](tools/lineup.md) *(you)* | Lines and goalies |
| Setup | [Rink corners](tools/rink-corners.md) *(you)* | The four corners of the rink |
| Setup | [Play periods](tools/play-periods.md) *(you)* | Where each period starts and ends in the video |
| Setup | [Precise rink](tools/precise-rink.md) *(you)* | The rink fitted to the floor markings |
| Processing | [Overnight run](tools/overnight.md) | All automatic processing in one go |
| Processing | [Detection and tracking](tools/tracking.md) | Players found and followed |
| Processing | [Scoreboard reading](tools/scoreboard.md) | Game clock, score, period from the scoreboard |
| Processing | [Player identification](tools/identification.md) | Team colors, numbers, a proposal per track |
| Processing | [Ball detection](tools/ball.md) | The ball in every frame |
| Checks | [Check player IDs](tools/check-player-ids.md) *(you)* | Confirm or correct who is who |
| Checks | [Clock stops and goals](tools/clock-stops.md) *(you)* | What each clock stop was |
| Checks | [Label issues](tools/label-issues.md) *(you)* | Impossible situations found in the labels |
| Checks | [Shot tagging](tools/shot-tagging.md) *(you)* | Every shot: time, shooter, outcome |
| Data | [Game data](tools/game-data.md) | Positions, shifts, ball events, shot numbers, expected goals, momentum |
| Data | [Import and export a game folder](tools/import-export.md) | Move a game between computers |

## Media exports

In the app window: **Media export** in the top bar.

| Export | |
|---|---|
| [Full game video](exports/full-game.md) | The whole game, a virtual camera following the play, scoreboard |
| [Highlight reel](exports/highlights.md) | Goals (and your own clips) with slow-motion replays; includes the clip editor |
| [Full game with replays](exports/full-game-replays.md) | The full game with the replays shown over the live picture |
| [Vertical highlight video](exports/vertical.md) | 9:16 for phones, framed by hand in the vertical-framing editor |
| [Single clip](exports/single-clip.md) | One clip, 16:9 or 9:16 |
| [Share graphics](exports/share-graphics.md) | Cards per line, team cards, heatmaps, ball and shot cards |
| [Tables](exports/tables.md) | CSV tables: shifts, shots, ball |
| [Game Center file and site](exports/gamecenter.md) | The upload file for a Game Center with an edit server, or your own static Game Center site |
| [Tracking preview](exports/preview.md) | A short video with every tracked box, to check the tracking |

## Words used here

- **Game folder**: one folder per game with everything the Studio made for it (small files,
  shareable). The big videos live in a media folder on each computer and are *linked*.
- **Step**: one piece of work (e.g. *Tracking*). Tools group steps. Each step is
  **done**, **out of date** (an input changed after it ran), **ready**, **waiting** (an input
  is missing), **to do by you**, or **off** (not used for this game).
- **Track**: one person followed by the tracking from the moment they are seen until they are
  lost. A player has many tracks per game; *Check player IDs* gives each track a number.
- **Label**: what a track is: a jersey number, `00` (opponent), `rr` (referee, spectator or
  nothing), `x` (two players in one track), `?` (unknown).
