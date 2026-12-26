# Changelog

Newest first. Install or update: download the installer for your system from the
[releases page](https://github.com/maxmheinze/ibkwgcs/releases) and install it over the old version
(Mac: drag the app to Applications and replace it). Your games and settings stay. Videos made
earlier are not changed: export again to get a new behavior.

## 0.7.0 (2026-12-27)

**For clubs starting from zero**

- **Ball detector for your hall**: the default ball detector is downloaded the first time Ball detection runs (like the player detector). This computer › Networks › **Improve the ball detector for your hall**: label the ball in short pieces of your games in a new labeling window (pieces spread over the game and around shots, or where the current detector struggles), then **Train** (20 minutes from the current detector, or **Start from scratch**, 40 minutes). The new detector is compared with the current one on labeled frames it never saw and is only used when you press **Use this network**. Labels are saved in the game folder and travel with an exported game. CLI: `gcs train-ball`. The quality report points here when few frames have a ball.
- **All network training is now in This computer › Networks.** Tools › Player identification only shows hints with a link there (a lineup number the network doesn't know, no network yet).
- **No identification network yet**: the overnight run no longer stops. Proposals then come from clear jersey-number readings and the automatic labels (opponents, referees, goalies); Check player IDs works like labeling by hand. Train the first network from the checked game afterwards.
- **No scoreboard in the picture**: new choice in Tools › Scoreboard. The clock runs through each period; mark the stops in Clock stops and goals (S / R keys, goals and penalties of the match record as jump targets).
- **Game Center site** (Media export): your own static Game Center for any web space (GitHub Pages, a club website). Neutral design, your team's name and color, no login or edit server. Export each game into the same folder; see the docs.
- **Game Center id** from the game settings' abbreviations and date, e.g. `ibkw_drl_20261219`, so a return game doesn't replace the first one. Game settings › Game shows the id that will be used. Existing games keep their id when it is set in the game settings.
- The "Game Center · stats powered by" line and the club logo on game cards only for the team the app was made for.
- Docs: what computer you need (Installation), your club's first game (Processing a new game).

## 0.6.2 (2026-12-26)

- **Games whose ball data comes from the second camera** (the October 2026 games, made with the old pipeline): the ball steps are now off for them, with the reason shown. They work on the main camera only and replaced the good ball data with an almost empty result. New game setting `ball_camera` (`main` / `alt`); the legacy import sets it by itself. Game settings › Game shows a note for such a game.
- Legacy import: games without an old Game Center export (e.g. the two halves of a game) get their frame rate from the video, so their clock works.
- `gcs status` no longer stops with an error while a step is running.

## 0.6.1 (2026-12-26)

- The Floorballflash tool is now called **Match record** (Tools › Match record). In 0.6.0 it was renamed to "Game data", the same name as the statistics tool, so the Tools menu had two "Game data" entries.
- Documentation brought up to date for 0.6.0: rink and play settings, the match record by hand, choosing your side, rink corners with the camera behind a goal, lineup slots per mode.
- First public version of the source code (AGPL-3.0).

## 0.6.0 

Nothing changes for games on a large field with 5 + goalie and the camera at the side: all numbers, graphics and the Game Center upload are the same as in 0.5.7.

**Ready for other teams**

- **Game data without Floorballflash**: Tools › Game data › **Enter the game data by hand**. You enter both teams (name, abbreviation, color, home / away), date, time, venue, competition, periods and minutes, final score, goals (period, time, team, scorer, assist, penalty shot, empty net), penalties and both rosters (one line per player: `9 Alex Muster`, `1 Sam Beispiel G`). Scoreboard, scorers, power plays, rosters, lower thirds, Game Center and graphics use it like the Floorballflash data. Saving also fills the game settings (teams, date, score, periods).
- **Which team is yours on Floorballflash**: if neither team has your team's name, the fetch now asks for your side (home / away) instead of stopping. The choice is saved for the game, and the team name is remembered for the next games on this computer. You can change the side later on the Game data page.
- **Game settings › Rink and play** (new section):
  - **Rink**: large field 40 × 20 m, small field 24 × 14 m, or your own length, width, goal line and goal area size. Rink corners, precise rink, positions, distances, speeds, shot positions, heatmaps, tactics board and virtual camera all use it. Set it before marking the rink corners.
  - **Mode of play**: 5 + goalie, **4 on 4 without goalies** (small goals), **3 + goalie**. Players on the floor, the rink count check, ID limits, lineup slots, shifts and power play strengths (e.g. 4v3, 3v2) follow it. Without goalies there are no saves, no save % and no expected goals or momentum (these steps show as off).
  - **Main camera behind a goal**: the corners are clicked as near-left, far-left, far-right, near-right, and you set on which side of the camera the benches are. The near goal / far goal replaces left / right goal in the period settings and in the calibration labels.
- Settings › Teams: **your team's color** (used for the graphics and videos in the "team" look; text on light colors turns dark).

**Other**

- macOS: one **View** menu in the menu bar. "Open this page in the browser" and "Reload" now sit in the system's View menu, after Enter Full Screen.
- **Back to the Studio** no longer shows an empty page for 1–2 s: the last state appears at once and is then refreshed. The Studio also prepares the state right after starting.
- Clip editor and shot tagging: the goal the play heads towards now follows the side your team defends in each period (before, the clip focus and shot suggestions assumed fixed sides).
- Lineup editor: goalies from the roster are marked (G) again.
- Match record editor: the team choice shows your team's abbreviation instead of a fixed "IBKW".

**Limits for now**

- The Game Center web page itself still draws a 40 × 20 m rink. The upload already carries the rink size and the mode of play when they differ from the default, so the page can follow in its next update.
- Graphics (cards, heatmaps, shot and pass maps) draw any rink size into the usual rink layout, scaled. Distances and speeds stay in true meters.
- The camera behind a goal is not tested on real footage yet. Please send a short test recording first.
- The expected goals model was fitted on large-field 5 + goalie games. For 3 + goalie on a small rink it uses that rink's distances and angles, but its numbers are rough.

## 0.5.7 

- **Scoreboard during the replay runs on** as it would in the full game video, instead of keeping the values of the clip's last frame. If a clip ends 0.5 s before the goal's clock stop, the clock stops and the score changes (with its animation) 0.5 s into the replay. A score change inside the clip works as in 0.5.6 (at the clock stop).
- Clip editor: clicking a clip in the list (or ↑ / ↓) now jumps to it and fits the timeline. Before, coming from a clip with more overlays (e.g. a name / text) than the chosen one stopped the editor before it moved, so the timeline stayed on the previous clip.

## 0.5.6 

- **Score update timing**: in highlight reels and single clips the score changes exactly at the goal's clock stop (was 2 s after it). Before, it often came after the clip had ended, so a clip showed the old score and the replay kept it. In the full game video (and the full game with replays) the score changes 1 s after the clock stop (was 2 s). The powerplay ends early with a powerplay goal at the same moment.
- **Player marker size** (Tactics overlays › Players): **Marker size** Regular (as before, the default) or **Large** (the triangle and number about a third bigger). Markers still shrink with distance, never below 80 %.
- **Labels off by default**: new clips get Labels › **None** (no REPLAY / ZEITLUPE / FREEZE). German and English only when you choose them. Saved clips keep their setting.
- **Single clip export**: choosing another clip in the dropdown now puts that clip's name into the output file name (same folder), so an export no longer overwrites the previous clip's file. Same for the low data mode's data file.
- Clip editor: clicking a checkbox or option in the right pane no longer makes the pane jump to the top.
- Clip editor: switching from Camera 2 to the main camera no longer leaves "Making the picture of Camera 2 …" over the picture.
- Clip editor: choosing a clip (list, ↑ / ↓, opening the editor) fits the timeline to the clip reliably.
- Clip editor: **Remove** (the clip) is marked red.
- League Spartan everywhere: the clip editor and the other tool pages (clock, color, label issues) used Inter, including the timeline text.
- Buttons and option chips no longer wrap their text onto two lines and overflow (e.g. "As set for the game" under Full game video, and the top bar in mid-size windows). Checked on every screen from 700 to 1400 px wide.

## 0.5.5 

- **Scoreboard slide-in / slide-out per clip** (This clip, under Scoreboard): **Slides in at the start** and **Slides out at the end**, both on by default. Switched off, the scoreboard is there from the first frame / until the last one, as if the clip was cut from the full game video. The powerplay bar follows the same setting.
- In a highlight reel the scoreboard stays on across clips, as before: the settings apply at the start and end of the reel, and next to clips (or replays) without a scoreboard.

## 0.5.4 

- **Scoreboard during the replay is a clip setting now**: This clip › Scoreboard, and below it **Also during the replay** (on by default; only available when the clip has a replay and its scoreboard is on). The export option "Scoreboard during replays" is gone.
- When the scoreboard is hidden during a replay, the REPLAY label moves up to where the scoreboard would be (9:16, 1:1, 4:5).

## 0.5.3 

### Clip editor
- **Name / text on the timeline** (+ Name / text, under the timeline): a lower third with its own row and time, like the tactics overlays.
  - Choose a player (number box + name from the roster) or **Other text…**: one wider box without a number. Long texts get smaller, then are cut with "…", so they never run out of the picture.
  - **Also during the replay** keeps it on through the replay.
  - Clips of goals start with the scorer, from 1 s after the goal. Your earlier clips were converted the same way.
- **Labels: German, English or None** per clip (None: no REPLAY / slow motion / freeze labels at all).
- **Sound per replay**: the game sound continues, slowed sound, or no sound. Click the replay bar, or This clip › Sound. Slow-motion stretches inside a clip: slowed sound or no sound (click the stretch).
- **Scoreboard per clip** (This clip). Scoreboard, name and sound are no longer export options; Media export keeps format, transition and "Scoreboard during replays".
- Fixed: after adding or moving a keyframe, the dashed frame showed the old path until the clip was played again. It now follows at once; the first keyframe of a format no longer waits ~2 s.

### Exports
- In 9:16, 1:1 and 4:5 the scoreboard is centered at the top and the labels sit centered below it. 16:9 is unchanged (scoreboard top left, labels top right).

## 0.5.2 

- **Clip editor, less work for the computer:**
  - The picture of an extra camera (e.g. Camera 2) is now decoded on the graphics chip: about 12 s instead of about 65 s per clip, and the fan stays quiet.
  - The automatic camera's outline is worked out faster (about 4 s instead of about 8 s) and only once per clip and format; choosing a clip again is instant.
- The Framing box says when a format is framed on an extra camera. Clips whose vertical keyframes you set on Camera 2 in the old vertical editor keep that camera for 9:16.

## 0.5.1 

- The fourth format is now **4:5 (1080×1350, Instagram feed portrait)** instead of 5:4 landscape: in the clip editor's format tabs, in the Format option of Highlight reel and Single clip, and in the low data mode.
- 4:5 uses the normal scoreboard (top left, as 1:1) and an automatic camera that shows as much height as 16:9.
- Keyframes set for 5:4 in 0.5.0 are dropped.

## 0.5.0 

### One clip editor for everything
Media export › Highlight reel or Single clip › **Edit** opens the new clip editor. It replaces the three editors of 0.4.0: highlight clips, vertical framing and tactics clips.
- **One clip list** for the highlight reel (any format), single clips in any format, clips with tactics overlays and the replays of the full game. The first time it is built from your earlier highlight clips, vertical framing and tactics clips. Nothing is written until you save, and the old files stay.
- **Same clip, every format.** The extent, the replay, slow motion, freeze frames and overlays are set once. Only the framing is set per format: tabs **16:9 / 9:16 / 1:1 / 5:4**, and a dot marks the formats you have framed. Example: set up goal 1 for the landscape reel, switch to 9:16 and add only the keyframes, then to 1:1 and do the same.
- **Framing per format:**
  - **Automatic camera**: follows the play.
  - **Whole rink**: 16:9 only.
  - **Keyframes**: drag or resize the frame on the picture. One keyframe is a fixed camera; the old "fixed view" of the tactics clips became exactly that.
  - **Start from …** copies the keyframes of another format.
  - **Suggest (R)** proposes keyframes.
  - **Check a frame** renders one frame exactly as the export will.
  - A live preview of the format sits under the mode.
  - Each format can be framed on any camera.
- **Both kinds of slow motion in every clip:**
  - the **replay** after the clip, at a speed you choose; its sound (continuing, slowed, off) is an export option;
  - **slow motion inside the running clip** (S at start and end, or drag in its row), with slowed sound;
  - **freeze frames** (F).
- **Tactics overlays** in any clip: players, lines, areas, the ball tail. The tactics board can be an inset or shown alone. **Duplicate** a clip to have goal 1 plain and goal 1 with overlays.
- Moving a clip on the timeline moves everything in it: replay, slow motion, freezes, overlays and keyframes.

### Media export
- **Highlight reel** and **Single clip** have a **Format** option: 16:9 (1920×1080), 9:16 (1080×1920), 1:1 (1080×1080), 5:4 (1350×1080).
  - In formats without keyframes the automatic camera is used.
  - A clip with tactics overlays is exported with them.
- "Vertical highlight video" and "Tactics clip" are gone from the list: both are now a format or a clip of the one list.
- "Name + number appears" and "Replay sound" default to **As usual for the format**: the whole clip and slowed sound in 9:16, otherwise 1 s after the goal and continuing sound.

### Low data mode: the low copy
- New step **Low copy** (Tools › Video › Prepare video, made right after the viewing copy), about **150 MB** in the game folder (`low/`).
  - **The strip**: the rink at 12.5 frames per second in 1440p quality, AV1. It covers everything from just below the front boards up to 3 m above the end boards; outside the rink it is masked.
  - **The still**: one picture of the whole camera view, for the proportions around the strip.
- The low data mode uses the clip editor on the low copy: **everything works there, including the framing of every format**. The YouTube video is only a fallback for game folders without a low copy, and it can't be used for framing.
- Browsers that play AV1 use the strip directly. Otherwise the Studio makes a play copy once in the media cache (about 300 MB, a few minutes).
- **Save the data file** stores the format and the options. Data files of 0.4.0 still render.

### Help
New page **Clips** (the editor). The Videos and Low data mode pages are rewritten.

## 0.4.0 

### New: Low data mode (tab between Media export and Help)
For setting up clips on a computer **without the game's videos**: the game folder (the shared zip) and internet are enough.
- **Highlight reel**, **Single clip**, **Tactics clip** › **Edit on YouTube**: the same editors as in Media export, playing the full-game video from YouTube (Game settings › Game › YouTube link). The timeline is in game time. Dark parts are not in the YouTube video (breaks).
- **Save the data file**: one small JSON file per clip, or one for the whole highlight reel, with the export options.
- **Render from files** (for the person with the videos): choose any number of data files (any kind, any game) and a folder, then **Render**. Each file shows whether this computer has its game and videos.
- The vertical highlight video has no low data version yet.

### Media export
- The list has two groups: **Videos** and **Data and graphics**.
- **Highlight clips: one list** for the highlight reel and the single clips (before, these were two separate lists). Each clip has a checkbox for "in the highlight reel". Single clip exports any clip of the list. Single clips from earlier versions join the list once, as not in the reel.
- **New highlight clip editor**, a full window like the tactics editor:
  - clickable clip list;
  - whole-game timeline: drag a clip's ends or the whole bar, drag over empty space for a new clip, replay row for the slow-motion part;
  - keys: I / O for start / end, 1 / 2 for the replay from / to, 0 for no replay;
  - per clip: a name, the speed, and the camera of the clip and of its replay.
- **Vertical highlight video**:
  - **Framing on** (top) switches between the main camera and the extra cameras (before, it always used the second camera when one was set up). Keyframes are kept per camera, so switching back brings them back.
  - The editor now looks like the other editors.
- The save field suggests a file name (date, opponent, export, clip name) in the folder you exported to last.
- The Edit row says what is set up ("10 highlight clips, 9 of them in the reel") instead of file paths.
- Color › Back returns to where you opened it. The tactics editor has "Discard changes".
- On a computer without the videos, Media export points to the low data mode.

### Extra cameras
- "Second camera" is now **Extra cameras** everywhere (Game settings, Tools, Help). New cameras are named Camera 2, Camera 3, … by default.
- Fixed: a clip set to the third or a later camera was rendered from the main camera.

### Under the hood
- The video sizes and frame rates are kept in the game folder (setup/media_info.json, written when the game is exported), so a computer without the videos can still work with the game's data.
- Command line: `gcs render-files <file> ... --out <folder>`.

## 0.3.2 

### Tactics clips
- The editor shows **who is on the rink** at the playhead (from the shifts), next to the clip time.
- **Scoreboard**: optional, the same as in the full game video (score, clock, powerplay), top left.
- **Tactics board position** for "Video + tactics board": top, or a corner (e.g. bottom left / bottom right).
- Media export › Tactics clip: the clip is chosen **from a list of the saved clips**. Output, board position and scoreboard can be changed per export. Single clip export: also a list.

### Videos
- **Powerplay countdown** starts at 2:00 when play resumes. It started at 2:02: the countdown was counted from Floorballflash's penalty time (whole seconds, 14:53) instead of the moment the scoreboard stopped (14:51.5).
- People at the **bench** are no longer drawn. Their feet are in front of the boards, and tactics clips and the Game Center's board used to show them on the rink's edge.

### Label issues
- If you give a track a new number but the issue covers only part of it, the window offers to **split**: press F at the moment the other player takes over (or "split at the issue start"). The old number stays before that moment.

### App
- **American English** throughout (color, center, gray, labeled, …).
- **Color and white balance** is easier to find: Media export › any video export › Adjust…, Game settings › Camera, and Game settings › Export look and color.
- The tool list on the left **scrolls on its own**, independent of the page on the right.
- Help: new page **System requirements** (no Python install needed). Updated: Tactics clips, Label issues, Color.


## 0.3.1 

### Tactics clip editor
- The live previews are gone ("Camera view", "With overlays"). What's left:
  - **Game video**: the whole game video.
  - **Full-game camera video**: the exported full game video at the same moment. The Studio links it after a full-game export. To link an older file, use "Choose the full-game video file…".
- **Timeline over the whole game**: scroll sideways. ⌘ + scroll or − / + zooms; "Fit the clip" zooms back to the clip.
- **First row = the clip**: drag over the part you want, or click its start and then its end. Esc cancels after the first click.
- **Overlays work like slow motion**: each one has its own time and its own row, and you can add as many as you like. Add one with "+ Players / + Lines / + Area / + Ball tail" under the timeline. Click a row to set what that overlay shows:
  - Players: which of ours, opponents, circles, triangles.
  - Lines: pairs, distances.
  - Area: 3–5 players.
  - Ball tail: length.
- Overlays fade in and out at their ends.
- Clips saved with 0.3.0 are converted when you open them.

### Help
- New: **Sharing videos and data with others**: what to send to someone who only exports.
- New: **Getting a shared game ready**: the receiving side, from the zip and video files to the exports.
- The Tactics clips page now describes the new editor.

## 0.3.0 

- Clock tool, label issues reviewer (now a full-window page instead of an OpenCV window), tactics clip editor with a big preview, a timeline and a rink map of the visible part.
- Color correction per camera (main and every extra camera), side by side with the main camera.
- Help tab with step-by-step instructions for every tool and export.
- Replays and goal clips start from the tagged shot moment, not the clock stop.
- Rink corners can be dragged; color groups are named before the overnight run.
- Scoreboard reading: red LED boards, every board candidate tried, a warning when a period is more than 15 s off its length.
- Identification: a warning for lineup numbers the network doesn't know, and "Train from number readings"; a track in our colors is never proposed as a referee / spectator.
- Shot position by hand on a rink map in the shot card.
- Rink count after Apply (own players on the rink vs. the expected number from penalties).
- Training balances games inside each player.
- Several extra cameras per game; clip and replay camera per clip.

## 0.2.0 

- Shifts: stoppage-only stints dropped, top speed within one track, bench rule, plus / minus at the goal moment; shifts timeline export.
- Identification: automatic low-confidence labels with the line rule, unsure filter and counter, bench filter, second choices from the lineup.
- Match record editor (goals, assists, penalties); edits survive a new fetch from Floorballflash.
- Color correction page; the fixed-camera picture is leveled from the precise rink.
- Tactics clips: editor and export.
- Second camera: camera model and start lens read from the file, a lens fit led by your clicks; camera per clip and per replay.
- Sync check between the camera original and the game video.

## 0.1.0 

First version: the whole pipeline from the camera files to the exports in one app, with its own window and a command line.
