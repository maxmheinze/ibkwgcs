# Vertical highlight video

The goals as a 9:16 video for phones (Instagram, TikTok, WhatsApp status): framed by hand,
slow motion, the scoreboard near the top, the scorer's name and number at the bottom. 1080×1920.

## Vertical framing editor (Edit → Vertical framing)

Opens in the whole window. Left the goals; choose one. The picture shows the game video with
the vertical frame; the timeline below has the clip (bar ends: drag) and the slow-motion part.

| Key | |
|---|---|
| Space | play / pause |
| ← → | 1 s (Shift: 0.2 s) |
| , . | one frame |
| Home | to the clip start |
| G | to the goal |
| [ / ] | move the window 5 s earlier / later |
| + − | playback speed |
| I / O | clip start / end here |
| 1 / 2 | slow motion from / to here; 0: no slow motion |
| K | keyframe here (the frame's position and size at this moment) |
| X / Del | delete the keyframe here |
| ↑ ↓ | previous / next keyframe |
| P | keyframe here with the size of the previous one |
| R | suggest keyframes (the automatic camera) |
| S / L | scoreboard / lower third on or off for this goal |
| Enter | this goal in / out of the video |
| N / B | next / previous goal |
| H | hide / show the key list |

Drag the frame to move it, drag a corner or use the mouse wheel to resize: each sets a keyframe.
Between keyframes the frame glides. A good start: **R** (suggest), then fix the moments where the
ball leaves the frame. Saved at once. Goals without keyframes use the automatic camera.

With a second camera set up, the framing is done on its picture.

## GUI

**Media export → Vertical highlight video**

| Option | |
|---|---|
| Goal scorer name + number | the lower third |
| Scoreboard during replays | off: hidden during the slow motion |
| Name + number appears | *whole clip*, *2 s after the goal*, *at the replay* |
| Replay sound | *Slowed sound*, *Game sound continues*, *Off* |
| Between clips | *Flash*, *Cut* |

## CLI

```bash
gcs export-media <game> portrait ~/Desktop/goals_vertical.mp4
```

Options: `scorer`, `replay_scoreboard`, `lower_third_at` (`whole`/`goal`/`replay`),
`replay_sound`, `transition`, `slowmo`. Framing needs the app window (`edit/portrait.json`).
