# Prepare video

Turns the camera's files into the game video all other tools use.

| Step | What it does | Time (1 h game, 4K) |
|---|---|---|
| Merge camera files | Joins the files the camera split the recording into, without re-encoding. One file is used where it is (linked, not copied) | a few minutes (copying) |
| Straighten and crop the video | Removes the fisheye distortion with the camera's lens profile, crops, sets the frame rate, keeps the sound | about as long as the game |
| Viewing copy (1080p) | A light H.264 copy the editors play smoothly | 10–20 minutes |
| Black-free frame of the video | The largest 16:9 window without the black corners of the straightened picture (exports zoom to it) | seconds |

## GUI

**Tools → Prepare video**

1. **Choose camera files…**: select all files of the recording (on the SD card or copied to a
   disk). They are merged in the order of their names (shown in the list), which is the
   recording order for DJI cameras. GoPro numbers chapters as `GX01xxxx`, `GX02xxxx`, …: fine
   for one recording, but don't mix files of two recordings.
   Already have one merged or straightened video? **Use an existing game video…** links it
   instead.
2. **Camera**: the lens profile from the game settings; **Change** if it is not your camera.
3. **Game video** (usually leave as is):
   - *Frame rate*: as the camera, or 25 / 30 / 50 fps. 100 fps recordings are best turned
     into 25 or 50 (smaller files; slow motion uses the original).
   - *Zoom*: 1 = the whole straightened view; 1.05–1.15 cuts the black corners away
     (and a bit of the picture).
   - *Rotation*: degrees, to level a tilted camera.
4. **Run**.

## CLI

```bash
gcs files <game> /Volumes/SD/DCIM/DJI_001/*.MP4
gcs set <game> fps=25                     # optional; also undistort.zoom=1.05, undistort.rotate_deg=-0.8
gcs tool <game> prepare_video
gcs link <game> video /path/game_undistorted.mp4     # instead: an already straightened video
```

## Files

Media folder of this computer: `original.mp4` (merged), `game.mp4` (straightened, 4K HEVC),
`view.mp4` (1080p). Game folder: `setup/lens.json`, `setup/crop.json`.

## Tips

- Keep the camera originals: the slow-motion replays and the vertical video are cut from the
  original recording in its full frame rate.
- A wrong camera profile shows as bent boards and lines after straightening. Choose the right
  profile and run again.
- 4K HEVC video needs a hardware encoder to be fast (any Mac since 2017; NVIDIA on Windows).
