# Second camera

Optional: a second fixed camera elsewhere in the hall (e.g. behind a goal or on the other side).
The full-game video can follow the play in its picture, and shots can be tagged on its
straightened view. The main camera is still needed: all tracking runs on it; the second camera
is placed into the same rink and time by the Studio.

| Step | What it does | Time |
|---|---|---|
| Merge second-camera files | Joins its clips | minutes |
| Sync by the sound | Finds where its recording sits on the game video's time line, per recording piece (also when it was stopped and started again) | minutes |
| People on sample frames | Detects the players on a few hundred frames of it | about 10 min |
| Lens, position and timing | Fits its lens and where it stands from where our tracked players were at those moments; a check picture per piece | minutes |
| Position from the rink markings *(you)* | [Second camera: rink markings](second-camera-markings.md) refines it | 10 min |
| Straightened view for shot tagging | A straightened 4K video of it on the game's time line | about 1.6 × the game |

Needs the main camera's tracks, labels, clock and players (after the checks and the game data).

## GUI

1. **Game settings → Second camera → Choose second-camera files…** (all clips, sorted by name).
2. **Tools → Second camera → Run**.
3. Look at the check pictures (in the game folder, `reports/alt_fit/`): the drawn rink should lie
   on the floor markings. If not, or to be sure: [Second camera: rink markings](second-camera-markings.md).
4. **Game settings → Second camera**:
   - *Color grade*: black point, gamma, saturation (default `0.10, 1.15, 1.2`) to match the
     main camera.
   - *Use it in the full-game video*: the [full game](../exports/full-game.md) export then uses
     it by default (each export can still choose).
   - *Tag shots on it*: [shot tagging](shot-tagging.md) opens on its straightened view.

Files from an older workflow (`alt_<g>.json`, `altcam_<g>.json`, `<date>_<g>_alt4k.mp4`) can be
chosen in the same settings section instead of running the steps.

## CLI

```bash
gcs second-camera <game> --files /Volumes/SD2/DCIM/*.MP4
gcs tool <game> altcam
gcs second-camera <game> --use yes --shots yes --grade 0.10,1.15,1.2
gcs second-camera <game>                       # shows whether it is complete
```

Older files: `--video merged.mp4 --sync alt_<g>.json --pose altcam_<g>.json --view <date>_<g>_alt4k.mp4`.

## Files

Game folder: `setup/alt_sync.json`, `setup/alt_pose.json`, `setup/altview.json`,
`tracking/alt_samples.csv`, `reports/alt_fit/`. Media folder: `alt.mp4`, `alt4k.mp4`.

## Tips

- Both cameras must record the game sound (sync needs it); start the second camera before the
  game.
- Parts of the game it did not record are left out of a full-game video from it (the log
  says which).
