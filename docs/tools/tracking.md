# Detection and tracking

| Step | What it does |
|---|---|
| Player detection | Finds every person in every frame of the play periods (YOLO, on the GPU) |
| Jersey colors | Measures the shirt color of each detected person |
| Tracking | Joins the detections into tracks (one person followed over time), using position, motion and color; people outside the rink corners are left out |

Part of the [overnight run](overnight.md); this tool runs only these three steps (e.g. after
changing the rink corners or the play periods).

## GUI

**Tools → Detection and tracking → Run**

## CLI

```bash
gcs tool <game> tracking
gcs run <game> track              # only the tracking again (minutes; detection is kept)
```

## Files

`tracking/detections.csv.gz`, `tracking/colors.csv.gz`, `tracking/tracks.csv.gz`.

## Tips

- Detection is the slow part. It only reruns when the game video or the play periods change.
- After the IDs were checked, rerunning the tracking would replace that work: it asks first
  (GUI) or needs `--overwrite` (CLI). Check the tracking with a
  [tracking preview](../exports/preview.md) before checking the IDs.
- To see how well the tracking went, make a [tracking preview](../exports/preview.md) with track
  ids.
