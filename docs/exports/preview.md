# Tracking preview

A short video with every tracked person marked: our numbers (or the track ids), opponents as
triangles. To check the tracking and the labels at a glance, or to find a track id.

## GUI

**Media export → Tracking preview**

| Option | |
|---|---|
| From (s) and length (s) | where in the game video, e.g. 900 and 60 |
| Show track ids instead of numbers | for finding a track in Check player IDs / Label issues |

## CLI

```bash
gcs export-media <game> preview ~/Desktop/preview.mp4 range='[900,60]' ids=true
```
