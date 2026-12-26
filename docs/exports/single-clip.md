# Single clip

One moment as its own video, 16:9 or 9:16 (e.g. a save, a combination, a clip for the coach).

## Clip editor (Edit → Single clips)

The same editor as the [highlight clips](highlights.md#clip-editor-edit--highlight-clips), with its
own list: **New clip here** at the moment, set start, end and an optional replay, **Save**. Clips
are numbered from 0 in the list order.

## GUI

**Media export → Single clip**

| Option | |
|---|---|
| Clip number (from 0) | which clip of the list |
| Format | *16:9*, *9:16* |
| Scoreboard | on / off |
| Replay sound | *Game sound continues*, *Slowed sound*, *Off* |

## CLI

```bash
gcs export-media <game> clip ~/Desktop/save.mp4 index=2 format=vertical
```

Options: `index`, `format` (`horizontal`/`vertical`), `scoreboard`, `replay_sound`, `slowmo`.
