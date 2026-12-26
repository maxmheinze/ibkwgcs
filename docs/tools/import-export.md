# Import and export a game folder

A game folder (without videos) can go to another computer, e.g. for a teammate to tag shots
or check IDs, and come back.

## Export

**GUI:** **Tools → Export game folder → Export…**: a `.zip` of the game folder without videos
and caches (usually 50–300 MB).

**CLI:** `gcs export <game> ~/Desktop/mygame.zip`

## Open on another computer

**GUI:** game menu → **Open game folder…** and choose the unpacked folder, or (CLI)
`gcs open mygame.zip ~/Floorball/mygame`. Then link or make the videos there: **Game settings →
Videos on this computer** (`gcs link`), or run *Prepare video* with the camera files.

## Import changes back

**GUI:** **Tools → Import new data** with the game open: choose the `.zip` or folder of the other
copy. Only files that are new or newer there are taken; your older versions go to the game
folder's `backup/`. The result lists what was taken, what was the same, and what was newer on
your side (kept).

**CLI:**

```bash
gcs import <game> theirs.zip --dry-run     # show what would happen
gcs import <game> theirs.zip
gcs import <game> theirs.zip --force shots/shots.json   # take this file even if yours is newer
```

Files are taken whole, not merged: two people editing the same file (e.g. both tagging shots)
at the same time can't be combined. Split the work by tool (one checks IDs, the other tags
shots), then import.
