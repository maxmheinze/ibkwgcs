# Check player IDs (you)

The most important check: you confirm or correct who is in each track the computer was unsure
about. Shifts, distances and everything per player depend on it. About 1 hour per game.

## GUI

**Tools → Check player IDs → Open**

Left: a gallery of tracks (thumbnail, proposed label, length; ⚠ = the track may switch between
two players). Right: the selected track.

**Filter** (top right):

| | |
|---|---|
| Unsure (to look at) | Tracks proposed as `?`, `x`, or with a possible switch (default) |
| Unsure, not checked yet | The same without the ones you already decided |
| Our numbers below 90 % | Confident enough to be labeled, but worth a look |
| All ≥ 2 s | Every track of 2 seconds or more |
| `#17` … | All tracks currently labeled with this number |

**Per track:**

1. Click it in the gallery. Its clip plays in a loop (with the box marked). The proposal and the
   second choice are shown with their probabilities.
2. Type the number and **Enter**, or click a number button. Also: **00** opponent, **ref /
   other** (referee, spectator, nothing), **two players** (two people in one track: stays
   unlabeled), **?** (can't tell).
3. A track that changes from one player to another: play the clip to the moment of the change,
   **Split at the playhead**, then label each piece (click a piece to choose it, then the
   number). **Use the proposed split** takes the split the computer suggests (⚠ tracks). **One
   piece** undoes the splits.

Typing `0` means `00`. Tracks shorter than 2 s are not listed; they don't matter for the
statistics.

**Save** often. Then **Back** and **Apply** (*When done → Apply the ID check*): writes the labels
(your decisions, plus the confident proposals for tracks you did not look at).

You can come back any time, check more and **Apply** again. Fixes made in
[Label issues](label-issues.md) are kept when you apply again (it asks first, a backup is kept).

## CLI

The check itself needs the app window. Applying it:

```bash
gcs run <game> apply_review       # --overwrite after Label issues was done
```

## Files

`ids/review.json` (your decisions), `labels/labels.json`, `labels/labels_rows.npz`,
`labels/labels_auto.json` (labels taken from confident proposals).

## Tips

- Work through *Unsure, not checked yet* first, then the ⚠ tracks.
- Then look at the number filter for a few players: a wrong track among the right ones stands
  out in the thumbnails.
- Opponents and referees need no number; `00` / `ref` is enough.
