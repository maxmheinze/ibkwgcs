# Precise rink (you)

Fits the rink to the floor markings, so that positions, distances, speeds, heatmaps, the
tactics board and the virtual camera are accurate (within about 10–20 cm). Without it the rink
corners are used, which can be off by a meter or more.

## GUI

**Tools → Precise rink → Open** (needs the rink corners)

The picture shows the current fit as cyan lines. On the right: the marking to click now (e.g.
*center spot*, *left goal area, center-side corner, front side*) and where it is on the rink. The
markings follow the rink size in the game settings; with the camera behind a goal they are named
by *near goal* / *far goal* and *bench side* / *far side*.

1. The **red ring** is where the fit expects the point. Click the real spot on the floor
   marking.
2. For a finer click, point the mouse at the spot and click in the **magnifier** (4× finer).
3. The next point comes up by itself. **Skip** points you can't see (covered, outside the
   picture), **Back** to redo one.
4. After about 8 well-spread points the cyan lines lie on the floor markings. The mean and max
   error are shown; the worst points are listed: click one to go there and click again.
5. **Save**. It tells how far positions moved compared with before.

Keys: **arrows** nudge the current point by 1 px (**Shift**: 5 px), **n** / **b** next / back,
**x** remove the point, **g** show a 5 m grid.

**Earlier / Later frame**: one minute, for a moment when the markings are not covered.

## CLI

No command (clicks in the picture).

## Files

`setup/rink_precise.json`

## Tips

- Spread the points: both goal areas, the center, near and far boards. Points only near the
  camera make the far side wrong.
- An error above 40 cm on one point is usually a misclick.
