# Second camera: rink markings (you)

The same editor as the [precise rink](precise-rink.md), on the second camera's (fisheye)
picture. It refines where the second camera stands and where it looks, from floor markings you
click.

## GUI

**Tools → Second camera: rink markings → Open** (after the Second camera steps)

- **Piece 1, 2, …**: one per recording piece of the second camera (it was stopped and
  started); each has its own position. Do each.
- Click the markings as in the precise rink: the red ring is where the fit expects the point;
  click the real spot (magnifier for 4× finer). **Skip** points it can't see.
- **Refine the lens too**: also adjusts the lens profile (only with many well-spread points,
  15+).
- **Earlier / Later frame**: 30 s.
- **Save** shows the camera position in meters and how far it moved.

Keys: arrows nudge (Shift: 5 px), **n** / **b** next / back, **x** remove, **g** grid.

After saving, run *Straightened view for shot tagging* again if you use it (Tools → Second
camera shows it as out of date).

## CLI

No command (clicks in the picture).

## Files

`setup/alt_pose.json`
