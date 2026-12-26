# Rink corners (you)

The four corners of the rink in the picture. The tracking uses them to ignore people outside
(benches, spectators) and as the starting point for the precise rink.

## GUI

**Tools → Rink corners → Open**

Set the rink size and where the camera stands first (**Game settings → [Rink and
play](../settings.md#rink-and-play)**): the page shows the order for that camera and the rink
size it uses.

Camera beside the rink: click the corners in this order (counter-clockwise, as seen from the
camera):

1. **back-left** (far side, left)
2. **front-left** (near side, left)
3. **front-right**
4. **back-right**

Camera behind a goal:

1. **near-left** (the left corner at the goal in front of the camera)
2. **far-left**
3. **far-right**
4. **near-right**

Changing the camera place or the rink size later: mark the corners again.

A corner outside the picture: click where it would be, at the edge. **Earlier / Later frame**
moves one minute when players cover a corner. **Start over** clears the clicks. **Save**.

Be generous rather than tight: the outline may include the boards. Exact positions come from
the [precise rink](precise-rink.md).

## CLI

No command (clicks in the picture).

## Files

`setup/rink.json`
