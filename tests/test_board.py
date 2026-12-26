"""Scoreboard digit layout: a lit spot at the edge of the area must not move the minutes /
seconds split (ibk_drh, auto-found area 27 px wider than the old one: clock read as 208:8)."""
import unittest

import numpy as np

from gcs.clock import board as B


def synthetic(stray):
    L = np.zeros((6, 340, 330), np.uint8)
    def box(x, y, w, h):
        L[:, y:y + h, x:x + w] = 120
    for x in (95, 165):                        # score 0 - 8
        box(x, 67, 35, 56)
    box(140, 92, 14, 6)                        # dash
    box(140, 150, 20, 36)                      # period
    for x in (46, 98, 170, 222):               # clock 28:88
        box(x, 214, 34, 54)
    box(150, 228, 8, 8)                        # colon
    box(150, 252, 8, 8)
    if stray:
        box(300, 230, 8, 12)                   # lit bit at the right edge, clock height
        box(305, 250, 6, 10)
    return L


class Layout(unittest.TestCase):
    def test_split_ignores_blobs_outside_the_digits(self):
        for stray in (False, True):
            lay = B.layout(synthetic(stray))
            self.assertEqual([c["x"] for c in lay["minutes"]], [46, 98], stray)
            self.assertEqual([c["x"] for c in lay["seconds"]], [170, 222], stray)
            self.assertEqual(len(lay["score_l"]), 1)
            self.assertEqual(len(lay["score_r"]), 1)


if __name__ == "__main__":
    unittest.main()
