"""Motion for overlay elements (scoreboard, powerplay block, lower thirds).

Every element is built from rectangles. In: each rectangle grows out of one edge (a critically
damped spring: fast start, soft landing, no overshoot), rectangles of one group follow each
other like a chain (the next starts when the previous is ~55 % out), groups start a little after
each other; the text of a rectangle fades in (and slides 6 px from the edge it grew from) once
the rectangle is nearly full. Out: text fades first, then the rectangles slide back into their
edge (ease-in), the last group first. A value change (a goal: the score box) retracts that one
rectangle into its edge, swaps the text and grows it back (swap()).

All times in seconds; nothing here depends on the frame rate.
"""
import math
from dataclasses import dataclass

GROW = 0.42          # s for one rectangle to grow (spring settles within it)
CHAIN = 0.55         # next rectangle of a group starts at this fraction of the previous one
STAGGER = 0.08       # s between groups
TEXT_AT = 0.75       # text starts fading in at this fraction of its rectangle's growth
TEXT_IN = 0.22       # s
SLIDE = 6.0          # px the text slides while fading in
OUT_TEXT = 0.14      # s text fade out
OUT_GROW = 0.28      # s rectangles retract
OUT_STAGGER = 0.05


SWAP_OUT = 0.24      # s a rectangle retracts before its value changes
SWAP_TEXT = 0.10     # s its old text fades first


def spring(u, omega=14.0):
    """0 -> 1, critically damped (no overshoot: the user found the bounce too strong);
    u in seconds since start"""
    if u <= 0:
        return 0.0
    x = omega * u
    return 1 - math.exp(-x) * (1 + x)


def ease_in(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * x


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


@dataclass
class Reveal:
    grow: float      # 0..~1.02 how far the rectangle is out of its edge
    text: float      # 0..1 text opacity
    slide: float     # px still to slide


def timing(groups, t, t_in, t_out=None):
    """groups: list of group sizes (rectangles per group). Returns [[Reveal per rectangle]] at
    time t for an element shown from t_in, hidden from t_out (None = stays)."""
    out = []
    n_g = len(groups)
    for gi, n in enumerate(groups):
        row = []
        for ri in range(n):
            start = t_in + gi * STAGGER + ri * CHAIN * GROW * 0.6
            u = t - start
            g = spring(u * 0.9) if u > 0 else 0.0
            tx = smooth((u - TEXT_AT * GROW) / TEXT_IN)
            if t_out is not None and t >= t_out:
                v = t - t_out - (n_g - 1 - gi) * OUT_STAGGER
                tx *= 1 - smooth(v / OUT_TEXT)
                w = v - OUT_TEXT * 0.6 - (n - 1 - ri) * 0.04
                g *= 1 - ease_in(w / OUT_GROW)
            row.append(Reveal(max(g, 0.0), tx, SLIDE * (1 - tx)))
        out.append(row)
    return out


def duration_in(groups):
    return (len(groups) - 1) * STAGGER + (max(groups) - 1) * CHAIN * GROW * 0.6 + TEXT_AT * GROW + TEXT_IN


def duration_out(groups):
    return (len(groups) - 1) * OUT_STAGGER + OUT_TEXT * 0.6 + (max(groups) - 1) * 0.04 + OUT_GROW


def swap(t, changes):
    """(grow factor, text factor) of a rectangle whose value changes at the times `changes`:
    text fades, the rectangle retracts into its edge (ease-in) until the change, then grows back
    (spring) and the new text fades in. (1, 1) away from any change."""
    g, tx = 1.0, 1.0
    for tc in changes:
        u = t - tc
        if -SWAP_OUT <= u < 0:
            v = u + SWAP_OUT
            g = min(g, 1 - ease_in(v / SWAP_OUT))
            tx = min(tx, 1 - smooth(v / SWAP_TEXT))
        elif 0 <= u < GROW + TEXT_IN + 0.3:
            g = min(g, spring(u * 0.9))
            tx = min(tx, smooth((u - TEXT_AT * GROW) / TEXT_IN))
    return g, tx
