"""Heatmap cards (replaces heatmaps.py's plots with cards): teams (both teams, clock running, the
whole rink as the camera sees it, we attack left) and one card per player (field players and
goalies, clock running, on the rink)."""
from matplotlib.patches import Polygon

import numpy as np

from ..data import lineup as LU
from ..data.shifts import on_rink
from . import card as C
from .ball import full_rink, heat
from .card import S, number, text, width


def attack(ax, x_right, y, label):
    """'<label>' right-aligned at x_right with an arrow to the left before it (no arrow glyph in
    League Spartan)"""
    tw = width(label, 20, "SemiBold")
    text(ax, x_right, y, label, 20, "SemiBold", C.LIGHT, ha="right")
    x = x_right - tw - 64
    cy = y + 7
    ax.add_patch(Polygon([(x, cy), (x + 16, cy + 9), (x + 16, cy - 9)], closed=True, fc=C.LIGHT, ec="none", zorder=7))
    ax.plot([x + 12, x + 50], [cy, cy], color=C.LIGHT, lw=4, solid_capstyle="round", zorder=7)

TEXT = {"en": {"head": "HEATMAP", "teams": "teams", "player": "player", "attacks": "{team} attacks",
               "time": "{m} min on the rink"},
        "de": {"head": "HEATMAP", "teams": "Teams", "player": "Spieler:in", "attacks": "Angriff {team}",
               "time": "{m} min auf dem Feld"}}


def opp_field(opp, fps, D=None):
    """their field players (as heatmaps.py): everything inside their goal crease left out (their
    goalie has no identity), and their bench: the stretch of the front boards where positions
    within 1 m of the boards pile up (>= 2.5 x the median per meter, at least 20 s; the run
    around the peak, +1 m)"""
    from ..core.geometry import LARGE
    D = D or LARGE
    a0, ay0, a1, ay1 = D.area(True)
    crease = (opp.x_m.between(a0, a1) & opp.y_m.between(ay0, ay1)).to_numpy()
    nb = opp[(opp.y_m >= 0) & (opp.y_m < 1.0)]
    n_ = int(round(D.L))
    per_m = nb.groupby(nb.x_m.clip(0, n_).astype(int)).size().reindex(range(n_ + 1), fill_value=0) / fps
    bench = np.zeros(len(opp), bool)
    if per_m.max() > 0:
        thr = max(2.5 * per_m[per_m > 0].median(), 20.0)
        k = int(per_m.idxmax())
        if per_m[k] >= thr:
            a = b = k
            while a > 0 and per_m[a - 1] >= thr:
                a -= 1
            while b < n_ and per_m[b + 1] >= thr:
                b += 1
            bench = ((opp.y_m < 1.0) & opp.x_m.between(a - 2, b + 3)).to_numpy()
    return opp[~crease & ~bench]


def cards(D, lang, players=True):
    T = TEXT[lang]
    pl = D.players[D.players.game_s.notna()]
    if D.shifts is not None:
        own = pl[pl.team == "own"]
        own = own[on_rink(own, D.shifts)]
    else:
        own = pl[pl.team == "own"]
    opp = pl[pl.team == "opp"]
    gks = set(LU.goalies(D.lines)) if D.lines else set()
    opp = opp_field(opp, D.fps, D.D)

    def inside(d):
        return d[d.x_m.between(0, D.D.L) & d.y_m.between(0, D.D.W)]

    def draw_teams(ax):          # field players only: the goalies' spots would outshine the rest
        w = 760
        x0 = (S - w) / 2
        for y0, d, name, c, ours in ((470, inside(own[~own.player.isin(gks)]), D.us_short, "white", True),
                                     (40, inside(opp), D.them_short, C.PALE, False)):
            heat(ax, x0, y0, w, d)
            full_rink(ax, x0, y0, w, alpha=0.3)
            text(ax, x0, y0 + w / 2 + 18, name, 30, "Bold", c)
            # we attack left; they attack right
            if not ours:
                lab = T["attacks"].format(team=name)
                text(ax, x0 + w - 64, y0 + w / 2 + 18, lab, 20, "SemiBold", C.LIGHT, ha="right")
                ax_, cy = x0 + w, y0 + w / 2 + 25
                ax.add_patch(Polygon([(ax_, cy), (ax_ - 16, cy + 9), (ax_ - 16, cy - 9)], closed=True,
                                     fc=C.LIGHT, ec="none", zorder=7))
                ax.plot([ax_ - 50, ax_ - 12], [cy, cy], color=C.LIGHT, lw=4, solid_capstyle="round", zorder=7)
            else:
                attack(ax, x0 + w, y0 + w / 2 + 18, T["attacks"].format(team=name))
    yield "heat_teams", T["head"], T["teams"], None, draw_teams
    if not players:
        return
    nums = sorted(own.player.unique(), key=lambda n: int(n) if n.isdigit() else 999)
    for n in nums:
        d = inside(own[own.player == n])

        def draw_player(ax, d=d, n=n):
            w = 1000
            x0 = (S - w) / 2
            heat(ax, x0, 160, w, d)
            full_rink(ax, x0, 160, w, alpha=0.3)
            number(ax, x0 + 50, 740, n, r=50)
            text(ax, x0 + 120, 728, T["time"].format(m=round(len(d) / D.fps / 60)), 26, "SemiBold", C.PALE)
            attack(ax, x0 + w, 728, T["attacks"].format(team=D.us_short))
        yield f"heat_{n}", T["head"], f"#{n}", None, draw_player
