"""Shot cards (port of shot_cards.py): teams (attempts, on goal, %, goals, goals per shot on
goal), shot map (both teams on half rinks, the attacked goal at the bottom), top shooters, our
goalie (saves, save %, slot / outside; one card per goalie with shots faced). Positions turned
so that we attack x = 0 (GameData). On goal = saved + goal.
"""
import matplotlib
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
from matplotlib.path import Path

from ..data import lineup as LU
from . import card as C
from .card import number, text, width

C.MODULES.append(__import__(__name__, fromlist=["_"]))
SLOT = [(7.5, 2.85), (12.5, 2.85), (15.0, 11.0), (5.0, 11.0)]
CARDS = ["teams", "map", "shooters", "goalie"]
TEXT = {
    "en": {"head": "SHOTS", "teams": "teams", "map": "shot map", "shooters": "top shooters",
           "goalie": "goalie", "att": "shot attempts", "on": "shots on goal", "onp": "% shots on goal",
           "goals": "goals", "conv": "goals per shot on goal", "conv_s": "goals / shots on goal",
           "goal": "goals", "saved": "saved", "blocked": "blocked", "wide": "wide",
           "widep": "wide / post", "shots_of": "{team} shots", "saves": "saves",
           "svp": "save %", "of_on": "of {n} shots on goal", "ga": "goals against",
           "slot": "slot", "outside": "outside", "sv_of": "{s} of {n} saved",
           "attempts_s": "attempts", "pct": "{v}%", "dec": ".",
           "one": {"goal": "goal", "saves": "save", "ga": "goal against"}},
    "de": {"head": "SCHÜSSE", "teams": "Teams", "map": "Schusskarte",
           "shooters": "Meiste Schüsse", "goalie": "Goalie", "att": "Schussversuche",
           "on": "Torschüsse", "onp": "% Torschüsse", "goals": "Tore",
           "conv": "Tore pro Torschuss", "conv_s": "Tore / Torschüsse",
           "goal": "Tore", "saved": "gehalten", "blocked": "geblockt", "wide": "daneben",
           "widep": "daneben / Stange", "shots_of": "Schüsse {team}", "saves": "Saves",
           "svp": "Fangquote", "of_on": "von {n} Torschüssen", "ga": "Gegentore",
           "slot": "Slot", "outside": "außerhalb", "sv_of": "{s} von {n} gehalten",
           "attempts_s": "Versuche", "pct": "{v} %", "dec": ",",
           "one": {"goal": "Tor", "saves": "Save", "ga": "Gegentor"}},
}

def word(T, key, n):
    """singular for 1"""
    return T["one"].get(key, T[key]) if n == 1 else T[key]


def pct(a, b, T, digits=0):
    if not b:
        return "–"
    v = f"{100 * a / b:.{digits}f}".replace(".", T["dec"])
    return T["pct"].format(v=v)


# ---------- a half rink (20 x 20 m), the attacked goal at the bottom
def half_rink(ax, x0, y0, w, alpha=0.32):
    m = w / 20.0
    P = lambda u, v: (x0 + u * m, y0 + v * m)   # noqa: E731
    st = dict(color=LIGHT, lw=1.6, alpha=alpha, zorder=2, solid_capstyle="round")
    ax.add_patch(FancyBboxPatch((x0, y0), w, w, boxstyle=f"round,pad=0,rounding_size={1.0 * m}",
                                fc=matplotlib.colors.to_rgba(TILE_BG, 0.9), ec="none", zorder=1))
    r = 1.0 * m
    t = np.linspace(np.pi, 1.5 * np.pi, 20)
    left = np.c_[x0 + r + r * np.cos(t), y0 + r + r * np.sin(t)]
    t = np.linspace(1.5 * np.pi, 2 * np.pi, 20)
    right = np.c_[x0 + w - r + r * np.cos(t), y0 + r + r * np.sin(t)]
    pts = np.r_[[[x0, y0 + w]], left, right, [[x0 + w, y0 + w]]]
    ax.plot(pts[:, 0], pts[:, 1], **st)
    ax.plot([x0, x0 + w], [y0 + w] * 2, ls=(0, (6, 6)), **st)          # center line
    kw = dict(fill=False, ec=LIGHT, lw=1.6, alpha=alpha, zorder=2)
    from .card import half_marks
    hm = half_marks()
    for key, extra in (("area", kw), ("crease", kw),
                       ("goal", dict(fc=LIGHT, ec="none", alpha=alpha + 0.1, zorder=2))):   # goal area, goalkeeper area, goal
        u0, v0, u1, v1 = hm[key]
        ax.add_patch(Rectangle(P(u0, v0), (u1 - u0) * m, (v1 - v0) * m, **extra))
    for u, v in hm["dots"]:
        ax.add_patch(Circle(P(u, v), 3.5, color=LIGHT, alpha=alpha + 0.1, zorder=2))
    return P


def to_half(d, team):
    """rink meters -> (across, from the attacked end) with that goal at the bottom.
    We attack x = 0, they attack x = 40; y 0 = front boards (camera side)."""
    from .card import lg
    x, y = lg(d.x_m.to_numpy(), d.y_m.to_numpy())       # other rink sizes: scaled to the 40 x 20 layout
    if team == "own":
        return 20 - y, x
    return y, 40 - x


def shot_marker(ax, x, y, outcome, s=1.0, z=6):
    c = COL["wide" if outcome == "post" else outcome]
    if outcome == "goal":
        ax.scatter([x], [y], marker="*", s=420 * s, c=c, edgecolors=BG_BOT, linewidths=1.0, zorder=z + 1)
    elif outcome == "saved":
        ax.scatter([x], [y], marker="o", s=130 * s, c=c, edgecolors=BG_BOT, linewidths=0.8, zorder=z)
    elif outcome == "blocked":
        ax.scatter([x], [y], marker="o", s=110 * s, c=c, edgecolors=BG_BOT, linewidths=0.8, zorder=z)
    else:
        ax.scatter([x], [y], marker="o", s=120 * s, facecolors="none", edgecolors=c,
                   linewidths=2.2, zorder=z)


def in_slot(u, v):
    return Path(SLOT).contains_points(np.c_[u, v]) if len(u) else np.zeros(0, bool)


# ---------- the cards
def stats(d):
    n = len(d)
    on = int(d.outcome.isin(["saved", "goal"]).sum())
    g = int((d.outcome == "goal").sum())
    return n, on, g


def draw_teams(ax, own, opp, us_, them, T):
    cols = {"own": (300, us_, "white", LIGHT), "opp": (780, them, PALE, THEM)}
    for k, (x, name, tc, bc) in cols.items():
        text(ax, x, 850, name, 44, "Bold", tc if k == "opp" else "white", ha="center")
        ax.plot([x - 70, x + 70], [835, 835], color=bc, lw=4, solid_capstyle="round", zorder=5)
    so, sp = stats(own), stats(opp)
    rows = [(T["att"], so[0], sp[0], None), (T["on"], so[1], sp[1], None),
            (T["onp"], so[1] / so[0] if so[0] else 0, sp[1] / sp[0] if sp[0] else 0, (so, sp, 1, 0)),
            (T["goals"], so[2], sp[2], None),
            (T["conv"], so[2] / so[1] if so[1] else 0, sp[2] / sp[1] if sp[1] else 0, (so, sp, 2, 1))]
    top, step, half = 770, 142, 330
    for i, (lab, a, b, frac) in enumerate(rows):
        y = top - i * step
        text(ax, 540, y, lab, 21, "SemiBold", LIGHT, ha="center")
        if frac is None:
            va, vb, la, lb = f"{a}", f"{b}", a / max(a, b, 1), b / max(a, b, 1)
        else:
            s1, s2, num_i, den_i = frac
            va, vb = pct(s1[num_i], s1[den_i], T), pct(s2[num_i], s2[den_i], T)
            la, lb = a, b
        text(ax, 300, y - 62, va, 58, "Bold", "white", ha="center")
        text(ax, 780, y - 62, vb, 58, "Bold", PALE, ha="center")
        yb = y - 92
        for sgn, ln, c in ((-1, la, LIGHT), (1, lb, THEM)):
            ax.add_patch(FancyBboxPatch((540 if sgn > 0 else 540 - half, yb), half, 12,
                                        boxstyle="round,pad=0,rounding_size=6",
                                        fc=matplotlib.colors.to_rgba(LIGHT, 0.10), ec="none", zorder=4))
            L = max(ln * half, 3 if ln > 0 else 0)
            if L:
                ax.add_patch(FancyBboxPatch((540 if sgn > 0 else 540 - L, yb), L, 12,
                                            boxstyle="round,pad=0,rounding_size=6",
                                            fc=c, ec="none", zorder=5))


def legend_counts(ax, x0, y, d, T):
    posts = int((d.outcome == "post").sum())
    ng = int((d.outcome == "goal").sum())
    items = [("goal", ng, word(T, "goal", ng)),
             ("saved", int((d.outcome == "saved").sum()), T["saved"]),
             ("blocked", int((d.outcome == "blocked").sum()), T["blocked"]),
             ("wide", int(d.outcome.isin(["wide", "post"]).sum()), T["widep"] if posts else T["wide"])]
    for k, (o, n, lab) in enumerate(items):
        cx, cy = x0 + (k % 2) * 225, y - (k // 2) * 62
        shot_marker(ax, cx + 12, cy + 12, o, 1.2)
        text(ax, cx + 36, cy, f"{n}", 34, "Bold", "white", zorder=8)
        text(ax, cx + 36 + width(f"{n}", 34, "Bold") + 8, cy, lab, 18, "Regular", LIGHT, zorder=8)


def draw_map(ax, own, opp, us_, them, T):
    w = 470
    for x0, d, team, name, col in ((45, own, "own", us_, LIGHT), (565, opp, "opp", them, THEM)):
        n, on, _ = stats(d)
        text(ax, x0, 810, name, 30, "Bold", "white")
        x = x0 + width(name, 30, "Bold") + 14
        text(ax, x, 810, f"{on}", 30, "Bold", col)
        x += width(f"{on}", 30, "Bold") + 10
        text(ax, x, 810, T["on"], 24, "SemiBold", LIGHT)
        text(ax, x0, 772, f"{n} {T['att']}", 20, "Regular", LIGHT)
        P = half_rink(ax, x0, 270, w)
        dd = d[d.x_m.notna()]
        u, v = to_half(dd, team)
        order = {"wide": 0, "post": 0, "blocked": 1, "saved": 2, "goal": 3}
        for i in sorted(range(len(dd)), key=lambda i: order.get(dd.outcome.iloc[i], 0)):
            x, y = P(np.clip(u[i], 0.3, 19.7), np.clip(v[i], 0.3, 19.7))
            shot_marker(ax, x, y, dd.outcome.iloc[i], 1.0, 6 + order.get(dd.outcome.iloc[i], 0))
        legend_counts(ax, x0 + 10, 200, d, T)


def draw_shooters(ax, own, T, top_n=7):
    rows = []
    for n, d in own.groupby("shooter"):
        a, on, g = stats(d)
        rows.append((n, a, on, g))
    rows.sort(key=lambda r: (-r[1], -r[2], -r[3], int(r[0]) if str(r[0]).isdigit() else 999))
    rows = rows[:top_n]
    cols = [(270, T["attempts_s"]), (420, T["on"]), (575, T["onp"]), (735, T["goals"]),
            (905, T["conv_s"])]
    for x, lab in cols:
        text(ax, x, 850, lab, 19, "SemiBold", LIGHT, ha="center")
    amax = max([r[1] for r in rows] + [1])
    step = 108
    for i, (n, a, on, g) in enumerate(rows):
        y = 770 - i * step
        ax.add_patch(FancyBboxPatch((40, y - 46), 1000, 92, boxstyle="round,pad=0,rounding_size=20",
                                    fc=matplotlib.colors.to_rgba(TILE_BG, 0.96),
                                    ec=matplotlib.colors.to_rgba(LIGHT, 0.18), lw=1.2, zorder=4))
        number(ax, 100, y, str(n), r=34)
        vals = [f"{a}", f"{on}", pct(on, a, T), f"{g}", pct(g, on, T)]
        for (x, _), val in zip(cols, vals):
            text(ax, x, y - 2, val, 40, "Bold", "white", ha="center", va="center_baseline", zorder=8)
        # attempts bar under the number: on goal part solid
        bx, bw = 205, 130
        yb = y - 36
        ax.add_patch(Rectangle((bx, yb), bw * a / amax, 6, fc=LIGHT, alpha=0.35, ec="none", zorder=6))
        ax.add_patch(Rectangle((bx, yb), bw * on / amax, 6, fc=LIGHT, ec="none", zorder=7))


def draw_goalie(ax, gk, d, T):
    """d: the opponent's shots while this goalie was on the rink"""
    on = d[d.outcome.isin(["saved", "goal"])]
    n = len(on)
    ga = int((on.outcome == "goal").sum())
    sv = n - ga
    number(ax, 110, 790, gk, r=50)
    text(ax, 190, 805, f"{sv}", 70, "Bold", "white")
    text(ax, 190 + width(f"{sv}", 70, "Bold") + 12, 805, word(T, "saves", sv), 26, "SemiBold", LIGHT)
    text(ax, 190, 770, T["of_on"].format(n=n), 20, "Regular", LIGHT)
    text(ax, 60, 640, pct(sv, n, T, 1), 84, "Bold", "white")
    text(ax, 60, 600, T["svp"], 24, "SemiBold", LIGHT)
    text(ax, 60, 520, f"{ga}", 48, "Bold", "white")
    text(ax, 60 + width(f"{ga}", 48, "Bold") + 10, 520, word(T, "ga", ga), 22, "SemiBold", LIGHT)
    # half rink: slot + shots on goal
    x0, y0, w = 470, 140, 570
    P = half_rink(ax, x0, y0, w)
    ax.add_patch(Polygon([P(*q) for q in SLOT], closed=True, fc=matplotlib.colors.to_rgba(LIGHT, 0.13),
                         ec=matplotlib.colors.to_rgba(LIGHT, 0.75), lw=2.0, ls=(0, (5, 4)), zorder=3))
    dd = on[on.x_m.notna()]
    u, v = to_half(dd, "opp")
    ins = in_slot(u, v)
    for i in np.argsort((dd.outcome == "goal").to_numpy()):
        x, y = P(np.clip(u[i], 0.3, 19.7), np.clip(v[i], 0.3, 19.7))
        shot_marker(ax, x, y, dd.outcome.iloc[i], 1.15, 7)
    # save % slot / outside (shots without position count as outside)
    g_in = int(((dd.outcome == "goal").to_numpy() & ins).sum())
    n_in = int(ins.sum())
    n_out, g_out = n - n_in, ga - g_in
    for k, (lab, nn, gg) in enumerate(((T["slot"], n_in, g_in), (T["outside"], n_out, g_out))):
        y = 400 - k * 150
        ax.add_patch(FancyBboxPatch((40, y - 112), 390, 130, boxstyle="round,pad=0,rounding_size=20",
                                    fc=matplotlib.colors.to_rgba(TILE_BG, 0.96),
                                    ec=matplotlib.colors.to_rgba(LIGHT, 0.45 if k == 0 else 0.18),
                                    lw=1.6 if k == 0 else 1.2, ls=(0, (5, 4)) if k == 0 else "-", zorder=4))
        text(ax, 66, y - 22, lab, 22, "SemiBold", LIGHT, zorder=8)
        text(ax, 66, y - 82, pct(nn - gg, nn, T, 0), 52, "Bold", "white", zorder=8)
        text(ax, 260, y - 82, T["sv_of"].format(s=nn - gg, n=nn), 18, "Regular", LIGHT, zorder=8)
    # legend for the two markers on the rink
    for k, o in enumerate(("saved", "goal")):
        cx = x0 + 30 + k * 200
        shot_marker(ax, cx, y0 - 50, o, 1.1)
        text(ax, cx + 22, y0 - 58, word(T, "goal", 1) if o == "goal" else T[o], 20, "Regular", LIGHT)



def faced(D, opp):
    gks = LU.goalies(D.lines) if D.lines else []
    out = {}
    if len(gks) > 1 and D.shifts is not None:
        s = D.shifts
        for gk in gks:
            m = np.zeros(len(opp), bool)
            for r in s[s.player == gk].itertuples():
                m |= ((opp.frame >= r.start_frame) & (opp.frame < r.end_frame)).to_numpy()
            if m.any():
                out[gk] = opp[m]
    elif gks:
        out[gks[0]] = opp
    return out


def cards(D, sets, lang, top=7):
    sh = D.shots
    if sh is None or not len(sh):
        return
    T = TEXT[lang]
    own, opp = sh[sh.team == "own"], sh[sh.team == "opp"]
    us_, them = D.us_short, D.them_short
    if "teams" in sets:
        yield "shots_teams", T["head"], T["teams"], None, lambda ax: draw_teams(ax, own, opp, us_, them, T)
    if "map" in sets:
        yield "shots_map", T["head"], T["map"], None, lambda ax: draw_map(ax, own, opp, us_, them, T)
    if "shooters" in sets:
        yield "shots_shooters", T["head"], T["shooters"], None, lambda ax: draw_shooters(ax, own, T, top)
    if "goalie" in sets:
        f = faced(D, opp)
        for gk, d in f.items():
            yield ("shots_goalie" if len(f) == 1 else f"shots_goalie{gk}"), T["head"], T["goalie"], None, \
                (lambda ax, gk=gk, d=d: draw_goalie(ax, gk, d, T))
