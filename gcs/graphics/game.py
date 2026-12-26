"""Game card (port of insta_cards.py): logo, result, date + competition, "stats powered by IBKW
Game Center", shooting (attempts and on goal per team) and highlights (save %, top +/-, top
scorer, top shooter, running pace, time played, top speed: the first ones that apply; ties
share a tile). Instagram 4:5: four highlights; square: two. Numbers from the Game Center summary.
"""
import matplotlib
from matplotlib.patches import Circle, FancyBboxPatch

from . import card as C
from .card import S, text, width

C.MODULES.append(__import__(__name__, fromlist=["_"]))
W = S
TEXT = {
    "en": {"powered": "stats powered by", "shooting": "SHOOTING", "highlights": "HIGHLIGHTS",
           "att": "shot attempts", "on": "shots on goal",
           "sv": "save %", "sv_sub": "{s} of {n} saved", "pm": "top +/-",
           "pts": "top scorer", "pts_u": "points", "pts_u1": "point", "goal": ("goal", "goals"), "assist": ("assist", "assists"),
           "shot": "top shooter", "shot_u": "attempts", "shot_on_u": "on goal",
           "mpm": "running pace", "mpm_u": "m/min",
           "toi": "most time played",
           "speed": "top speed", "speed_u": "km/h", "pct": "{v}%", "dec": "."},
    "de": {"powered": "stats powered by", "shooting": "SCHÜSSE", "highlights": "HIGHLIGHTS",
           "att": "Schussversuche", "on": "Torschüsse",
           "sv": "Fangquote", "sv_sub": "{s} von {n} gehalten", "pm": "bestes +/-",
           "pts": "Topscorer", "pts_u": "Punkte", "pts_u1": "Punkt", "goal": ("Tor", "Tore"), "assist": ("Assist", "Assists"),
           "shot": "Meiste Schüsse", "shot_u": "Versuche", "shot_on_u": "aufs Tor",
           "mpm": "Laufleistung", "mpm_u": "m/min",
           "toi": "meiste Spielzeit",
           "speed": "Höchsttempo", "speed_u": "km/h", "pct": "{v} %", "dec": ","},
}

def fit_size(s, size, weight, maxw):
    while size > 10 and width(s, size, weight) > maxw:
        size -= 1
    return size


# ---------- highlights: each returns None (not shown) or (title, value, unit, sub, players)
# players: [(number, first name, suffix)]

def tied(players, key):
    """the players with the best (largest) key; key = the value as shown"""
    vals = [(key(p), n, p) for n, p in players]
    vals = [v for v in vals if v[0] is not None]
    if not vals:
        return None, []
    best = max(v[0] for v in vals)
    return best, [(n, p) for v, n, p in vals if v == best]


def first(name):
    return (name or "").split()[0] if name else ""


def order(ps):
    return sorted(ps, key=lambda t: int(t[0]) if str(t[0]).isdigit() else 999)


def highlights(summary, T):
    P = summary["players"].items()
    field = [(n, p) for n, p in P if not p.get("goalie")]
    num = lambda v, d: f"{v:.{d}f}".replace(".", T["dec"])  # noqa: E731
    out = []

    # save %: the goalie(s) with the best save %, if above 75 %
    gk = [(n, p) for n, p in P if p.get("goalie") and p.get("faced")]
    v, who = tied(gk, lambda p: round(100 * p["saves"] / p["faced"]))
    if who and 100 * who[0][1]["saves"] / who[0][1]["faced"] > 75:
        p = who[0][1]
        out.append((T["sv"], T["pct"].format(v=v), "",
                    T["sv_sub"].format(s=p["saves"], n=p["faced"]) if len(who) == 1 else "",
                    [(n, first(q["name"]), "") for n, q in who]))
    # top +/-, if positive
    v, who = tied(field, lambda p: None if p.get("plus_minus") is None else int(p["plus_minus"]))
    if who and v > 0:
        out.append((T["pm"], f"+{v}", "", "", [(n, first(q["name"]), "") for n, q in who]))
    # top scorer, if more than one point
    v, who = tied(list(P), lambda p: p["g"] + p["a"])
    if who and v > 1:
        ga = {(q["g"], q["a"]) for _, q in who}
        if len(ga) == 1:   # one split for all: "x goals + y assists" under the points
            g, a = ga.pop()
            sub = [(f"{g}", "white"), (" " + T["goal"][g != 1] + " + ", LIGHT),
                   (f"{a}", "white"), (" " + T["assist"][a != 1], LIGHT)]
            out.append((T["pts"], f"{v}", T["pts_u"], sub,
                        [(n, first(q["name"]), "") for n, q in who]))
        else:              # tied with different splits: g+a after each name
            out.append((T["pts"], f"{v}", T["pts_u"], "",
                        [(n, first(q["name"]), f"{q['g']}+{q['a']}") for n, q in who]))
    # top shooter: most attempts, then most on goal
    v, who = tied(list(P), lambda p: (p["shots"], p["on_goal"]) if p["shots"] else None)
    if who:
        out.append((T["shot"], [(f"{v[0]}", T["shot_u"]), (f"{v[1]}", T["shot_on_u"])], "", "",
                    [(n, first(q["name"]), "") for n, q in who]))
    # running pace
    v, who = tied(field, lambda p: round(p["distance_km"] * 1000 / p["toi_game_min"])
                  if p.get("toi_game_min") and p.get("distance_km") is not None else None)
    if who:
        out.append((T["mpm"], f"{v}", T["mpm_u"], "",
                    [(n, first(q["name"]), "") for n, q in who]))
    # time played (to the second)
    v, who = tied(field, lambda p: int(round(p["shift_game_s"])) if p.get("shift_game_s") else None)
    if who:
        out.append((T["toi"], f"{v // 60}:{v % 60:02d}", "", "",
                    [(n, first(q["name"]), "") for n, q in who]))
    # top speed
    v, who = tied(field, lambda p: round(p["max_speed_kmh"], 1) if p.get("max_speed_kmh") else None)
    if who:
        out.append((T["speed"], num(v, 1), T["speed_u"], "",
                    [(n, first(q["name"]), "") for n, q in who]))
    return [(t, v, u, s, order(ps)) for t, v, u, s, ps in out[:4]]


# ---------- drawing

def number(ax, x, y, n, r):
    hl = str(n) in HIGHLIGHT
    ax.add_patch(Circle((x, y), r + (5 if hl else 2.5), color="white" if hl else LIGHT, zorder=6))
    ax.add_patch(Circle((x, y), r, color=PURPLE, zorder=7))
    text(ax, x, y, n, r * (0.95 if len(n) < 3 else 0.8), "Bold", "white", ha="center",
         va="center_baseline", zorder=8)


def tile(ax, x, top, w, h, item):
    title, val, unit, sub, players = item
    ax.add_patch(FancyBboxPatch((x, top - h), w, h, boxstyle="round,pad=0,rounding_size=22",
                                fc=matplotlib.colors.to_rgba(TILE_BG, 0.96),
                                ec=matplotlib.colors.to_rgba(LIGHT, 0.18), lw=1.2, zorder=4))
    lx = x + 28
    text(ax, lx, top - 46, title.upper(), 21, "SemiBold", LIGHT, zorder=8)
    if isinstance(val, list):   # several big numbers stacked, same size (top shooter)
        vs = min(fit_size(v, 60, "Bold", 215 - width(u, 22, "SemiBold") - 6) for v, u in val)
        for k, (v, u) in enumerate(val):
            y = top - 118 - k * 74
            text(ax, lx, y, v, vs, "Bold", "white", zorder=8)
            text(ax, lx + width(v, vs, "Bold") + 8, y, u, 22, "SemiBold", LIGHT, zorder=8)
    else:
        vs = fit_size(val, 76, "Bold", 215 - (width(unit, 22, "SemiBold") + 6 if unit else 0))
        text(ax, lx, top - 158, val, vs, "Bold", "white", zorder=8)
        if unit:
            text(ax, lx + width(val, vs, "Bold") + 6, top - 158, unit, 22, "SemiBold", LIGHT, zorder=8)
    if isinstance(sub, list):   # (text, color) pieces, unit size
        sx = lx
        for t, c in sub:
            text(ax, sx, top - 200, t, 22, "SemiBold", c, zorder=8)
            sx += width(t, 22, "SemiBold")
    elif sub:
        text(ax, lx, top - 200, sub, fit_size(sub, 19, "Regular", 225), "Regular", LIGHT, zorder=8)
    # players stacked on the right half, centered vertically
    n = len(players)
    r = 24 if n <= 3 else 19 if n <= 4 else 15
    step = min(2 * r + 18, (h - 40) / max(n, 1))
    px = x + 262
    y0 = top - h / 2 - 12 + (n - 1) * step / 2
    for k, (no, name, suf) in enumerate(players):
        y = y0 - k * step
        number(ax, px + r, y, str(no), r)
        nx = px + 2 * r + 14
        avail = x + w - 20 - nx - (width(suf, 18, "Regular") + 8 if suf else 0)
        ns = fit_size(name, 30 if n <= 3 else 24, "SemiBold", avail)
        text(ax, nx, y, name, ns, "SemiBold", PALE, va="center_baseline", zorder=8)
        if suf:
            text(ax, nx + width(name, ns, "SemiBold") + 8, y, suf, 18, "Regular", LIGHT,
                 va="center_baseline", zorder=8)


def section(ax, y, label):
    text(ax, 40, y, label, 34, "Bold", "white")
    x = 40 + width(label, 34, "Bold") + 20
    ax.plot([x, W - 40], [y + 11, y + 11], color=LIGHT, lw=1.2, alpha=0.3, zorder=3)


def shooting(ax, top, own, opp, us_, them, T):
    half, cx = 400, W / 2
    for k, (x, name, c) in enumerate(((cx - half + 60, us_, LIGHT), (cx + half - 60, them, THEM))):
        text(ax, x, top, name, 26, "Bold", "white" if k == 0 else PALE, ha="center")
        ax.plot([x - 40, x + 40], [top - 14, top - 14], color=c, lw=3.5, solid_capstyle="round")
    for i, (lab, a, b) in enumerate(((T["att"], own["attempts"], opp["attempts"]),
                                     (T["on"], own["on_goal"], opp["on_goal"]))):
        y = top - 70 - i * 132
        text(ax, cx, y, lab, 22, "SemiBold", LIGHT, ha="center")
        text(ax, cx - half + 60, y - 8, f"{a}", 56, "Bold", "white", ha="center")
        text(ax, cx + half - 60, y - 8, f"{b}", 56, "Bold", PALE, ha="center")
        yb = y - 42
        for sgn, v, c in ((-1, a, LIGHT), (1, b, THEM)):
            ax.add_patch(FancyBboxPatch((cx if sgn > 0 else cx - half, yb), half, 14,
                                        boxstyle="round,pad=0,rounding_size=7",
                                        fc=matplotlib.colors.to_rgba(LIGHT, 0.10), ec="none", zorder=4))
            L = half * v / max(a, b, 1)
            L = max(L, 4) if v else 0
            if L:
                ax.add_patch(FancyBboxPatch((cx if sgn > 0 else cx - L, yb), L, 14,
                                            boxstyle="round,pad=0,rounding_size=7",
                                            fc=c, ec="none", zorder=5))



def draw(c, D, summary, T, date, subtitle=None):
    """c: Card(full=True); the whole layout from the top of c.H"""
    ax, H = c.ax, c.H
    s = summary
    fl = D.flash or {}
    x = 40
    if LOGO is not None:
        ax.imshow(LOGO, extent=(40, 200, H - 210, H - 50), zorder=5)
        x = 232
    if LOGO is not None:      # 0.7.0: our branding only with our logo (IBKW, logo switch on)
        text(ax, W - 40, H - 54, "IBKW GAME CENTER", 21, "Bold", LIGHT, ha="right", alpha=0.9)
        text(ax, W - 40 - width("IBKW GAME CENTER", 21, "Bold") - 8, H - 54, T["powered"], 21,
             "Regular", LIGHT, ha="right", alpha=0.75)
    ours, theirs = s["score"].split(":")
    sc = f"{ours}:{theirs}"
    text(ax, x, H - 165, D.us_short, 54, "Bold", "white")
    x2 = x + width(D.us_short, 54, "Bold") + 26
    text(ax, x2, H - 165, sc, 96, "Bold", "white")
    text(ax, x2 + width(sc, 96, "Bold") + 26, H - 165, D.them_short, 54, "Bold", PALE)
    sub = subtitle or f"{D.us_name} – {D.them_name}"
    text(ax, x, H - 212, sub, fit_size(sub, 26, "SemiBold", W - 40 - x), "SemiBold", PALE)
    meta = date + (f"  ·  {fl['competition']}" if fl.get("competition") else "")
    text(ax, x, H - 248, meta, 21, "Regular", LIGHT)
    ax.plot([40, W - 40], [H - 290, H - 290], color=LIGHT, lw=1.2, alpha=0.25)
    section(ax, H - 352, T["shooting"])
    shooting(ax, H - 412, s["team"]["own"], s["team"]["opp"], D.us_short, D.them_short, T)
    section(ax, H - 770, T["highlights"])
    items = highlights(s, T)[:4 if c.fmt == "insta" else 2]
    tw, th, gap = (W - 80 - 20) / 2, 236, 20
    for k, it in enumerate(items):
        tile(ax, 40 + (k % 2) * (tw + gap), H - 810 - (k // 2) * (th + gap), tw, th, it)
    return [i[0] for i in items]
