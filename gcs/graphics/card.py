"""The card frame and the drawing helpers shared by every share card (port of share_cards.py's
frame, generalised):

  format   "square" (1080 x 1080 drawing units) or "insta" (1080 x 1350, 4:5); saved at 2x.
           The bodies of the cards are drawn in the square's coordinates; on 4:5 the body sits
           in the middle and the header moves up (dy), the footer gets its own band.
  look     settings.output_style: "team" (the club's dark purple, as before) or "neutral"
           (grays); logo on / off.
  texts    head (the big word, default per card), subtitle (game line), date, footer;
           highlight = a player number drawn with a white ring.

Colors are module globals (PURPLE, LIGHT, ...) so the ported card code reads as before:
apply_theme() sets them here and in every card module.
"""
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

FONT_DIR = Path(__file__).resolve().parents[1] / "assets" / "fonts"


def font_file(weight="Regular"):
    return str(FONT_DIR / f"LeagueSpartan-{weight}.ttf")


S = 1080
FORMATS = {"square": 1080, "insta": 1350}
FONTS = {w: FontProperties(fname=font_file(w)) for w in ("Regular", "SemiBold", "Bold")}
PT = 72 / 100

THEMES = {
    "team": {"PURPLE": "#4a1d71", "BG_TOP": "#1d0f2c", "BG_BOT": "#0e0816", "LIGHT": "#b896e6",
             "PALE": "#e6dcf5", "DARK": "#2a1640", "TILE_BG": "#1a0e28", "RINK_BG": "#120a1c",
             "THEM": "#9d97a8", "MID": "#6b5a85", "FWD": "#a66ff0", "BACK": "#aaa6b0",
             "SAVED": "#b896e6", "OTHER": "#8d8796", "GOAL": "#f2c14e",
             "HEAT_STOPS": [(0, (0.07, 0.04, 0.11, 0)), (0.12, (0.23, 0.11, 0.37, 0.7)),
                            (0.45, "#6b3fa8"), (0.75, "#b896e6"), (1, "#ffffff")]},
    "neutral": {"PURPLE": "#454545", "BG_TOP": "#222222", "BG_BOT": "#0d0d0d", "LIGHT": "#c9c9c9",
                "PALE": "#ededed", "DARK": "#2e2e2e", "TILE_BG": "#1a1a1a", "RINK_BG": "#121212",
                "THEM": "#7c7c7c", "MID": "#5c5c5c", "FWD": "#f0f0f0", "BACK": "#7a7a7a",
                "SAVED": "#c9c9c9", "OTHER": "#7c7c7c", "GOAL": "#f2c14e",
                "HEAT_STOPS": [(0, (0.06, 0.06, 0.06, 0)), (0.12, (0.25, 0.25, 0.25, 0.7)),
                               (0.45, "#6e6e6e"), (0.75, "#c2c2c2"), (1, "#ffffff")]},
}
MODULES = []          # card modules whose color globals follow the theme
HIGHLIGHT = set()     # player numbers drawn with a white ring
LOGO = None           # image array or None

# rink: our half, our goal at the bottom; 20 m x 20 m -> square
RX0, RX1, RY0, RY1 = 110, 970, 30, 890
MPU = (RX1 - RX0) / 20.0
TILE_W, TILE_H = 350, 175
SLOT_TILE = {"LW": (40, 872), "RW": (690, 872), "C": (365, 660),
             "LD": (40, 448), "RD": (690, 448), "G": (365, 236)}
HEAT_W, HEAT_H = 165, 330
SLOT_HEAT = {"LW": (150, 885), "RW": (765, 885), "C": (457, 825),
             "LD": (225, 535), "RD": (690, 535), "G": (457, 475)}


def apply_theme(name="team", logo=None, highlight=()):
    t = THEMES[name]
    vals = {k: v for k, v in t.items() if k != "HEAT_STOPS"}
    vals["HEAT"] = matplotlib.colors.LinearSegmentedColormap.from_list("heat", t["HEAT_STOPS"])
    vals["COL"] = {"goal": t["GOAL"], "saved": t["SAVED"], "blocked": t["OTHER"], "wide": t["OTHER"]}
    vals["LOGO"] = plt.imread(str(logo)) if logo and os.path.exists(str(logo)) else None
    vals["HIGHLIGHT"] = {str(h) for h in highlight}
    for mod in [globals()] + [m.__dict__ for m in MODULES]:
        mod.update(vals)


TEXT_FRAME = {
    "en": {"line": "LINE", "extras": "ROTATION", "running": "Running", "shifts": "Shifts", "heatmaps": "Heatmaps",
           "attacks": "{team} attacks", "distance": "distance",
           "mpm": "per minute played", "sprints": "sprints", "top": "top speed",
           "avg": "average shift", "n": "shifts", "max": "longest shift",
           "toi": "time played",
           "months": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct",
                      "Nov", "Dec"], "date": "{d} {m} {y}", "dec": "."},
    "de": {"line": "LINIE", "extras": "ROTATION", "running": "Laufleistung", "shifts": "Shifts",
           "heatmaps": "Heatmaps", "attacks": "Angriff {team}", "distance": "Distanz",
           "mpm": "pro Spielminute", "sprints": "Sprints", "top": "Höchsttempo",
           "avg": "Shift im Schnitt", "n": "Shifts", "max": "längster Shift",
           "toi": "Spielzeit",
           "months": ["Jänner", "Februar", "März", "April", "Mai", "Juni", "Juli", "August",
                      "September", "Oktober", "November", "Dezember"],
           "date": "{d}. {m} {y}", "dec": ","},
}


def fmt_date(iso, T):
    """2026-10-11 -> '11 Oct 2026' / '11. Oktober 2026'; other text as given."""
    try:
        y, m, d = (int(x) for x in iso.split("-"))
    except ValueError:
        return iso
    return T["date"].format(d=d, m=T["months"][m - 1], y=y)


def num(x, digits, T):
    return f"{x:.{digits}f}".replace(".", T["dec"])


def centred(slots, table, height):
    """Slot positions moved vertically so the used tiles sit in the middle of the rink."""
    tops = [table[s][1] for s, _ in slots]
    if not tops:
        return table
    mid = (max(tops) + min(tops) - height) / 2
    dy = (RY0 + RY1) / 2 - mid
    return {s: (x, y + dy) for s, (x, y) in table.items()}


def width(s, size, weight):
    """Text width in drawing units (1 unit = 1 px at the 100 dpi drawing scale)."""
    from PIL import ImageFont
    return ImageFont.truetype(font_file(weight), max(1, int(round(size * 4)))).getlength(s) / 4


def text(ax, x, y, s, size, weight="Regular", color=None, ha="left", va="baseline", **kw):
    color = PALE if color is None else color
    ax.text(x, y, s, fontproperties=FONTS[weight], fontsize=size * PT, color=color,
            ha=ha, va=va, **kw)


# ---------- the game's rink: drawings stay in large-field units (40 x 20 m); positions and markings
# of other rink sizes are scaled into them (GameData calls set_rink)
RINK = None


def set_rink(D):
    global RINK
    RINK = None if D is None or D.large else D


def lg(x, y):
    """rink meters -> drawing meters of the 40 x 20 m layout"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if RINK is None:
        return x, y
    return x * 40.0 / RINK.L, y * 20.0 / RINK.W


def marks():
    """markings at the x = 0 end in drawing meters: area, crease, goal as (x0, y0, x1, y1),
    face-off dots [(x, y)] (both sides on the goal line, both sides at the center line, center)"""
    from ..core.geometry import GOAL_DEPTH, LARGE
    D = RINK or LARGE

    def box(b):
        (x0, x1), (y0, y1) = lg([b[0], b[2]], [b[1], b[3]])
        return float(x0), float(y0), float(x1), float(y1)
    hw = D.goal_w / 2
    gl, = lg([D.goal_line], [0])[0]
    dot = min(1.5, D.W * 0.075) * 20.0 / D.W
    return {"area": box(D.area(True)), "crease": box(D.crease(True)),
            "goal": box((D.goal_line - GOAL_DEPTH, D.GY - hw, D.goal_line, D.GY + hw)),
            "dots": [(float(gl), dot), (float(gl), 20 - dot), (20.0, dot), (20.0, 20 - dot), (20.0, 10.0)]}


def half_marks():
    """the same in half-rink units (u across 0-20 from the left boards attacking upwards, v from
    the end boards): area, crease, goal (u0, v0, u1, v1) and dots [(u, v)]"""
    m = marks()
    sw = lambda b: (20 - b[3], b[0], 20 - b[1], b[2])   # noqa: E731
    return {"area": sw(m["area"]), "crease": sw(m["crease"]), "goal": sw(m["goal"]),
            "dots": [(20 - y, x) for x, y in m["dots"]]}


def mx(u):  # meters across (0 = left boards, seen attacking upwards)
    return RX0 + u * MPU


def my(v):  # meters from our end boards
    return RY0 + v * MPU


def draw_half_rink(ax, markings=True):
    st = dict(color=LIGHT, lw=1.6, alpha=0.22, zorder=1, solid_capstyle="round")
    r = 1.0 * MPU
    # boards: up the left side, round the two bottom corners, up the right side
    t = np.linspace(np.pi, 1.5 * np.pi, 20)
    left = np.c_[RX0 + r + r * np.cos(t), RY0 + r + r * np.sin(t)]
    t = np.linspace(1.5 * np.pi, 2 * np.pi, 20)
    right = np.c_[RX1 - r + r * np.cos(t), RY0 + r + r * np.sin(t)]
    pts = np.r_[[[RX0, RY1]], left[::-1][::-1], right, [[RX1, RY1]]]
    ax.plot(pts[:, 0], pts[:, 1], **st)
    ax.plot([RX0, RX1], [RY1, RY1], ls=(0, (6, 6)), **st)                  # center line
    if not markings:
        return
    kw = dict(fill=False, ec=LIGHT, lw=1.6, alpha=0.22, zorder=1)
    hm = half_marks()
    for key, extra in (("area", kw), ("crease", kw),
                       ("goal", dict(fc=LIGHT, ec="none", alpha=0.18, zorder=1))):   # goal area, goalkeeper area, goal
        u0, v0, u1, v1 = hm[key]
        ax.add_patch(Rectangle((mx(u0), my(v0)), (u1 - u0) * MPU, (v1 - v0) * MPU, **extra))
    for u, v in hm["dots"]:
        ax.add_patch(Circle((mx(u), my(v)), 4, color=LIGHT, alpha=0.3, zorder=1))


def mini_hist(ax, x0, y0, w, h, values, bins, ticks=(), unit="", color=None):
    color = LIGHT if color is None else color
    """Stylised histogram; ticks: values written under the base line, the unit
    after the last one."""
    for v in ticks:
        tx = x0 + (v - bins[0]) / (bins[-1] - bins[0]) * w
        text(ax, tx, y0 - 17, f"{v:g}", 12, "Regular", LIGHT, ha="center", alpha=0.85, zorder=6)
    if unit and ticks:
        tx = x0 + (ticks[-1] - bins[0]) / (bins[-1] - bins[0]) * w
        text(ax, tx + width(f"{ticks[-1]:g}", 12, "Regular") / 2 + 5, y0 - 17, unit, 12,
             "Regular", LIGHT, alpha=0.85, zorder=6)
    n, _ = np.histogram(np.clip(values, bins[0], bins[-1] - 1e-9), bins)
    if n.max() == 0:
        return
    bw = w / len(n)
    for k, c in enumerate(n):
        if c >= 0.05 * n.max():  # leave out stray single values
            ax.add_patch(FancyBboxPatch((x0 + k * bw + bw * 0.14, y0), bw * 0.72,
                                        max(h * c / n.max(), 2.5),
                                        boxstyle="round,pad=0,rounding_size=1.5",
                                        fc=color, ec="none", alpha=0.85, zorder=6))
    ax.plot([x0, x0 + w], [y0 - 3, y0 - 3], color=LIGHT, lw=1, alpha=0.35, zorder=6)


def stat_tile(ax, x, top, num, items, hist=None):
    """Number circle on the left, 2 x 2 key figures right of it, histogram below
    them. items: (value, unit, label) x up to 4; hist: (values, bins, ticks) or None."""
    ax.add_patch(FancyBboxPatch((x + 2, top - TILE_H - 16), TILE_W + 8, TILE_H + 22,
                                boxstyle="round,pad=0,rounding_size=22",
                                fc=matplotlib.colors.to_rgba(TILE_BG, 0.96),
                                ec=matplotlib.colors.to_rgba(LIGHT, 0.18), lw=1.2, zorder=4))
    number(ax, x + 46, top - 62, num)
    sx = x + 108
    for k, (val, unit, lab) in enumerate(items):
        if not val:
            continue
        cx, cy = sx + (k % 2) * 124, top - 34 - (k // 2) * 66
        text(ax, cx, cy, val, 34, "Bold", "white", zorder=8)
        if unit:
            text(ax, cx + width(val, 34, "Bold") + 4, cy, unit, 15, "SemiBold", LIGHT, zorder=8)
        text(ax, cx, cy - 20, lab, 14, "Regular", LIGHT, zorder=8)
    if hist is not None:
        mini_hist(ax, sx, top - TILE_H + 12, 200, 28, *hist)


def mini_heat(ax, x0, y0, d):
    """A small rink (our goal at the bottom) with the player's time per area:
    0.5 m cells, smoothed over ~1 m, dark = never there, white = most time."""
    from scipy.ndimage import gaussian_filter
    w, h = HEAT_W, HEAT_H
    sx, sy = w / 20.0, h / 40.0
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=8",
                                fc=RINK_BG, ec="none", zorder=4))
    xs, ys = lg(d.x_m.to_numpy(), d.y_m.to_numpy())
    H, _, _ = np.histogram2d(40 - xs, ys, bins=(80, 40),
                             range=((0, 40), (0, 20)))
    H = gaussian_filter(H, 2.0)
    if H.max() > 0:
        H = np.clip(H / np.percentile(H[H > 0], 99.5), 0, 1) ** 0.8
    ax.imshow(H, extent=(x0, x0 + w, y0, y0 + h), origin="lower", cmap=HEAT, vmin=0, vmax=1,
              interpolation="bilinear", zorder=5)
    kw = dict(color=LIGHT, lw=1.0, alpha=0.35, zorder=6)
    ax.plot([x0, x0 + w], [y0 + h / 2] * 2, **kw)                         # center line
    ax0, ay0, ax1, ay1 = marks()["area"]
    for end in (0, 1):                                                  # goal areas
        yy = (y0 + ax0 * sy, y0 + ax1 * sy) if end == 0 else (y0 + h - ax0 * sy,
                                                               y0 + h - ax1 * sy)
        ax.plot([x0 + ay0 * sx, x0 + ay0 * sx, x0 + ay1 * sx, x0 + ay1 * sx],
                [yy[0], yy[1], yy[1], yy[0]], **kw)
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=8",
                                fill=False, ec=LIGHT, lw=1.5, alpha=0.6, zorder=6))


def mmss(sec):
    sec = int(round(sec))
    return f"{sec // 60}:{sec % 60:02d}"



def number(ax, x, y, num, r=42):
    hl = str(num) in HIGHLIGHT
    ax.add_patch(Circle((x, y), r + (6 if hl else 3.5), color="white" if hl else LIGHT, zorder=6))
    ax.add_patch(Circle((x, y), r, color=PURPLE, zorder=7))
    text(ax, x, y, num, 44 * r / 42 if len(num) < 3 else 36 * r / 42, "Bold", "white", ha="center",
         va="center_baseline", zorder=8)


class Card:
    """one figure: background, header, body (drawn by the caller in square coordinates), footer.

        c = Card("insta", head="LINE 1", kind="RUNNING", subtitle="IBK – DRH 4:1", date="15 Nov 2026")
        draw_body(c.ax); c.save(path)
    """

    def __init__(self, fmt="square", head="", kind="", subtitle="", date="", footer="", arrow=None, full=False):
        """full: the caller lays out the whole card in 0..H (the game card)"""
        self.fmt = fmt
        self.H = FORMATS[fmt]
        extra = self.H - S
        self.lo = 0 if full else -extra / 2  # body coordinates stay 0..1080
        self.dy = 0 if full else extra / 2   # the header moves up by this
        self.fig = plt.figure(figsize=(S / 100, self.H / 100), dpi=100)
        ax = self.fig.add_axes([0, 0, 1, 1])
        g = np.linspace(0, 1, 256)[:, None]
        top = np.array(matplotlib.colors.to_rgb(BG_TOP))
        bot = np.array(matplotlib.colors.to_rgb(BG_BOT))
        img = (bot * (1 - g)[..., None] + top * g[..., None]) * np.ones((1, 2, 3))
        ax.imshow(img, extent=(0, S, self.lo, self.lo + self.H), origin="lower", aspect="auto", zorder=0)
        ax.set_xlim(0, S)
        ax.set_ylim(self.lo, self.lo + self.H)
        ax.axis("off")
        self.ax = ax
        if head or kind or subtitle:
            self.header(head, kind, subtitle, date, arrow)
        if footer:
            fy = self.lo + 34 if extra and not full else 10
            text(ax, S / 2, fy, footer, 17, "SemiBold", LIGHT, ha="center", alpha=0.85, zorder=9)

    def header(self, head, kind, subtitle, date, arrow):
        ax, d = self.ax, self.dy
        if head and kind and re.match(r"^(linie|line)\s*\d+$", str(head).strip(), re.I):
            head, kind = str(kind).upper(), str(head)      # card name large, "Linie n" small (#31)
        if arrow:      # (label) attack direction: a north arrow
            cx, tip, base, half = S - 52, 1008 + d, 972 + d, 12
            notch = base + 8
            ax.add_patch(Polygon([(cx, tip), (cx - half, base), (cx, notch)], closed=True,
                                 fc=LIGHT, ec=LIGHT, lw=1.5, zorder=6))
            ax.add_patch(Polygon([(cx, tip), (cx + half, base), (cx, notch)], closed=True,
                                 fc=PURPLE, ec=LIGHT, lw=1.5, zorder=6))
            text(ax, cx - half - 18, 990 + d, arrow, 22, "SemiBold", LIGHT, ha="right", va="center_baseline")
        x = 185 if LOGO is not None else 40
        if LOGO is not None:
            ax.imshow(LOGO, extent=(40, 160, 935 + d, 1055 + d), zorder=5)
        if head:
            text(ax, x, 1003 + d, head, 58, "Bold", "white")
        sx = x + 2 + (width(head, 58, "Bold") + 22 if head else 0)
        if kind:
            text(ax, sx, 1003 + d, kind.upper(), 30, "SemiBold", LIGHT)
        if subtitle:
            text(ax, x + 2, 955 + d, subtitle, 24, "SemiBold", PALE)
        if date:
            off = width(subtitle, 24, "SemiBold") + 12 if subtitle else 0
            text(ax, x + 2 + off, 955 + d, f"·  {date}" if subtitle else date, 24, "Regular", LIGHT)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(path, dpi=200, facecolor=BG_BOT)
        plt.close(self.fig)
        return path


apply_theme("team")
