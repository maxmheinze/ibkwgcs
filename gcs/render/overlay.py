"""Scoreboard, powerplay block and lower third, drawn as rectangles with text, animated in and
out (gcs.render.anim). Same design as the old overlay.draw_scoreboard / portrait lower third:
logo square on the light color, two team rows (name on the team color, score on a lighter
shade), a dark clock square with fixed digit cells and the period; League Spartan Bold.

    els = Overlay(style)                                  # style: settings.output_style()
    els.scoreboard(us=("IBKW", 2), them=("DRH", 1, "#1f2a5a"), clock="12:41", period="1/2")
    frame = els.draw(frame, t)                            # t: seconds on the output timeline

Colors, logo and our name come from the export look of the game (purple or neutral gray,
logo on or off), never from constants.
"""
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import anim

FONTS = Path(__file__).resolve().parents[1] / "assets" / "fonts"
CLOCK_BG = (40, 40, 40)
WHITE = (255, 255, 255)


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def mix(a, b, t):
    return tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b))


def text_on(bg):
    """90 % white on dark colors, 90 % black on light ones"""
    lum = 0.2126 * bg[0] + 0.7152 * bg[1] + 0.0722 * bg[2]
    return mix(bg, (0, 0, 0), 0.9) if lum > 150 else mix(bg, WHITE, 0.9)


@lru_cache(maxsize=64)
def font(size, weight="Bold"):
    return ImageFont.truetype(str(FONTS / f"LeagueSpartan-{weight}.ttf"), int(size))


@lru_cache(maxsize=8)
def logo_img(path, size):
    im = Image.open(path).convert("RGBA")
    return im.resize((size, size), Image.LANCZOS)


@dataclass
class Text:
    s: str
    size: int
    color: tuple
    fixed: bool = False          # digits in fixed cells (clock, scores)
    dy: float = 0.5              # vertical center as a fraction of the box height


@dataclass
class Box:
    x: int
    y: int
    w: int
    h: int
    fill: tuple
    texts: list = field(default_factory=list)
    logo: object = None          # path of a logo drawn inside (square boxes)
    edge: str = "left"           # the edge it grows out of: left | right | top | bottom
    changes: tuple = ()          # times (s) its value changes: retract, swap, grow back


@dataclass
class Element:
    groups: object               # [[Box, ...], ...] (a group grows as a chain), or a function of
                                 # t returning them (values that change: clock, score)
    t_in: float
    t_out: float = None
    anim_in: bool = True         # False: there at once (as if cut from a longer video)
    anim_out: bool = True        # False: gone at once at t_out


class Overlay:
    def __init__(self, style, scale=1.0, gap=6):
        self.st = style
        self.k = scale
        self.gap = int(round(gap * scale))
        self.primary = hex_rgb(style["color"])
        self.on_primary = hex_rgb(style["text_color"])
        self.light = hex_rgb(style["light"])
        self.elements = []

    # ------------------------------------------------------------ layouts
    def scoreboard_boxes(self, us, them, clock, period, x0=24, y0=24, h=112, logo_square=True,
                         score_changes=((), ())):
        """us = (short, score); them = (short, score, color); returns (groups, right edge).
        logo_square False: no logo square (the vertical video: the logo is in the lower third).
        score_changes: times our / their score changes (goal animation). Sets self.rows =
        (x, y, width, h, name width) of the team rows (for the powerplay bar below them)."""
        k = self.k
        h = int(h * k)
        x0, y0 = int(x0 * k), int(y0 * k)
        r = h // 2
        ns, ss = int(r * 0.62), int(r * 0.66)
        groups = []
        x = x0
        if self.st.get("logo") and logo_square:
            groups.append([Box(x, y0, h, h, (238, 235, 222), logo=self.st["logo"])])
            x += h + self.gap
        tc = hex_rgb(them[2])
        wn = max(font(ns).getbbox(n)[2] for n in (us[0], them[0])) + int(r * 0.7)
        ws = font(ss).getbbox("00")[2] + int(r * 0.6)
        for i, (name, score, bg, fg) in enumerate(((us[0], us[1], self.primary, self.on_primary),
                                                   (them[0], them[1], tc, text_on(tc)))):
            yt = y0 + i * r
            groups.append([Box(x, yt, wn, r, bg, [Text(name, ns, fg)]),
                           Box(x + wn, yt, ws, r, mix(bg, WHITE, 0.22), [Text(str(score), ss, fg, fixed=True)],
                               changes=tuple(score_changes[i]))])
        self.rows = (x, y0, wn + ws, h, wn)
        xc = x + wn + ws + self.gap
        groups.append([Box(xc, y0, h, h, CLOCK_BG, [Text(clock, int(h * 0.33), WHITE, True, 0.43),
                                                     Text(period, int(h * 0.19), mix(WHITE, CLOCK_BG, 0.25), True, 0.78)])])
        return groups, xc + h

    def powerplay_boxes(self, x, y, h, ours, color, remaining):
        r = int(h * self.k) // 2
        bg = self.primary if ours else hex_rgb(color)
        fg = self.on_primary if ours else text_on(bg)
        wp, wt = int(r * 1.15), int(r * 1.75)
        return [[Box(x, y, wp, r, bg, [Text("PP", int(r * 0.62), fg)]),
                 Box(x + wp, y, wt, r, mix(bg, WHITE, 0.22), [Text(remaining, int(r * 0.6), fg, fixed=True)])]]

    def pp_bar_height(self, h):
        """height of the powerplay bar below the team rows: cap height of its tallest text
        x 1.7 (old overlay.pp_bar_height)"""
        r = int(h * self.k) // 2
        cap = max(font(int(r * 0.62)).getbbox("P")[3] - font(int(r * 0.62)).getbbox("P")[1],
                  font(int(int(r * 0.66) * 0.9)).getbbox("0")[3] - font(int(int(r * 0.66) * 0.9)).getbbox("0")[1])
        return int(round(cap * 1.7))

    def powerplay_below_boxes(self, h, ours, color, remaining):
        """the vertical video's powerplay bar: under the team rows (self.rows), as wide as name +
        score, whichever team has it (old draw_scoreboard pp_below)"""
        x, y0, w, hh, wn = self.rows
        r = hh // 2
        bg = self.primary if ours else hex_rgb(color)
        fg = self.on_primary if ours else text_on(bg)
        ph = self.pp_bar_height(h)
        wp = min(int(r * 1.15), wn - 2)
        y = y0 + hh + self.gap
        return [[Box(x, y, wp, ph, bg, [Text("PP", int(r * 0.62), fg)]),
                 Box(x + wp, y, w - wp, ph, mix(bg, WHITE, 0.22), [Text(remaining, int(int(r * 0.66) * 0.9), fg, fixed=True)])]]

    def vertical_layout(self, us, them, W=1080, H=1920, h=160):
        """positions of the old portrait video: scoreboard (no logo square) centered above the
        square middle of the frame with room for the powerplay bar; lower third (h 100)
        mirrored at the bottom. Returns {x0, y0, h, lower_bottom}."""
        ph = self.pp_bar_height(h)
        y0 = (H - W) // 2 - 2 * self.gap - ph - self.gap - h
        _, right = self.scoreboard_boxes(us, them, "00:00", "1/2", 0, 0, h, logo_square=False)
        return {"x0": (W - right) // 2, "y0": y0, "h": h, "lower_bottom": H - y0}

    def centered_layout(self, us, them, W=1080, H=1080, h=120):
        """0.5.3: 1:1 and 4:5: the scoreboard (no logo square) centered at the top with room for
        the powerplay bar below it; lower third at the bottom. Returns {x0, y0, h, lower_bottom}."""
        y0 = 36
        _, right = self.scoreboard_boxes(us, them, "00:00", "1/2", 0, 0, h, logo_square=False)
        return {"x0": (W - right) // 2, "y0": y0, "h": h, "lower_bottom": H - 56}

    def lower_third_boxes(self, number, name, width, y_bottom, h=100, align="center"):
        """the name box (number box in front unless number is None: then only a wider text box).
        Never wider than the picture: the text shrinks (to 70 %), then is cut with an ellipsis."""
        h = int(h * self.k)
        ns, ms = int(h * 0.40), int(h * 0.56)
        name = str(name or "").strip()
        lg = self.st.get("logo")
        margin = int(40 * self.k)
        wn = font(ms).getbbox(number)[2] + int(h * 0.6) if number else 0
        fixed = (h + self.gap if lg else 0) + (wn + self.gap if number else 0)
        room = width - 2 * margin - fixed - int(h * 0.6)
        size = ns
        while font(size).getbbox(name)[2] > room and size > int(ns * 0.7):
            size -= 1
        if font(size).getbbox(name)[2] > room:
            while name and font(size).getbbox(name + "…")[2] > room:
                name = name[:-1]
            name = name.rstrip() + "…"
        wm = font(size).getbbox(name)[2] + int(h * 0.6)
        total = fixed + wm
        x = (width - total) // 2 if align == "center" else int(48 * self.k)
        y = y_bottom - h
        g = []
        if lg:
            g.append(Box(x, y, h, h, (238, 235, 222), logo=lg))
            x += h + self.gap
        if number:
            g.append(Box(x, y, wn, h, self.primary, [Text(number, ms, self.on_primary, fixed=True)]))
            x += wn + self.gap
        if name or not number:
            g.append(Box(x, y, wm, h, mix(self.primary, WHITE, 0.22) if number else self.primary,
                         [Text(name, size, self.on_primary)]))
        return [g]

    # ------------------------------------------------------------ elements on a timeline
    def add(self, groups, t_in, t_out=None, anim_in=True, anim_out=True):
        el = Element(groups, t_in, t_out, anim_in, anim_out)
        self.elements.append(el)
        return el

    # ------------------------------------------------------------ drawing
    def draw(self, frame, t):
        """frame: HxWx3 uint8 RGB (numpy); returns it with every element at time t drawn on"""
        layer = None
        for el in self.elements:
            if t < el.t_in or (el.t_out is not None and t > el.t_out + (1.0 if el.anim_out else 0.0)):
                continue
            if layer is None:
                layer = Image.new("RGBA", (frame.shape[1], frame.shape[0]), (0, 0, 0, 0))
            groups = el.groups(t) if callable(el.groups) else el.groups
            rv = anim.timing([len(g) for g in groups], t, el.t_in if el.anim_in else el.t_in - 1000.0,
                             el.t_out if el.anim_out else None)
            for grp, rg in zip(groups, rv):
                for b, r in zip(grp, rg):
                    if b.changes:
                        gm, tm = anim.swap(t, b.changes)
                        r = anim.Reveal(r.grow * gm, r.text * tm, anim.SLIDE * (1 - r.text * tm))
                    _draw_box(layer, b, r)
        if layer is None:
            return frame
        base = Image.fromarray(frame).convert("RGBA")
        base.alpha_composite(layer)
        return np.asarray(base.convert("RGB"))


def _draw_box(layer, b, r):
    if r.grow <= 0.002:
        return
    g = min(r.grow, 1.0)
    if b.edge in ("left", "right"):
        w = max(1, int(round(b.w * g)))
        x = b.x if b.edge == "left" else b.x + b.w - w
        rect = (x, b.y, x + w, b.y + b.h)
    else:
        hh = max(1, int(round(b.h * g)))
        y = b.y if b.edge == "top" else b.y + b.h - hh
        rect = (b.x, y, b.x + b.w, y + hh)
    d = ImageDraw.Draw(layer)
    d.rectangle((rect[0], rect[1], rect[2] - 1, rect[3] - 1), fill=b.fill + (255,))
    if r.text <= 0.01:
        return
    # content (text, logo) on its own layer: faded, slid from the growth edge, clipped to the box
    cw, ch = b.w, b.h
    tl = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    td = ImageDraw.Draw(tl)
    if b.logo:
        pad = int(ch * 0.08)
        lg = logo_img(str(b.logo), ch - 2 * pad)
        tl.alpha_composite(lg, (pad, pad))
    for t in b.texts:
        f = font(t.size)
        cap = f.getbbox("0")[3] - f.getbbox("0")[1]
        base = ch * t.dy + cap / 2
        if t.fixed:
            cell = f.getbbox("0")[2]
            colon = f.getbbox(":")[2]
            tw = sum(colon if c in ":/" else cell for c in t.s)
            x = cw / 2 - tw / 2
            for c in t.s:
                cwid = colon if c in ":/" else cell
                td.text((x + cwid / 2, base), c, font=f, fill=t.color + (255,), anchor="ms")
                x += cwid
        else:
            td.text((cw / 2, base), t.s, font=f, fill=t.color + (255,), anchor="ms")
    a = np.asarray(tl).copy()
    a[..., 3] = (a[..., 3] * r.text).astype(np.uint8)
    tl = Image.fromarray(a)
    dx = {"left": -r.slide, "right": r.slide, "top": 0, "bottom": 0}[b.edge]
    dy = {"bottom": r.slide, "top": -r.slide}.get(b.edge, 0)
    clip = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    clip.alpha_composite(tl, (int(round(dx)), int(round(dy))) if dx >= 0 and dy >= 0 else (0, 0))
    if dx < 0 or dy < 0:
        clip = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        clip.alpha_composite(tl.crop((int(round(-dx)) if dx < 0 else 0, int(round(-dy)) if dy < 0 else 0, cw, ch)), (0, 0))
    # only the part of the box that is out already
    vis = Image.new("L", (cw, ch), 0)
    ImageDraw.Draw(vis).rectangle((rect[0] - b.x, rect[1] - b.y, rect[2] - b.x - 1, rect[3] - b.y - 1), fill=255)
    ca = np.asarray(clip).copy()
    ca[..., 3] = (ca[..., 3].astype(np.uint16) * np.asarray(vis) // 255).astype(np.uint8)
    layer.alpha_composite(Image.fromarray(ca), (b.x, b.y))
