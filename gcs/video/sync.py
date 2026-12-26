"""Original vs game video sync check (#39). In the 2026-12-19 game the straightened game video
lost ~0.28 s at ~2248 s (not at a camera-file join), so everything rendered from the fisheye
original after that point was 0.28 s off from the data, clock and scoreboard.

The check matches the straightened original (same maps as "Straighten and crop", small size)
against the game video every STEP_S seconds, within +-SEARCH_S of the last offset; where two
neighbors differ by more than one original frame the jump is located by bisection (~1 s).
edit/sync.json: {"fps_src", "points": [[game-video s, offset s], ...], "jumps": [...]}; offset =
seconds the original runs ahead. Renders from the original add offset(t) (Source.frames)."""
import json

import cv2
import numpy as np

from ..core import ffmpeg
from . import lens as L

STEP_S, SEARCH_S, SMALL = 120.0, 0.8, (480, 270)


class Matcher:
    def __init__(self, game):
        st = game.settings()
        self.game = game
        src = game.path("original")
        info = ffmpeg.probe(src)
        self.sfps = info["fps"]
        self.gfps = ffmpeg.fps(game.path("video"))
        p = L.get(st["camera"], game.config)
        u = st.get("undistort") or {}
        from .prepare import out_size
        ow, oh = out_size(st, info["width"])
        m1, m2 = L.undistort_maps(p, info["width"], info["height"], ow, oh, u.get("balance", 1.0),
                                  u.get("rotate_deg", 0.0), u.get("zoom", 1.0), u.get("vpos", 0.5))
        fx, fy = cv2.convertMaps(m1, m2, cv2.CV_32FC1)
        self.mx = cv2.resize(fx, SMALL, interpolation=cv2.INTER_AREA)
        self.my = cv2.resize(fy, SMALL, interpolation=cv2.INTER_AREA)

    def small(self, img, straighten=False):
        if straighten:
            img = cv2.remap(img, self.mx, self.my, cv2.INTER_AREA)
        else:
            img = cv2.resize(img, SMALL, interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return g - cv2.GaussianBlur(g, (0, 0), 8)          # structure, not exposure

    def offset(self, t, centre=0.0, search=SEARCH_S):
        """(offset s, quality): original frame best matching the game frame at t"""
        gf = int(round(t * self.gfps))
        ref = self.small(ffmpeg.frame(self.game.path("video"), gf))
        s0 = int(round((gf / self.gfps + centre) * self.sfps))
        n = int(round(search * self.sfps))
        errs = []
        with ffmpeg.Reader(self.game.path("original"), start=max(0, s0 - n), count=2 * n + 1) as rd:
            for f, img in rd:
                errs.append((float(np.mean(np.abs(self.small(img, True) - ref))), f))
        if not errs:
            return None, 0.0
        e = np.array([x[0] for x in errs])
        k = int(e.argmin())
        q = float((np.median(e) - e[k]) / (np.median(e) + 1e-6))      # how distinct the minimum is
        return round(errs[k][1] / self.sfps - gf / self.gfps, 4), q


def run(game, log=print, step_s=STEP_S, **_):
    m = Matcher(game)
    dur = ffmpeg.probe(game.path("video"))["duration"]
    ts = list(np.arange(5.0, dur - 5.0, step_s)) + [dur - 6.0]
    pts, cur = [], 0.0
    for t in ts:
        off, q = m.offset(t, cur)
        if off is None or q < 0.02:
            log(f"  {t:7.1f} s: no clear match (static picture?)")
            continue
        pts.append([round(float(t), 2), off, round(q, 3)])
        cur = off
        log(f"  {t:7.1f} s: original {off:+.3f} s")
    one = 1.5 / m.sfps
    jumps, out = [], []
    for a, b in zip(pts[:-1], pts[1:]):
        out.append(a)
        if abs(b[1] - a[1]) > one:            # bisect to ~1 s
            lo, hi, olo = a[0], b[0], a[1]
            while hi - lo > 1.0:
                mid = (lo + hi) / 2
                o, q = m.offset(mid, olo, search=abs(b[1] - a[1]) + 0.2)
                if o is None:
                    break
                if abs(o - olo) <= one:
                    lo = mid
                else:
                    hi = mid
            jumps.append({"at": round(hi, 2), "from": a[1], "to": b[1]})
            out.append([round(lo, 2), a[1], 1.0])
            out.append([round(hi, 2), b[1], 1.0])
            log(f"  jump of {b[1] - a[1]:+.3f} s at {hi:.1f} s (the game video lost / gained frames)")
    if pts:
        out.append(pts[-1])
    game.write_json("sync", {"fps_src": m.sfps, "points": out, "jumps": jumps,
                             "note": "offset = seconds the fisheye original runs ahead of the game video"})
    big = max((abs(p[1]) for p in out), default=0)
    log(f"sync: {len(out)} points, {len(jumps)} jump(s), largest offset {big:.2f} s"
        + (" (renders from the original correct it)" if big > 1 / m.sfps else " (in sync)"))


def offset_fn(game):
    """offset(t) in seconds (piecewise constant between check points, step at a found jump);
    0 when the check has not run"""
    if not game.exists("sync"):
        return lambda t: 0.0
    pts = json.loads(game.path("sync").read_text(encoding="utf-8")).get("points") or []
    if not pts:
        return lambda t: 0.0
    T = np.array([p[0] for p in pts])
    O = np.array([p[1] for p in pts])

    def f(t):
        k = int(np.clip(np.searchsorted(T, t, side="right") - 1, 0, len(T) - 1))
        if k + 1 < len(T) and abs(O[k + 1] - O[k]) < 0.02:      # drift: interpolate
            return float(np.interp(t, T, O))
        return float(O[k])
    return f
