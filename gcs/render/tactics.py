"""Tactics clips (#38): up to 1 min of game time for tactics analysis, rendered from the fisheye
original through the virtual camera, with floor-projected player rings, lines (+ distances), a
shaded polygon, markers above the heads, a ball tail, slow motion / freeze frames, and an optional
tactics board (inset or board only). Port of the ad hoc tactics_clip.py whose look the user
approved on 2026-12-23 (stereographic whole-rink view, floor overlays covering the markings).

Clips are set up in the Tactics clips editor (edit/tactics.json: {"clips": [spec, ...]}); spec
keys (times in clip seconds from "start"):
  "name", "start": <game-video s>, "length": 10 (<= 60),
  "view": {"mode": "static", "look": [x_m, y_m], "fov": 60} | {"mode": "pan"} |
          {"mode": "full", "projection": "stereo"},
  "speed": [[a, b, 0.5], ...], "freeze": [[t, seconds], ...],
  "overlays": [{"type": "players", "from": a, "to": b, "own": "all" | ["15", ...], "opp": true,
                "rings": true, "markers": true, "marker_size": "regular" | "large" (0.5.6)},
               {"type": "lines", "from": a, "to": b, "pairs": [["15", "91"], ...], "distances": true},
               {"type": "area", "from": a, "to": b, "players": ["15", "91", "98"], "distances": true},
               {"type": "ball", "from": a, "to": b, "tail": 0.6}, ...]   (0.3.1: each overlay has
  its own time and content; older clips with own / lines / polygon / shapes_when are converted),
  "output": "video" | "inset" | "board", "board_pos": "top" | "top-left" | "top-right" | "bottom-left" |
  "bottom" | "bottom-right" (where the inset board sits, 0.3.2), "scoreboard": false (0.3.2: the
  full-game video's scoreboard, top left), "lang": "de", "style": {...} (see STYLE)
Floor mask: overlays are painted where the pixel has the floor color or matches the empty-hall
background (players cut out of 40 sample frames), so players stand on top and the markings are
covered; the background is kept registered to each frame (camera vibration / sag check).
"""
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d

from ..core import ffmpeg
from . import overlay as O
from .camera import Camera, Params, angles, rotation
from .reel import ball_rays

L_, W_ = 40.0, 20.0
OFPS = 50
SIZE = (1920, 1080)
MARKER_LARGE = 1.35     # 0.5.6: overlay "marker_size": "large" (default "regular" = 1)

STYLE = {
    "own": "#4a1d71", "opp": None,          # None: the opponent's color from the settings
    "ring_r": 0.55, "ring_w": 0.10, "ring_fill": 0.22, "ring_alpha": 0.95,
    "line_w": 0.10, "line_alpha": 0.9, "poly_alpha": 0.35,
    "marker": 26, "floor_tol": 3.2, "tail_color": "#ffffff", "tail_width": 4, "tail_alpha": 0.6,
    "board_tail_color": "#282828",
    "fade": 0.3,
}
TAGS = {"de": {"freeze": "STANDBILD", "slow": "ZEITLUPE {p} %"},
        "en": {"freeze": "FREEZE", "slow": "SLOW MOTION {p} %"}}


def bgr(h):
    r, g, b = O.hex_rgb(h)
    return (b, g, r)


# ---------------------------------------------------------------------------- views
class Pin:
    """natural (pinhole) camera: pan / tilt / horizontal fov in the level frame"""
    def __init__(self, cam, pan, tilt, fov, size=SIZE):
        self.cam, self.size = cam, size
        self.R = rotation(pan, tilt, cam.frame)
        self.f = (size[0] / 2) / math.tan(fov / 2)
        self.args = (pan, tilt, fov)
        self._maps = None

    def project(self, rays):
        q = rays @ self.R.T
        z = np.maximum(q[:, 2:3], 1e-6)
        return q[:, :2] / z * self.f + np.array(self.size) / 2

    def render(self, img):
        if self._maps is None:
            W, H = self.size
            Kv = np.array([[self.f, 0, W / 2], [0, self.f, H / 2], [0, 0, 1.0]])
            self._maps = cv2.fisheye.initUndistortRectifyMap(self.cam.src.K, self.cam.src.D, self.R, Kv,
                                                             (W, H), cv2.CV_32FC1)
        return cv2.remap(img, *self._maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


class Cyl:
    """whole-rink view: cylindrical projection (pan linear across, vertical lines stay vertical)"""
    def __init__(self, cam, pan0, tan0, f, size=SIZE):
        self.cam, self.size, self.pan0, self.tan0, self.f = cam, size, pan0, tan0, f
        self._maps = None

    def project(self, rays):
        x0, d0, z0 = self.cam.frame
        a, b, c = rays @ x0, rays @ d0, rays @ z0
        W, H = self.size
        u = W / 2 + self.f * (np.arctan2(a, c) - self.pan0)
        v = H / 2 + self.f * (b / np.hypot(a, c) - self.tan0)
        return np.c_[u, v]

    def render(self, img):
        if self._maps is None:
            W, H = self.size
            x0, d0, z0 = self.cam.frame
            uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
            pan = self.pan0 + (uu - W / 2) / self.f
            tt = self.tan0 + (vv - H / 2) / self.f
            rays = (np.cos(pan)[..., None] * z0 + np.sin(pan)[..., None] * x0 + tt[..., None] * d0)
            pts, _ = cv2.fisheye.projectPoints(rays.reshape(-1, 1, 3), np.zeros(3), np.zeros(3),
                                               self.cam.src.K, self.cam.src.D)
            pts = pts.reshape(H, W, 2).astype(np.float32)
            self._maps = (pts[..., 0].copy(), pts[..., 1].copy())
        return cv2.remap(img, *self._maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


class Azi:
    """wide view as an azimuthal projection around a level-aimed axis: "stereo" (stereographic,
    shapes kept locally, least bending for wide angles) or "equi" (equidistant, like the lens)"""
    def __init__(self, cam, pan, tilt, f, kind="stereo", size=SIZE):
        self.cam, self.size, self.f, self.kind = cam, size, f, kind
        self.R = rotation(pan, tilt, cam.frame)
        self._maps = None

    def _r(self, th):
        return 2 * self.f * np.tan(th / 2) if self.kind == "stereo" else self.f * th

    def project(self, rays):
        q = rays @ self.R.T
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
        th = np.arccos(np.clip(q[:, 2], -1, 1))
        rr = np.hypot(q[:, 0], q[:, 1])
        r = self._r(th)
        sc = np.where(rr > 1e-9, r / np.maximum(rr, 1e-9), 0)
        return np.c_[q[:, 0] * sc, q[:, 1] * sc] + np.array(self.size) / 2

    def render(self, img):
        if self._maps is None:
            W, H = self.size
            uu, vv = np.meshgrid(np.arange(W) - W / 2.0, np.arange(H) - H / 2.0)
            r = np.hypot(uu, vv)
            th = 2 * np.arctan(r / (2 * self.f)) if self.kind == "stereo" else r / self.f
            ph = np.arctan2(vv, uu)
            q = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)
            rays = q @ self.R           # back to source-camera coordinates
            pts, _ = cv2.fisheye.projectPoints(rays.reshape(-1, 1, 3), np.zeros(3), np.zeros(3),
                                               self.cam.src.K, self.cam.src.D)
            pts = pts.reshape(H, W, 2).astype(np.float32)
            self._maps = (pts[..., 0].copy(), pts[..., 1].copy())
        return cv2.remap(img, *self._maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def _dims(cam):
    from ..core.geometry import dims
    return dims(cam.game)


def full_view_azi(cam, kind="stereo", size=SIZE):
    D = _dims(cam)
    P = np.array([[x, y, z] for x in np.linspace(0, D.L, 9) for y in (0, D.W) for z in (0, 2.0)], float)
    r = cam.world_rays(P)
    pa, ti = angles(r, cam.frame)
    pc, tc = (pa.max() + pa.min()) / 2, (ti.max() + ti.min()) / 2
    v = Azi(cam, pc, tc, 1.0, kind, size)
    for _ in range(3):              # fit, then re-center on the projected extent
        xy = v.project(r) - np.array(size) / 2
        f = min(size[0] * 0.495 / np.abs(xy[:, 0]).max(), size[1] * 0.45 / np.abs(xy[:, 1]).max())
        v = Azi(cam, pc, tc, f, kind, size)
        xy = v.project(r) - np.array(size) / 2
        dy = (xy[:, 1].max() + xy[:, 1].min()) / 2 / f
        tc += dy * (0.5 if kind == "stereo" else 1.0)
        v = Azi(cam, pc, tc, f, kind, size)
    # keep the fisheye picture's edge (black) out of the bottom rows: tilt up until it is
    W, H = size
    for _ in range(40):
        bottom = np.c_[np.linspace(0, W - 1, 64), np.full(64, H - 1.0)]
        th = 2 * np.arctan(np.hypot(*(bottom - [W / 2, H / 2]).T) / (2 * v.f)) if kind == "stereo" \
            else np.hypot(*(bottom - [W / 2, H / 2]).T) / v.f
        ph = np.arctan2(bottom[:, 1] - H / 2, bottom[:, 0] - W / 2)
        q = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1) @ v.R
        uv, _ = cv2.fisheye.projectPoints(q.reshape(-1, 1, 3), np.zeros(3), np.zeros(3),
                                          cam.src.K, cam.src.D)
        uv = uv.reshape(-1, 2)
        if (q[:, 2] > 0).all() and (uv[:, 1] < cam.src.H - 2).all() and (uv[:, 0] > 1).all() \
                and (uv[:, 0] < cam.src.W - 2).all():          # bottom row inside the recording
            break
        tc -= np.deg2rad(0.5)
        v = Azi(cam, pc, tc, v.f, kind, size)
    return v


def full_view(cam):
    D = _dims(cam)
    P = np.array([[x, y, z] for x in np.linspace(0, D.L, 9) for y in (0, D.W) for z in (0, 2.0)]
                 + [[0, D.GY, 2.0], [D.L, D.GY, 2.0]], float)
    r = cam.world_rays(P)
    x0, d0, z0 = cam.frame
    pa = np.arctan2(r @ x0, r @ z0)
    tt = (r @ d0) / np.hypot(r @ x0, r @ z0)
    W, H = SIZE
    f = min(W * 0.96 / (pa.max() - pa.min()), H * 0.9 / (tt.max() - tt.min()))
    return Cyl(cam, (pa.max() + pa.min()) / 2, (tt.max() + tt.min()) / 2, f)


def static_view(cam, look, fov):
    r = cam.world_rays(np.array([[look[0], look[1], 0.0]]))
    pa, ti = angles(r, cam.frame)
    return Pin(cam, float(pa[0]), float(ti[0]), math.radians(fov))


# ---------------------------------------------------------------------------- data
class Positions:
    def __init__(self, game, cam, f0, f1, gfps):
        from ..data.players import off_bench
        pl = pd.read_csv(game.path("players"))
        pl = off_bench(pl[(pl.frame >= f0) & (pl.frame <= f1)]).copy()
        pl["player"] = pl.player.astype(str)
        self.team, self.tr, self.height, self.head = {}, {}, {}, {}
        Ku = cam.Ku
        for (p, team), d in pl.groupby(["player", "team"]):
            d = d.drop_duplicates("frame").sort_values("frame")
            fr = d.frame.to_numpy()
            x, y = d.x_m.to_numpy(float).copy(), d.y_m.to_numpy(float).copy()
            run = np.r_[0, np.cumsum(np.diff(fr) > gfps)]     # smooth each continuous run
            for k in np.unique(run):
                m = run == k
                if m.sum() > 3:
                    x[m], y[m] = gaussian_filter1d(x[m], 1.5), gaussian_filter1d(y[m], 1.5)
            self.tr[p] = (fr, x, y)
            self.team[p] = team
            # head: top center of the box (game-video pixels) as a camera ray, smoothed like the feet
            uv = np.c_[(d.x1 + d.x2).to_numpy(float) / 2, d.y1.to_numpy(float), np.ones(len(d))]
            hr = uv @ np.linalg.inv(Ku).T
            for k in np.unique(run):
                m = run == k
                if m.sum() > 3:
                    hr[m] = gaussian_filter1d(hr[m], 2.0, axis=0)
            self.head[p] = hr
            # body height (m) from the boxes: box height / pixels per vertical meter there
            P0 = np.c_[x, y, np.zeros(len(x))]
            a = cam.world_rays(P0) @ Ku.T
            b = cam.world_rays(P0 + [0, 0, 1.0]) @ Ku.T
            dv = a[:, 1] / a[:, 2] - b[:, 1] / b[:, 2]
            h = (d.y2 - d.y1).to_numpy(float) / np.maximum(dv, 1e-6)
            self.height[p] = float(np.clip(np.nanmedian(h), 1.3, 2.0)) if np.isfinite(h).any() else 1.7
        self.gfps = gfps

    def head_at(self, p, gf):
        fr, hr = self.tr[p][0], self.head[p]
        return np.array([np.interp(gf, fr, hr[:, c]) for c in range(3)])

    def at(self, p, gf):
        if p not in self.tr:
            return None
        fr, x, y = self.tr[p]
        i = np.searchsorted(fr, gf)
        if i == 0:
            return (x[0], y[0]) if gf >= fr[0] - 0.5 else None
        if i >= len(fr):
            return (x[-1], y[-1]) if gf <= fr[-1] + 0.5 else None
        if fr[i] - fr[i - 1] > self.gfps:                # a gap of more than 1 s: not shown
            return None
        w = (gf - fr[i - 1]) / (fr[i] - fr[i - 1])
        return (x[i - 1] + w * (x[i] - x[i - 1]), y[i - 1] + w * (y[i] - y[i - 1]))


class Ball:
    def __init__(self, game, f0, f1):
        path = game.path("ball_flight") if game.exists("ball_flight") else game.path("ball_path")
        b = pd.read_csv(path)
        b = b[(b.frame >= f0) & (b.frame <= f1)]
        self.fr = b.frame.to_numpy()
        self.P = np.nan_to_num(np.c_[b.x_m, b.y_m, b.z if "z" in b else np.zeros(len(b))])

    def tail(self, gf, secs, gfps):
        """[(x, y, z)] from gf - secs to gf, split at gaps; the last point interpolated at gf"""
        m = (self.fr >= gf - secs * gfps) & (self.fr <= gf + 1)
        fr, P = self.fr[m], self.P[m]
        if len(fr) == 0:
            return []
        pieces, cur = [], [0]
        for i in range(1, len(fr)):
            if fr[i] - fr[i - 1] > 3:
                pieces.append(cur)
                cur = []
            cur.append(i)
        pieces.append(cur)
        out = []
        for pc in pieces:
            f, Q = fr[pc], P[pc]
            keep = f <= gf
            if (~keep).any() and keep.any():
                j = np.argmax(~keep)
                w = (gf - f[j - 1]) / (f[j] - f[j - 1])
                Q = np.r_[Q[keep], [Q[j - 1] + w * (Q[j] - Q[j - 1])]]
                f = np.r_[f[keep], gf]
            else:
                Q, f = Q[keep], f[keep]
            if len(Q):
                out.append((f, Q))
        return out


def sync_offset(game, cam, t, cache):
    """seconds the fisheye original runs ahead of the game video at game-video second t (the
    game video lost ~0.28 s at ~2248 s in the 2026-12-19 game, bug 39): best match of the
    straightened original against the game video, +-0.8 s; cached per second"""
    key = f"{t:.0f}"
    c = json.loads(cache.read_text()) if cache.exists() else {}
    if key in c:
        return c[key]
    info = ffmpeg.probe(game.path("video"))
    W, H = info["width"], info["height"]
    m1, m2 = cv2.fisheye.initUndistortRectifyMap(cam.src.K, cam.src.D, np.eye(3), cam.Ku, (W, H), cv2.CV_32FC1)
    small = lambda im: cv2.cvtColor(cv2.resize(im, (480, 270), interpolation=cv2.INTER_AREA),
                                    cv2.COLOR_BGR2GRAY).astype(np.float32)
    gfps = ffmpeg.fps(game.path("video"))
    gf = int(round(t * gfps))
    ref = small(ffmpeg.frame(game.path("video"), gf))
    s0 = int(round(gf / gfps * cam.src_fps))
    n = int(0.8 * cam.src_fps)
    best = []
    with ffmpeg.Reader(game.path("original"), start=s0 - n, count=2 * n + 1) as rd:
        for f, img in rd:
            best.append((float(np.mean(np.abs(small(cv2.remap(img, m1, m2, cv2.INTER_LINEAR)) - ref))), f - s0))
    off = min(best)[1] / cam.src_fps
    c[key] = off
    cache.write_text(json.dumps(c, indent=1))
    print(f"original vs game video at {t:.0f} s: {off:+.2f} s")
    return off


BG_TOL = (14, 7)    # Lab: lightness / color difference that still counts as "the background floor"


def background(game, cam, a, b, off, n=40):
    """player-free picture of the hall (fisheye original, half res): per-pixel median of n frames
    over the clip +-10 s, every tracked player's box cut out first (so a goalie standing still
    does not become "floor"); + a 'known' mask (enough player-free samples). Cached."""
    d = game.cache("tactics")
    f, fk = d / f"bg2_{a:.1f}_{b:.1f}.png", d / f"bg2_{a:.1f}_{b:.1f}_known.png"
    if f.exists() and fk.exists():
        return cv2.imread(str(f)), cv2.imread(str(fk), cv2.IMREAD_GRAYSCALE)
    gfps = ffmpeg.fps(game.path("video"))
    lo, hi = max(0.0, a - 10), b + 10
    ts = np.linspace(lo, hi, n)
    want = {int(round((t + off) * cam.src_fps)): t for t in ts}
    pl = pd.read_csv(game.path("players"), usecols=["frame", "x1", "y1", "x2", "y2"])
    pl = pl[(pl.frame >= lo * gfps - 2) & (pl.frame <= hi * gfps + 2)]
    by = {k: g_ for k, g_ in pl.groupby("frame")}
    Kui = np.linalg.inv(cam.Ku)
    W2, H2 = cam.src.W // 2, cam.src.H // 2
    stack, valid = [], []
    for sf, img in ffmpeg.frames_at(game.path("original"), list(want), gap=1):
        img = cv2.resize(img, (W2, H2), interpolation=cv2.INTER_AREA)
        m = np.ones((H2, W2), np.uint8)
        boxes = by.get(int(round(want[sf] * gfps)))
        if boxes is not None:
            for r in boxes.itertuples():
                w, h = r.x2 - r.x1, r.y2 - r.y1
                x1, x2, y1, y2 = r.x1 - 0.25 * w, r.x2 + 0.25 * w, r.y1 - 0.1 * h, r.y2 + 0.15 * h
                e = np.r_[[[x, y1] for x in np.linspace(x1, x2, 5)], [[x2, y] for y in np.linspace(y1, y2, 5)],
                          [[x, y2] for x in np.linspace(x2, x1, 5)], [[x1, y] for y in np.linspace(y2, y1, 5)]]
                rays = np.c_[e, np.ones(len(e))] @ Kui.T
                uv, _ = cv2.fisheye.projectPoints(rays.reshape(-1, 1, 3), np.zeros(3), np.zeros(3),
                                                  cam.src.K, cam.src.D)
                cv2.fillPoly(m, [np.round(uv.reshape(-1, 2) / 2).astype(np.int32)], 0)
        stack.append(img)
        valid.append(m)
    stack, valid = np.stack(stack), np.stack(valid).astype(bool)
    med = np.empty(stack.shape[1:], np.uint8)
    known = np.zeros(stack.shape[1:3], np.uint8)
    for y in range(0, H2, 60):
        sv = stack[:, y:y + 60].astype(np.float32)
        vv = valid[:, y:y + 60]
        sv[~vv] = np.nan
        with np.errstate(all="ignore"):
            import warnings
            warnings.simplefilter("ignore")
            mm = np.nanmedian(sv, axis=0)
        plain = np.median(stack[:, y:y + 60], axis=0)
        cnt = vv.sum(0)
        mm = np.where(np.isnan(mm), plain, mm)
        med[y:y + 60] = mm.astype(np.uint8)
        known[y:y + 60] = np.where(cnt >= 6, 255, 0)
    full = cv2.resize(med, (cam.src.W, cam.src.H), interpolation=cv2.INTER_CUBIC)
    kfull = cv2.resize(known, (cam.src.W, cam.src.H), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(f), full)
    cv2.imwrite(str(fk), kfull)
    print(f"background from {len(stack)} frames (players cut out) -> {f}")
    return full, kfull


# ---------------------------------------------------------------------------- timeline
def timeline(sp):
    """output frames: dicts t (clip s), speed, freeze"""
    length = float(sp["length"])
    speeds = [tuple(map(float, s)) for s in sp.get("speed", [])]
    freezes = sorted(tuple(map(float, z)) for z in sp.get("freeze", []))
    out, t, fi = [], 0.0, 0
    while t < length - 1e-9:
        while fi < len(freezes) and freezes[fi][0] <= t + 1e-9:
            tf = freezes[fi][0]
            out += [{"t": tf, "speed": 0.0, "freeze": True}] * int(round(freezes[fi][1] * OFPS))
            fi += 1
        s = next((v for a, b, v in speeds if a - 1e-9 <= t < b), 1.0)
        out.append({"t": t, "speed": s, "freeze": False})
        t += s / OFPS
    return out


def overlays_of(sp):
    """the clip's overlays (0.3.1 format); older clip specs converted"""
    length = float(sp.get("length", 10))
    if "overlays" in sp:
        out = []
        for o in sp["overlays"]:
            o = dict(o)
            o["from"] = max(0.0, float(o.get("from", 0)))
            o["to"] = min(length, float(o.get("to", length)))
            if o["to"] >= o["from"]:
                out.append(o)
        return out
    when = sp.get("shapes_when", "always")
    if when == "always":
        wins = [(0.0, length)]
    elif when == "freeze":
        wins = [(float(t), float(t)) for t, _ in sp.get("freeze", [])]
    else:
        wins = [(float(a), min(length, float(b))) for a, b in when]
    out = []
    own = sp.get("own", "all")
    if own == "all" or own or sp.get("opp", True):
        out.append({"type": "players", "from": 0.0, "to": length, "own": own, "opp": sp.get("opp", True),
                    "rings": sp.get("rings", True), "markers": sp.get("markers", True)})
    for a, b in wins:
        if sp.get("lines"):
            out.append({"type": "lines", "from": a, "to": b, "pairs": sp["lines"], "distances": sp.get("distances", True)})
        if sp.get("polygon"):
            out.append({"type": "area", "from": a, "to": b, "players": sp["polygon"], "distances": sp.get("distances", True)})
    if sp.get("ball_tail", 0.6):
        out.append({"type": "ball", "from": 0.0, "to": length, "tail": sp.get("ball_tail", 0.6)})
    return out


def ramp(on, n):
    """0/1 per output frame -> alpha with n-frame fades"""
    on = np.asarray(on, float)
    a = np.zeros_like(on)
    v = 1.0 if len(on) and on[0] else 0.0     # on from the clip's first frame: no fade in
    for i, o in enumerate(on):
        v = min(1.0, v + 1 / n) if o else max(0.0, v - 1 / n)
        a[i] = v
    # fade in ends at the frame it turns on: shift so the shape is fully there when the freeze starts
    return a


# ---------------------------------------------------------------------------- drawing
def circle(c, r, n=48):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[c[0] + r * np.cos(t), c[1] + r * np.sin(t)]


def densify(poly, closed, step=0.4):
    pts = []
    m = len(poly) if closed else len(poly) - 1
    for i in range(m):
        a, b = np.asarray(poly[i]), np.asarray(poly[(i + 1) % len(poly)])
        k = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        pts += [a + (b - a) * j / k for j in range(k)]
    if not closed:
        pts.append(np.asarray(poly[-1]))
    return np.array(pts)


def floor_px(view, xy, z=0.0):
    xy = np.asarray(xy, float).reshape(-1, 2)
    P = np.c_[xy, np.full(len(xy), z)]
    return view.project(view.cam.world_rays(P))


class FloorModel:
    """the floor's color (Lab mean + covariance) from rink points away from the players"""
    def __init__(self, img, view, people, tol):
        D = _dims(view.cam)
        gx, gy = np.meshgrid(np.arange(0.5, D.L, 0.5), np.arange(0.5, D.W, 0.5))
        g = np.c_[gx.ravel(), gy.ravel()]
        if people:
            d = np.min(np.linalg.norm(g[:, None] - np.array(people)[None], axis=2), axis=1)
            g = g[d > 1.5]
        px = floor_px(view, g)
        H, W = img.shape[:2]
        ok = (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)
        px = px[ok].astype(int)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[px[:, 1], px[:, 0]].astype(np.float64)
        keep = np.ones(len(lab), bool)
        for _ in range(3):     # trim the colored lines / sticks out of the estimate
            mu, C = lab[keep].mean(0), np.cov(lab[keep].T) + np.eye(3)
            Ci = np.linalg.inv(C)
            dd = np.einsum("ij,jk,ik->i", lab - mu, Ci, lab - mu)
            keep = dd < 2.5 ** 2
        self.mu, self.Ci, self.tol = mu.astype(np.float32), Ci.astype(np.float32), tol
        print(f"floor Lab {mu.round(1)}, {keep.mean():.0%} of {len(lab)} samples kept")

    def _floor(self, lab):
        d = lab - self.mu
        return np.einsum("hwi,ij,hwj->hw", d, self.Ci, d) < self.tol ** 2

    def mask(self, img, box=None, bg=None, known=None, cover=True):
        """floor alpha in the box. With bg (the player-free floor, same view): where the floor
        markings are is decided on bg only (stable, no flicker at the lines); on the floor a pixel
        counts if it has the floor color OR matches bg (players match neither)"""
        x0, y0, x1, y1 = box or (0, 0, img.shape[1], img.shape[0])
        crop = img[y0:y1, x0:x1]
        hw = (max(1, crop.shape[1] // 2), max(1, crop.shape[0] // 2))
        small = cv2.resize(crop, hw, interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
        m = self._floor(lab)
        if bg is not None:
            blab = cv2.cvtColor(cv2.resize(bg[y0:y1, x0:x1], hw, interpolation=cv2.INTER_AREA),
                                cv2.COLOR_BGR2LAB).astype(np.float32)
            d = np.abs(lab - blab)
            same = (d[..., 0] < BG_TOL[0]) & (d[..., 1] < BG_TOL[1]) & (d[..., 2] < BG_TOL[1])
            if cover:      # paint over the floor markings too: anything that is the empty hall
                m = m | (same & (known[y0:y1, x0:x1][::2, ::2][:hw[1], :hw[0]] > 127) if known is not None else same)
            else:
                m = self._floor(blab) & (m | same)
        m = m.astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        m = cv2.resize(m, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_LINEAR)
        return cv2.GaussianBlur(m, (3, 3), 0).astype(np.float32) / 255.0


class Layer:
    """floor overlay: color + alpha, shapes overwrite each other (drawn back to front)"""
    def __init__(self, size, base):
        W, H = size
        self.col = np.empty((H, W, 3), np.uint8)
        self.col[:] = base
        self.a = np.zeros((H, W), np.uint8)
        self.box = [10 ** 9, 10 ** 9, -1, -1]

    def fill(self, px, color, alpha):
        if alpha <= 0 or len(px) < 3:
            return
        p = np.round(px * 16).astype(np.int32)
        cv2.fillPoly(self.col, [p], color, cv2.LINE_AA, shift=4)
        cv2.fillPoly(self.a, [p], int(round(alpha * 255)), cv2.LINE_AA, shift=4)
        b = self.box
        b[0], b[1] = min(b[0], px[:, 0].min()), min(b[1], px[:, 1].min())
        b[2], b[3] = max(b[2], px[:, 0].max()), max(b[3], px[:, 1].max())

    def composite(self, img, floor, bg=None, known=None, cover=True):
        H, W = img.shape[:2]
        x0, y0 = max(0, int(self.box[0]) - 4), max(0, int(self.box[1]) - 4)
        x1, y1 = min(W, int(self.box[2]) + 5), min(H, int(self.box[3]) + 5)
        if x1 <= x0 or y1 <= y0:
            return img
        A = self.a[y0:y1, x0:x1].astype(np.float32) / 255.0 * floor.mask(img, (x0, y0, x1, y1), bg, known, cover)
        A = A[..., None]
        reg = img[y0:y1, x0:x1].astype(np.float32)
        img[y0:y1, x0:x1] = (reg * (1 - A) + self.col[y0:y1, x0:x1].astype(np.float32) * A).astype(np.uint8)
        return img


def ring_quads(c, r, w, n=48):
    o, i = circle(c, r + w / 2, n), circle(c, r - w / 2, n)
    return [np.array([o[k], o[(k + 1) % n], i[(k + 1) % n], i[k]]) for k in range(n)]


def band(a, b, r, w):
    """floor rectangle from ring edge to ring edge, w wide; None if the rings overlap"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    n = np.linalg.norm(d)
    if n <= 2 * r + 0.05:
        return None
    d /= n
    p, q = a + d * r, b - d * r
    nrm = np.array([-d[1], d[0]]) * w / 2
    return densify([p + nrm, q + nrm, q - nrm, p - nrm], closed=True)


def order_ring(pts):
    c = np.mean(pts, 0)
    return sorted(range(len(pts)), key=lambda i: math.atan2(pts[i][1] - c[1], pts[i][0] - c[0]))


class Text:
    """all screen-space text of one frame, drawn with Pillow in one pass"""
    def __init__(self):
        self.items = []

    def add(self, s, xy, size, fill, anchor="ms", stroke=0, stroke_fill=(255, 255, 255), weight="Bold"):
        self.items.append((s, xy, size, fill, anchor, stroke, stroke_fill, weight))

    def draw(self, img):
        if not self.items:
            return img
        im = Image.fromarray(img)
        d = ImageDraw.Draw(im)
        for s, xy, size, fill, anchor, stroke, sf, wt in self.items:
            d.text(xy, s, font=O.font(int(size), wt), fill=fill, anchor=anchor, stroke_width=stroke,
                   stroke_fill=sf)
        return np.array(im)


def pill(img, txt, center, size, bg, fg, alpha=0.9):
    f = O.font(int(size))
    x0, y0, x1, y1 = f.getbbox(txt, anchor="mm")
    pad = size * 0.35
    a = (int(center[0] + x0 - pad), int(center[1] + y0 - pad * 0.8))
    b = (int(center[0] + x1 + pad), int(center[1] + y1 + pad * 0.8))
    sub = img[max(0, a[1]):b[1], max(0, a[0]):b[0]]
    if sub.size:
        sub[:] = (sub * (1 - alpha) + np.array(bg) * alpha).astype(np.uint8)
    T = Text()
    T.add(txt, (center[0], center[1]), size, fg, anchor="mm")
    return T.draw(img)


def marker(img, T, tip, label, color, s, size):
    w = size * s
    h = w * 0.8
    pts = np.array([[tip[0] - w / 2, tip[1] - h], [tip[0] + w / 2, tip[1] - h], tip], np.float32)
    p = np.round(pts * 16).astype(np.int32)
    cv2.fillPoly(img, [p], color, cv2.LINE_AA, shift=4)
    cv2.polylines(img, [p], True, (255, 255, 255), 1, cv2.LINE_AA, shift=4)
    if label:
        T.add(label, (tip[0], tip[1] - h - 6 * s), 26 * s, color[::-1], anchor="ms", stroke=2)


def draw_tail(img, pts_px, color, width=7, alpha=1.0):
    """tapered, fading tail ending at the last point"""
    n = len(pts_px)
    if n < 2:
        return img
    lay = np.zeros(img.shape[:2], np.uint8)
    for i in range(1, n):
        u = i / (n - 1)
        th = max(1, int(round(1 + (width - 1) * u)))
        cv2.line(lay, tuple(np.round(pts_px[i - 1]).astype(int)), tuple(np.round(pts_px[i]).astype(int)),
                 int(255 * alpha * (0.15 + 0.85 * u)), th, cv2.LINE_AA)
    A = lay.astype(np.float32)[..., None] / 255.0
    return (img * (1 - A) + np.array(color, np.float32) * A).astype(np.uint8)


# ---------------------------------------------------------------------------- tactics board
INK, LINE, GOAL_FILL = (31, 31, 31), (85, 85, 85), (187, 187, 187)


def board_base(Wpx, Hpx, k, ox, oy, D=None):
    from ..core.geometry import GOAL_DEPTH, LARGE
    D = D or LARGE
    L_, W_ = D.L, D.W
    img = np.full((Hpx, Wpx, 3), 255, np.uint8)

    def P(x, y):
        return (ox + x * k, oy + (W_ - y) * k)

    def Pi(x, y):
        return tuple(int(round(v)) for v in P(x, y))

    lw_b = max(2, int(round(4 * k / 44)))
    lw = max(1, int(round(2 * k / 44)))
    rp = int(round(1.0 * k))
    x0, y0 = Pi(0, W_)
    x1, y1 = Pi(L_, 0)
    for (a, b) in (((x0 + rp, y0), (x1 - rp, y0)), ((x0 + rp, y1), (x1 - rp, y1)),
                   ((x0, y0 + rp), (x0, y1 - rp)), ((x1, y0 + rp), (x1, y1 - rp))):
        cv2.line(img, a, b, INK, lw_b, cv2.LINE_AA)
    for c, ang in (((x0 + rp, y0 + rp), 180), ((x1 - rp, y0 + rp), 270),
                   ((x1 - rp, y1 - rp), 0), ((x0 + rp, y1 - rp), 90)):
        cv2.ellipse(img, c, (rp, rp), ang, 0, 90, INK, lw_b, cv2.LINE_AA)
    cv2.line(img, Pi(L_ / 2, 0), Pi(L_ / 2, W_), LINE, lw, cv2.LINE_AA)
    cv2.circle(img, Pi(L_ / 2, W_ / 2), max(2, int(0.15 * k)), LINE, -1, cv2.LINE_AA)
    for end in (0, 1):
        X = (lambda d: d) if end == 0 else (lambda d: L_ - d)
        hw = D.goal_w / 2
        for (xa, ya, xb, yb, fill) in (D.area(True) + (None,), D.crease(True) + (None,),
                                       (D.goal_line - GOAL_DEPTH, W_ / 2 - hw, D.goal_line, W_ / 2 + hw, GOAL_FILL)):
            a, b = Pi(min(X(xa), X(xb)), yb), Pi(max(X(xa), X(xb)), ya)
            if fill:
                cv2.rectangle(img, a, b, fill, -1, cv2.LINE_AA)
            cv2.rectangle(img, a, b, LINE, lw, cv2.LINE_AA)
    return img, P


class Board:
    def __init__(self, Wpx, Hpx, k, ox, oy, D=None):
        self.base, self.P = board_base(Wpx, Hpx, k, ox, oy, D)
        self.k = k

    def px(self, xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        return np.c_[[self.P(x, y) for x, y in xy]].reshape(-1, 2)

    def draw(self, st, S):
        img = self.base.copy()
        T = Text()
        k = self.k
        own_c, opp_c = bgr(S["own"]), bgr(S["opp"])
        lay = Layer((img.shape[1], img.shape[0]), own_c)
        for pg, av in st["polys"]:
            lay.fill(self.px(pg), own_c, S["poly_alpha"] * av)
        for a, b, av, _ in st["lines"]:
            bd = band(a, b, 0.55, 0.14)
            if bd is not None:
                lay.fill(self.px(bd), own_c, S["line_alpha"] * av)
        if lay.box[2] >= 0:
            A = lay.a.astype(np.float32)[..., None] / 255
            img = (img * (1 - A) + lay.col * A).astype(np.uint8)
        rad = max(5, int(round(0.55 * k)))
        for p, xy, team, ra, ma, *_ in st["people"]:
            c = tuple(int(round(v)) for v in self.P(*xy))
            cv2.circle(img, c, rad, own_c if team == "own" else opp_c, -1, cv2.LINE_AA)
            cv2.circle(img, c, rad, (255, 255, 255), 2 if rad >= 12 else 1, cv2.LINE_AA)
            if team == "own":
                T.add(p, (c[0], c[1]), rad * (1.25 if len(p) < 2 else 1.05), (255, 255, 255), anchor="mm")
        for f, Q in st["tail"]:
            img = draw_tail(img, self.px(Q[:, :2]), bgr(S["board_tail_color"]), max(2, int(k / 10)), 0.8 * st["tail_a"])
        if st["ball"] is not None:
            c = tuple(int(round(v)) for v in self.P(*st["ball"][:2]))
            cv2.circle(img, c, max(3, int(0.22 * k)), (30, 30, 30), -1, cv2.LINE_AA)
        img = T.draw(img)
        for a, b, av, dist in st["lines"]:
            if dist and av > 0.5:
                m = self.P(*((np.asarray(a) + np.asarray(b)) / 2))
                d = np.linalg.norm(np.asarray(a) - np.asarray(b))
                img = pill(img, f"{d:.1f} m".replace(".", ","), m, max(12, k * 0.45), (255, 255, 255),
                           tuple(own_c[::-1]))
        return img


# ---------------------------------------------------------------------------- main
class Painter:
    """0.5.0: the tactics overlays of one clip on the frames of the one video engine (reel.render):
    floor-projected rings / lines / areas (covering the markings), markers over the heads, the ball
    tail, distance pills, and the tactics board (inset or board only). clip: a clip of the one clip
    list (overlay times in game-video seconds); a, b: game-video seconds of its own time."""

    def __init__(self, game, cam, clip, size, a, b, off=0.0, grade=None, log=print):
        S = self.S = {**STYLE, **(clip.get("style") or {})}
        st = game.settings()
        S["opp"] = S["opp"] or (st.get("opponent") or {}).get("color") or "#8a8a8a"
        self.own_c, self.opp_c = bgr(S["own"]), bgr(S["opp"])
        self.cam, self.size, self.grade = cam, tuple(size), grade
        self.gfps = gfps = game.probe("video")["fps"]
        f0, f1 = int((a - 2) * gfps), int((b + 2) * gfps)
        self.pos = Positions(game, cam, f0, f1, gfps)
        self.ball = Ball(game, f0, f1)
        self.ovs = [dict(o) for o in clip.get("overlays") or [] if float(o.get("to", 0)) >= float(o.get("from", 0))]
        self.mode = clip.get("board") or "video"
        self.cover = clip.get("cover_markings", True)
        self.bg_src = background(game, cam, a, b, off) \
            if self.mode != "board" and self.ovs and clip.get("floor_bg", True) else None
        self.bg_key, self.bg = None, None
        self.floor, self.shifts = None, []
        W, H = self.size
        self.board = self.inset = None
        from ..core.geometry import dims
        D = dims(game)
        Lr, Wr = D.L, D.W
        if self.mode == "board":
            k = min(W * 0.875 / Lr, H * 0.78 / Wr)
            self.board = Board(W, H, k, (W - Lr * k) / 2, (H - Wr * k) / 2, D)
        elif self.mode == "inset":
            k = (14.0 if W >= 1300 else 12.0) * min(40.0 / Lr, 20.0 / Wr)
            mb = int(round(0.75 * k))
            bw, bh = int(Lr * k) + 2 * mb, int(Wr * k) + 2 * mb
            bpos, m = clip.get("board_pos") or "top", 16
            bx = {"left": m, "right": W - bw - m}.get(bpos.split("-")[-1], (W - bw) // 2)
            by = H - bh - m if bpos.startswith("bottom") else m
            self.inset = (Board(bw, bh, k, mb, mb, D), bx, by)

    def state(self, t, alphas):
        gf, pos, ball = t * self.gfps, self.pos, self.ball
        cache = {}

        def at(p):
            if p not in cache:
                cache[p] = pos.at(p, gf)
            return cache[p]
        people, lines, polys, tail, tail_a = {}, [], [], [], 0.0
        for o, av in zip(self.ovs, alphas):
            av = float(av)
            if av <= 0.01:
                continue
            ty = o.get("type")
            if ty == "players":
                own = o.get("own", "all")
                for p in pos.tr:
                    team = pos.team[p]
                    if not ((team == "own" and (own == "all" or p in own)) or (team == "opp" and o.get("opp", True))):
                        continue
                    xy = at(p)
                    if xy is None:
                        continue
                    e = people.setdefault(p, [xy, team, 0.0, 0.0, 1.0])
                    if o.get("rings", True):
                        e[2] = max(e[2], av)
                    if o.get("markers", True):
                        e[3] = max(e[3], av)
                        if o.get("marker_size") == "large":     # 0.5.6: "Large" triangle and number
                            e[4] = max(e[4], MARKER_LARGE)
            elif ty == "lines":
                for x, y in o.get("pairs", []):
                    wx, wy = at(str(x)), at(str(y))
                    if wx is not None and wy is not None:
                        lines.append((wx, wy, av, o.get("distances", True)))
            elif ty == "area":
                pl_ = [str(q) for q in o.get("players", [])]
                pts = [at(q) for q in pl_]
                if len(pl_) >= 3 and all(q is not None for q in pts):
                    od = order_ring(pts)
                    pg = [pts[j] for j in od]
                    polys.append((pg, av))
                    for j in range(len(pg)):
                        lines.append((pg[j], pg[(j + 1) % len(pg)], av, o.get("distances", True)))
            elif ty == "ball":
                tail, tail_a = ball.tail(gf, float(o.get("tail", 0.6)), self.gfps), av
        bnow = None
        if tail and abs(tail[-1][0][-1] - gf) < 0.01:
            bnow = tail[-1][1][-1]
        everyone = [xy for p in pos.tr if (xy := at(p)) is not None]
        return {"gf": gf, "people": [(p, *v) for p, v in people.items()], "lines": lines, "polys": polys,
                "tail": tail, "tail_a": tail_a, "ball": bnow if tail_a > 0 else None, "everyone": everyone}

    def frame(self, img, view, t, alphas):
        """the output picture (already rendered and graded by the engine) with the overlays"""
        s = self.state(t, alphas)
        if self.mode == "board":
            return self.board.draw(s, self.S)
        if len(alphas) and max(alphas) > 0.01:
            img = self.video(img, view, s)
        if self.inset:
            bd, bx, by = self.inset
            b = bd.draw(s, self.S)
            img[by:by + b.shape[0], bx:bx + b.shape[1]] = b
            cv2.rectangle(img, (bx - 1, by - 1), (bx + b.shape[1], by + b.shape[0]), (200, 200, 200), 1)
        return img

    def video(self, img, view, s):
        S, own_c, opp_c, cam, size = self.S, self.own_c, self.opp_c, self.cam, self.size
        bgv = kv = None
        if self.bg_src is not None:
            key = tuple(round(float(x), 5) for x in getattr(view, "args", ())) or id(view)
            if key != self.bg_key:
                bgv, kv = view.render(self.bg_src[0]), view.render(self.bg_src[1])
                if self.grade:
                    bgv = self.grade(bgv)
                self.bg_key, self.bg = key, (bgv, kv)
            bgv, kv = self.bg
            dx, dy = frame_shift(img, bgv)        # camera vibration / sag: keep the background registered
            self.shifts.append(math.hypot(dx, dy))
            if abs(dx) > 0.5 or abs(dy) > 0.5:
                Mt = np.float32([[1, 0, dx], [0, 1, dy]])
                bgv = cv2.warpAffine(bgv, Mt, size, borderMode=cv2.BORDER_REPLICATE)
                kv = cv2.warpAffine(kv, Mt, size, flags=cv2.INTER_NEAREST, borderValue=0)
        if self.floor is None:
            self.floor = FloorModel(img, view, s["everyone"], S["floor_tol"])
        r, rw = S["ring_r"], S["ring_w"]
        lay = Layer(size, own_c)
        for pg, av in s["polys"]:
            lay.fill(floor_px(view, densify(pg, True)), own_c, S["poly_alpha"] * av)
        for x, y, av, _ in s["lines"]:
            bd = band(x, y, r + rw / 2, S["line_w"])
            if bd is not None:
                lay.fill(floor_px(view, bd), own_c, S["line_alpha"] * av)
        for p, xy, team, ra, *_ in s["people"]:
            if ra <= 0:
                continue
            c = own_c if team == "own" else opp_c
            lay.fill(floor_px(view, circle(xy, r - rw / 2)), c, S["ring_fill"] * ra)
            for q in ring_quads(xy, r, rw):
                lay.fill(floor_px(view, q), c, S["ring_alpha"] * ra)
        img = lay.composite(img, self.floor, bgv, kv, self.cover)
        T = Text()
        for f_, Q in s["tail"]:
            px = view.project(cam.world_rays(Q))
            img = draw_tail(img, px, bgr(S["tail_color"]), S["tail_width"], S["tail_alpha"] * s["tail_a"])
        ms = []
        for p, xy, team, _, ma, mk in s["people"]:
            if ma < 0.5:
                continue
            foot = floor_px(view, [xy])[0]
            one = floor_px(view, [xy], 1.0)[0]
            head = view.project(self.pos.head_at(p, s["gf"])[None])[0]
            pxm = foot[1] - one[1]
            ms.append((foot[1], p, team, head - [0, 0.12 * pxm], pxm, mk))
        if ms:
            ref = np.median([m[4] for m in ms])
            for _, p, team, head, pxm, mk in sorted(ms, key=lambda m: m[0]):             # back first
                sc = float(np.clip((pxm / ref) ** 0.6, 0.8, 1.3)) * mk     # never below 80 % of its size
                marker(img, T, head, p if team == "own" else "", own_c if team == "own" else opp_c, sc, S["marker"])
        img = T.draw(img)
        for x, y, av, dist in s["lines"]:
            if dist and av > 0.5:
                m = floor_px(view, [(np.asarray(x) + np.asarray(y)) / 2])[0]
                d = np.linalg.norm(np.asarray(x) - np.asarray(y))
                img = pill(img, f"{d:.1f} m".replace(".", ","), m, 24, (222, 235, 238), own_c[::-1], 0.9 * av)
        return img


def render_clip(game, sp, dest, still=None, log=print):
    """a tactics clip spec of 0.3.x / 0.4.0 (clip seconds) through the one video engine; still:
    one PNG at that clip second"""
    from ..core.clipset import from_tactics
    from . import reel
    c = from_tactics(game, sp)
    if still is not None:
        return reel.still(game, c, "16:9", float(sp["start"]) + float(still), dest, log=log)
    return reel.single_clip(game, dest, clip=c, scoreboard=bool(sp.get("scoreboard")), scorer=False, log=log)


def frame_shift(img, bg):
    """(dx, dy) px that moves the background onto the frame: phase correlation of the upper half
    (hall structure, few players), half resolution"""
    h = img.shape[0] // 2
    a = cv2.cvtColor(cv2.resize(img[:h], None, fx=0.5, fy=0.5), cv2.COLOR_BGR2GRAY).astype(np.float32)
    b = cv2.cvtColor(cv2.resize(bg[:h], None, fx=0.5, fy=0.5), cv2.COLOR_BGR2GRAY).astype(np.float32)
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(b, a, win)
    if resp < 0.05 or abs(dx) > 20 or abs(dy) > 20:
        return 0.0, 0.0
    return 2 * dx, 2 * dy


def load_clips(game):
    if not game.exists("tactics"):
        return []
    return json.loads(game.path("tactics").read_text(encoding="utf-8")).get("clips", [])


def export(game, dest, clip=None, output=None, scoreboard=None, board_pos=None, log=print, clip_spec=None, **_):
    """media export: one clip (index or name; default the first) to dest (.mp4); output, scoreboard
    and board_pos override the clip's settings. clip_spec: the clip itself (a data file of the low
    data mode)"""
    clips = [clip_spec] if clip_spec is not None else load_clips(game)
    if not clips:
        raise ValueError("no tactics clip set up yet (Media export › Tactics clip › Edit)")
    if clip_spec is not None:
        c = clip_spec
    elif clip is None or clip == "":
        c = clips[0]
    elif str(clip).isdigit() and int(clip) < len(clips):
        c = clips[int(clip)]
    else:
        m = [x for x in clips if x.get("name") == clip]
        if not m:
            raise ValueError(f"no tactics clip {clip!r}")
        c = m[0]
    if output:
        c = {**c, "output": output}
    if scoreboard is not None and scoreboard != "":
        c = {**c, "scoreboard": scoreboard in (True, "true", "yes", 1)}
    if board_pos:
        c = {**c, "board_pos": board_pos}
    d = Path(dest)
    if d.suffix.lower() != ".mp4":
        d = d / f"{c.get('name') or 'tactics'}.mp4"
    return render_clip(game, c, d, log=log)        # 0.5.0: through the one video engine
