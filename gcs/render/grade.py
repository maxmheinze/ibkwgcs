"""Color correction of the camera picture in every video export (#26, from the ad hoc
grade_edit.py the user approved): white balance (gains), temperature, tint, exposure, black point,
gamma, contrast, saturation. Stored per game in edit/grade.json (Game settings > Export look >
Color); applied to each camera frame before scoreboard / markers are drawn."""
import json

import numpy as np

DEFAULT = {"gain": [1.0, 1.0, 1.0], "temp": 0.0, "tint": 0.0, "exposure": 0.0, "black": 0.0,
           "gamma": 1.0, "contrast": 1.0, "saturation": 1.0}


def gains(g):
    """per-channel multipliers (R, G, B) from white balance + temperature + tint + exposure"""
    r, gg, b = g["gain"]
    t, m = g["temp"], g["tint"]
    e = 2.0 ** g["exposure"]
    return np.array([r * (1 + 0.2 * t) * e, gg * (1 - 0.2 * m) * e, b * (1 - 0.2 * t) * e])


def luts(g):
    """3 x 256 tables (R, G, B), same formula as the page's JS"""
    x = np.arange(256) / 255.0
    out = []
    for k in gains(g):
        v = np.clip((x * k - g["black"]) / (1 - g["black"]), 0, 1) ** (1 / g["gamma"])
        v = np.clip(0.5 + (v - 0.5) * g["contrast"], 0, 1)
        out.append(np.round(v * 255).astype(np.uint8))
    return np.stack(out)


class Grader:
    """BGR uint8 image -> graded (LUT per channel, then saturation around the luma)"""

    def __init__(self, g):
        import cv2
        self.cv2 = cv2
        r, gg, b = luts(g)
        self.lut = np.stack([b, gg, r], 1).reshape(256, 1, 3)
        self.sat = float(g["saturation"])
        self.identity = g == DEFAULT

    def __call__(self, img):
        if self.identity or img is None:
            return img
        cv2 = self.cv2
        img = cv2.LUT(img, self.lut)
        if self.sat != 1.0:
            gray = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            img = cv2.addWeighted(img, self.sat, gray, 1 - self.sat, 0)
        return img


def _file(game):
    if game.exists("grade"):
        try:
            return json.loads(game.path("grade").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return {}


def load(game, cam="main"):
    """the color setting of one camera: "main" = the top-level keys of edit/grade.json (as
    before), others under "cameras" (each extra camera has its own white balance)"""
    d = _file(game)
    g = dict(DEFAULT)
    if cam == "main":
        g.update({k: v for k, v in d.items() if k in DEFAULT})
    else:
        g.update((d.get("cameras") or {}).get(cam) or {})
    return g


def save(game, g, cam="main"):
    from ..core.layout import write_json
    d = _file(game)
    if cam == "main":
        d.update(clean(g))
    else:
        d.setdefault("cameras", {})[cam] = clean(g)
    write_json(game.path("grade"), d)


def clean(g):
    return {k: ([float(v) for v in g[k]] if k == "gain" else float(g[k])) for k in DEFAULT}


def of(game, cam="main"):
    return Grader(load(game, cam))


def cameras(game):
    """the cameras of this game that have pictures: main, plus the extra camera when set up"""
    from ..core.layout import CamView, extra_cameras
    out = ["main"]
    for c in extra_cameras(game):
        g = CamView(game, c["id"])
        if g.exists("alt_sync") and g.exists("alt_video"):
            out.append(c["id"])
    return out


def alt_spans(game, cam="alt"):
    from ..core.layout import CamView
    from ..render.camera import AltRig
    return AltRig(CamView(game, cam)).cover()


def still_times(game, n=8, cam="main"):
    """n game-video seconds spread over the running clock (or the periods / the video); for an
    extra camera only where it recorded"""
    from ..clock.model import GameClock
    try:
        clock = GameClock.of(game)
        fps = clock.fps
        spans = [(a, b) for q in clock.periods for a, b, _ in q["running"] if b - a > 10 * fps]
    except Exception:          # noqa: BLE001  no clock yet
        from ..core import ffmpeg
        fps = 25.0
        dur = ffmpeg.probe(game.path("view") if game.exists("view") else game.path("video"))["duration"]
        spans = [(0, int(dur * fps))]
    if cam != "main":
        cov = [(a * fps, b * fps) for a, b in alt_spans(game, cam)]
        spans = [(max(a, c), min(b, d)) for a, b in spans for c, d in cov if min(b, d) - max(a, c) > 10 * fps] \
            or [(c + fps, d - fps) for c, d in cov]
    tot = sum(b - a for a, b in spans)
    want = [(k + 0.5) / n * tot for k in range(n)]
    out, acc = [], 0
    for a, b in spans:
        while want and want[0] < acc + (b - a):
            out.append(round((a + want.pop(0) - acc) / fps, 2))
        acc += b - a
    return out
