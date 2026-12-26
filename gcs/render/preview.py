"""Tracking preview (the old render_tracks.py): the game video with a marker per player (purple
triangle above the head, the number above it; opponents a gray triangle; referees and unlabeled
tracks hidden when there are labels), zoomed past the black borders, 1920 x 1080, with sound.
With ids=True every track shows its id instead (for checking the tracking)."""
import json

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from ..core import ffmpeg
from ..core.settings import game_fps
from ..ids import labels as LB
from .overlay import font

PURPLE, GREY, WHITE = (74, 29, 113), (150, 150, 150), (255, 255, 255)


def run(game, dest, range=(0, 60), ids=False, quality="web", log=print, **_):
    fps = game_fps(game)
    start, dur = range
    f0, n = int(start * fps), int(dur * fps)
    tr = pd.read_csv(game.path("tracks"), usecols=["frame", "track_id", "x1", "y1", "x2", "y2"])
    tr = tr[tr.frame.between(f0, f0 + n - 1)]
    lab = {}
    if game.exists("labels") and not ids:
        labels, splits = LB.load(game.path("labels"))
        tr = LB.apply_splits(tr, splits)
        lab = labels
    by_f = {f: d for f, d in tr.groupby("frame")}
    info = ffmpeg.probe(game.path("video"))
    crop = tuple(json.loads(game.path("crop").read_text())["crop"]) if game.exists("crop") else (0, 0, info["width"], info["height"])
    sx, sy = 1920 / crop[2], 1080 / crop[3]
    h_ref = float((tr.y2 - tr.y1).quantile(0.9)) if len(tr) else 100.0
    with ffmpeg.Reader(game.path("video"), start=f0, count=n, crop=crop, size=(1920, 1080)) as rd, \
            ffmpeg.Writer(dest, 1920, 1080, fps, quality=quality) as w:
        for f, img in rd:
            im = Image.fromarray(img[..., ::-1].copy())
            dr = ImageDraw.Draw(im)
            for r in by_f.get(f, pd.DataFrame()).itertuples():
                txt = str(r.track_id) if ids else lab.get(int(r.track_id))
                if not ids and (txt is None or txt == "rr"):
                    continue
                color = GREY if txt == "00" else PURPLE
                s = max(0.8, min(1.0, (r.y2 - r.y1) / h_ref))     # output pixels; never below 80 %
                cx, top = ((r.x1 + r.x2) / 2 - crop[0]) * sx, (r.y1 - crop[1]) * sy
                wt, ht = 18 * s, 14 * s
                tip = top - 6 * s
                dr.polygon([(cx - wt / 2, tip - ht), (cx + wt / 2, tip - ht), (cx, tip)], fill=color, outline=WHITE)
                if txt and txt != "00":
                    fnt = font(int(24 * s), "Bold")
                    dr.text((cx, tip - ht - 4 * s), txt, font=fnt, fill=color, anchor="ms", stroke_width=1, stroke_fill=WHITE)
            w.write(np.asarray(im)[..., ::-1])
    ffmpeg.copy_audio(dest, game.path("video"), [(f0, f0 + n)], fps)
    log(f"preview {dur} s from {start} s -> {dest}")
