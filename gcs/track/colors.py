"""Jersey color per detection (port of colors.py): median Lab of the torso (below the head, above
the shorts, without the edges). Output: row (line in the detections file), L, a, b."""
import json
import time

import cv2
import numpy as np
import pandas as pd

from ..core import ffmpeg


def torso(img, x1, y1, x2, y2):
    w, h = x2 - x1, y2 - y1
    a, b = int(x1 + 0.28 * w), int(x2 - 0.28 * w)
    c, d = int(y1 + 0.22 * h), int(y1 + 0.50 * h)
    H, W = img.shape[:2]
    a, b, c, d = max(a, 0), min(b, W), max(c, 0), min(d, H)
    if b - a < 2 or d - c < 2:
        return None
    lab = cv2.cvtColor(img[c:d, a:b], cv2.COLOR_BGR2LAB)
    return np.median(lab.reshape(-1, 3), axis=0)


def run(game, min_conf=0.2, dest=None, limit=None, log=print, **_):
    df = pd.read_csv(game.path("detections"))
    df["row"] = np.arange(len(df))
    df = df[df.conf >= min_conf]
    by_frame = {f: g[["row", "x1", "y1", "x2", "y2"]].to_numpy() for f, g in df.groupby("frame")}
    periods = [(q["start_frame"], q["end_frame"])
               for q in json.loads(game.path("periods").read_text(encoding="utf-8"))["periods"]]
    if limit:
        periods = [(a, min(b, a + limit)) for a, b in periods]
    total = sum(b - a for a, b in periods)
    rows, done, t0, t_last = [], 0, time.perf_counter(), 0
    for a, b in periods:
        with ffmpeg.Reader(game.path("video"), start=a, count=b - a) as rd:
            for i, img in rd:
                for row, x1, y1, x2, y2 in by_frame.get(i, ()):
                    c = torso(img, x1, y1, x2, y2)
                    if c is not None:
                        rows.append((int(row), int(c[0]), int(c[1]), int(c[2])))
                done += 1
                now = time.perf_counter()
                if now - t_last > 30:
                    rate = done / (now - t0)
                    log(f"{done}/{total} frames ({done / total:.0%}), {rate:.0f} fps, "
                        f"about {(total - done) / rate / 60:.0f} min left")
                    t_last = now
    out = dest or game.path("colors")
    pd.DataFrame(rows, columns=["row", "L", "a", "b"]).to_csv(out, index=False)
    log(f"colors for {len(rows)} detections -> {out}")
