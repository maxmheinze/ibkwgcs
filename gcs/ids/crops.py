"""Material for identifying the players (ports of read_numbers.py, poc_crops.py and thumbs.py):

  reads   jersey number readings (EasyOCR, digits only) on the tracks of our team and the unclear
          ones, every 5th frame, at full resolution; resumable per chunk of 2000 frames
  crops   every 5th frame, every box of every track >= 1 s, resized to 160 x 80 (one memory-mapped
          array + index), the identification network's input
  thumbs  three crops per track (20 % / best reading or 50 % / 80 %), one JPEG per track, for the
          ID check galleries; resumable

    run(game, parts=("reads", "crops", "thumbs"))
"""
import os
import time

import cv2
import numpy as np
import pandas as pd

from ..core import ffmpeg, hw
from ..core.settings import game_fps

STEP = 5
H, W = 160, 80


# ---------------------------------------------------------------- number readings
def ocr_reader():
    import easyocr
    dev = hw.device()
    return easyocr.Reader(["en"], gpu=(dev if dev in ("mps", "cuda") else False), verbose=False)


def reads(game, teams=("us", "unclear"), min_h=60, torso_h=120, chunk=2000, window=None, log=print):
    team = pd.read_csv(game.path("team"))
    ids = set(team.track_id[team.team.isin(teams)])
    tr = pd.read_csv(game.path("tracks"), usecols=["frame", "track_id", "x1", "y1", "x2", "y2"])
    sel = tr[tr.track_id.isin(ids) & (tr.frame % STEP == 0) & ((tr.y2 - tr.y1) >= min_h)].sort_values("frame")
    if window:
        sel = sel[sel.frame.between(*window)]
    parts = game.cache("parts", "reads")
    chunks = sorted(set(sel.frame // chunk))
    todo = [c for c in chunks if not (parts / f"{c:05d}.csv").exists()]
    log(f"numbers: {len(sel)} boxes of {len(ids)} tracks; {len(chunks)} parts, {len(todo)} to do")
    if todo:
        reader = ocr_reader()
        by_frame = {f: g for f, g in sel.groupby("frame")}
        t0, done = time.time(), 0
        for c in todo:
            rows = []
            fr = sorted(f for f in by_frame if f // chunk == c)
            for f, im in ffmpeg.frames_at(game.path("video"), fr):
                for r in by_frame[f].itertuples():
                    x1, y1, x2, y2 = (int(v) for v in (r.x1, r.y1, r.x2, r.y2))
                    x1, y1 = max(0, x1), max(0, y1)
                    h = y2 - y1
                    torso = im[y1 + int(0.12 * h):y1 + int(0.62 * h), max(0, x1 - 2):min(im.shape[1], x2 + 2)]
                    if torso.shape[0] < 8 or torso.shape[1] < 4:
                        continue
                    s = torso_h / torso.shape[0]
                    big = cv2.resize(torso, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
                    res = reader.readtext(big, allowlist="0123456789", detail=1)
                    best = max(res, key=lambda q: q[2]) if res else None
                    rows.append((f, r.track_id, best[1] if best else "", round(float(best[2]), 3) if best else 0.0, h))
                    done += 1
            out = parts / f"{c:05d}.csv"
            pd.DataFrame(rows, columns=["frame", "track_id", "read", "conf", "h"]).to_csv(str(out) + ".tmp", index=False)
            os.replace(str(out) + ".tmp", out)
            rate = done / (time.time() - t0)
            left = int((sel.frame // chunk > c).sum())
            log(f"  numbers part {chunks.index(c) + 1}/{len(chunks)}: {rate:.1f} boxes/s, "
                f"about {left / max(rate, 1e-6) / 60:.0f} min left")
    d = pd.concat([pd.read_csv(x, dtype={"read": str}) for x in sorted(parts.glob("*.csv"))], ignore_index=True)
    d.to_csv(game.out("reads"), index=False)
    ok = d.read.fillna("").str.len().between(1, 2) & (d.conf >= 0.5)
    log(f"numbers: {len(d)} boxes, {ok.mean():.1%} read")


# ---------------------------------------------------------------- crops for the network
def crops(game, min_seconds=1.0, window=None, log=print):
    tr = pd.read_csv(game.path("tracks"), usecols=["frame", "track_id", "row", "x1", "y1", "x2", "y2"])
    n = tr.groupby("track_id").frame.transform("size")
    sel = tr[(n >= min_seconds * game_fps(game)) & (tr.frame % STEP == 0)].sort_values("frame")
    if window:
        sel = sel[sel.frame.between(*window)]
    sel = sel.reset_index(drop=True)
    log(f"crops: {len(sel)} boxes of {sel.track_id.nunique()} tracks")
    out = game.out("crops")
    tmp = out.with_name(out.stem + ".part.npy")
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(sel), H, W, 3))
    frames = sel.frame.to_numpy()
    starts = np.r_[0, np.flatnonzero(np.diff(frames)) + 1]
    ends = np.r_[starts[1:], len(sel)]
    at = {int(frames[s]): (s, e) for s, e in zip(starts, ends)}
    box = sel[["x1", "y1", "x2", "y2"]].to_numpy()
    for k, (f, im) in enumerate(ffmpeg.frames_at(game.path("video"), at)):
        s, e = at[f]
        for i in range(s, e):
            x1, y1 = max(0, int(box[i, 0])), max(0, int(box[i, 1]))
            x2, y2 = min(im.shape[1], int(box[i, 2])), min(im.shape[0], int(box[i, 3]))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            arr[i] = cv2.resize(im[y1:y2, x1:x2], (W, H), interpolation=cv2.INTER_LINEAR)
        if k % 3000 == 0:
            log(f"  crops: {k}/{len(at)} frames")
    arr.flush()
    del arr
    os.replace(tmp, out)
    sel["h"] = sel.y2 - sel.y1
    sel.to_csv(game.out("crops_index"), index=False)


# ---------------------------------------------------------------- thumbnails
def thumbs(game, min_seconds=1.0, height=200, window=None, log=print):
    out_dir = game.out("thumbs")
    tr = pd.read_csv(game.path("tracks"), usecols=["frame", "track_id", "x1", "y1", "x2", "y2"])
    n = tr.groupby("track_id").size()
    keep = [t for t in n.index[n >= min_seconds * game_fps(game)] if not (out_dir / f"{t}.jpg").exists()]
    tr = tr[tr.track_id.isin(keep)]
    if window:
        tr = tr[tr.track_id.isin(set(tr.track_id[tr.frame.between(*window)])) & tr.frame.between(*window)]
    best = {}
    if game.exists("reads"):
        r = pd.read_csv(game.path("reads"), dtype={"read": str})
        r = r[r.read.fillna("").str.len().between(1, 2) & (r.conf >= 0.5)]
        best = r.sort_values("conf").groupby("track_id").frame.last().to_dict()
    want = {}
    for t, d in tr.groupby("track_id"):
        fr = d.frame.to_numpy()
        picks = [fr[int(len(fr) * 0.2)], best.get(t, fr[len(fr) // 2]), fr[int(len(fr) * 0.8)]]
        for k, f in enumerate(picks):
            row = d[d.frame == f]
            if len(row):
                r0 = row.iloc[0]
                want.setdefault(int(f), []).append((t, k, (r0.x1, r0.y1, r0.x2, r0.y2)))
    log(f"thumbnails: {len(keep)} tracks, {len(want)} frames")
    parts = {}
    for i, (f, im) in enumerate(ffmpeg.frames_at(game.path("video"), want)):
        for t, k, (x1, y1, x2, y2) in want[f]:
            w, h = x2 - x1, y2 - y1
            a, b = int(max(0, x1 - .12 * w)), int(min(im.shape[1], x2 + .12 * w))
            c, e = int(max(0, y1 - .06 * h)), int(min(im.shape[0], y2 + .06 * h))
            crop = im[c:e, a:b]
            if crop.size == 0:
                continue
            s = height / crop.shape[0]
            crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), height),
                              interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
            tile = np.full((height, int(height * 0.6), 3), 40, np.uint8)
            cw = min(tile.shape[1], crop.shape[1])
            x0 = (tile.shape[1] - cw) // 2
            tile[:, x0:x0 + cw] = crop[:, (crop.shape[1] - cw) // 2:(crop.shape[1] - cw) // 2 + cw]
            parts.setdefault(t, {})[k] = tile
            if len(parts[t]) == 3 or k == 2:
                ts = [parts[t].get(j, np.full_like(tile, 40)) for j in range(3)]
                img = np.hstack([np.pad(x, ((0, 0), (0, 2), (0, 0))) for x in ts])
                cv2.imwrite(str(out_dir / f"{t}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
                del parts[t]
        if i % 5000 == 0:
            log(f"  thumbnails: {i}/{len(want)} frames")


def run(game, parts=("reads", "crops", "thumbs"), window=None, log=print, **_):
    if "reads" in parts:
        reads(game, window=window, log=log)
    if "crops" in parts:
        crops(game, window=window, log=log)
    if "thumbs" in parts:
        thumbs(game, window=window, log=log)
