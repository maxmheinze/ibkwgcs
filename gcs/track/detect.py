"""People detection (port of detect.py): only frames inside the play periods, each cropped to the
rink plus a margin; 4K video at 2560 px in half precision (the settings the old runs used).
Resumable: an interrupted run continues where it stopped. Output: frame, x1, y1, x2, y2, conf.

    run(game, limit=None)   limit = frames per period (tests)
"""
import csv
import gzip
import json
import math
import time
from pathlib import Path

import numpy as np

from ..core import ffmpeg, hw


def crop_box(poly, fw, fh, m_top=220, m_side=80, m_bottom=40):
    x1 = max(0, int(poly[:, 0].min() - m_side))
    x2 = min(fw, int(math.ceil(poly[:, 0].max() + m_side)))
    y1 = max(0, int(poly[:, 1].min() - m_top))
    y2 = min(fh, int(math.ceil(poly[:, 1].max() + m_bottom)))
    return x1, y1, x2, y2


def load_model(game):
    import logging
    from ultralytics import YOLO
    from ultralytics.utils import LOGGER
    LOGGER.setLevel(logging.ERROR)          # no warning per batch in the log
    p = game.config.model("detector")
    if not p.exists():                       # first use: downloaded once (no progress bar in the job log)
        from ultralytics.utils.downloads import attempt_download_asset
        p.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading the detector ({p.name}, ~50 MB) to {p.parent}", flush=True)
        got = Path(attempt_download_asset(str(p), progress=False))
        if got.resolve() != p.resolve():
            import shutil
            shutil.move(str(got), p)
    return YOLO(str(p))


def run(game, limit=None, dest=None, conf=0.1, batch=4, log=print, **_):
    video = str(game.path("video"))
    info = ffmpeg.probe(video)
    fw, fh, n_frames = info["width"], info["height"], info["frames"]
    periods = [(q["start_frame"], min(q["end_frame"], n_frames))
               for q in json.loads(game.path("periods").read_text(encoding="utf-8"))["periods"]]
    if limit:
        periods = [(a, min(b, a + limit)) for a, b in periods]
    poly = np.array(json.loads(game.path("rink").read_text(encoding="utf-8"))["rink_polygon"], float)
    x1, y1, x2, y2 = crop_box(poly, fw, fh)
    cw, ch = x2 - x1, y2 - y1
    imgsz = int(math.ceil(max(cw, ch) / 32) * 32)
    dev = hw.device()
    half = fw >= 3000 and hw.half_ok(dev)
    if fw >= 3000:
        imgsz = min(imgsz, 2560)
    model = load_model(game)
    final = Path(dest or game.path("detections"))
    out = final.with_name(final.name + ".part")      # the finished file appears only at the end
    play = sum(b - a for a, b in periods)
    # resume
    kept, start_at = [], 0
    try:
        with gzip.open(out, "rt") as f:
            for r in csv.reader(f):
                if r and r[0].isdigit() and len(r) == 6:
                    kept.append(r)
    except (EOFError, OSError, gzip.BadGzipFile):
        pass
    if kept:
        last = max(int(r[0]) for r in kept)
        kept = [r for r in kept if int(r[0]) < last]
        start_at = last
        log(f"resuming at frame {start_at} ({len(kept)} boxes kept)")
    log(f"crop {cw}x{ch}, inference size {imgsz}, {dev}{' half' if half else ''}; {play} frames of play")

    def run_batch(imgs):
        res = model.predict([im[y1:y2, x1:x2] for im in imgs], imgsz=imgsz, conf=conf, classes=[0],
                            device=dev, half=half, verbose=False)
        outb = []
        for r in res:
            b = r.boxes.xyxy.cpu().numpy()
            b[:, [0, 2]] += x1
            b[:, [1, 3]] += y1
            outb.append((b, r.boxes.conf.cpu().numpy()))
        return outb
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "x1", "y1", "x2", "y2", "conf"])
        w.writerows(kept)
        done = sum(max(0, min(b, start_at) - a) for a, b in periods)
        t0, t_last, done0 = time.perf_counter(), 0, done
        imgs, nos = [], []

        def flush():
            nonlocal done
            for no, (bxs, cs) in zip(nos, run_batch(imgs)):
                for bb, cc in zip(bxs, cs):
                    w.writerow([no, f"{bb[0]:.1f}", f"{bb[1]:.1f}", f"{bb[2]:.1f}", f"{bb[3]:.1f}", f"{cc:.3f}"])
            done += len(nos)
            imgs.clear()
            nos.clear()
        for a, b in periods:
            a = max(a, start_at)
            if b <= a:
                continue
            with ffmpeg.Reader(video, start=a, count=b - a) as rd:
                for no, img in rd:
                    imgs.append(img)
                    nos.append(no)
                    if len(imgs) == batch:
                        flush()
                        now = time.perf_counter()
                        if now - t_last > 30:
                            rate = (done - done0) / (now - t0)
                            log(f"{done}/{play} frames ({done / play:.1%}), {rate:.1f} fps, "
                                f"about {(play - done) / max(rate, 1e-6) / 3600:.1f} h left")
                            f.flush()
                            t_last = now
            if imgs:
                flush()
    out.replace(final)
    log(f"done: {final}")
