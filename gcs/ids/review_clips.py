"""Material for the ID check (port of review_clips.py): a zoomed 640 x 640 clip per track (rendered in
advance overnight for the tracks a person will look at, or on demand by the check tool; cached in
review_clips/<track>.mp4), and the network's per-crop prediction over a track cut into segments
(where the predicted player changes)."""
import json
import threading
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from ..core import ffmpeg
from ..core.settings import game_fps

SIZE = 640
PAD_S = 1.0
CROP_EVERY = 5
PURPLE = (74, 29, 113)


class Clips:
    """lazily loaded tracks and per-crop predictions of one game"""

    def __init__(self, game):
        self.game = game
        self.fps = game_fps(game)
        self.dir = game.path("review_clips")
        self._tr = self._crops = None
        self._lock = threading.Lock()
        self._busy = {}

    def tracks(self):
        with self._lock:
            if self._tr is None:
                p = self.game.path("tracks")
                cols = pd.read_csv(p, nrows=0).columns
                tr = pd.read_csv(p, usecols=[c for c in ("frame", "track_id", "x1", "y1", "x2", "y2", "y_m",
                                                         "L", "a", "b") if c in cols])
                self._tr = (tr, tr.groupby("track_id").indices)
        return self._tr

    def has_crops(self):
        return self.game.exists("crop_lp")

    def crops(self):
        with self._lock:
            if self._crops is None:
                classes = np.array(json.loads(self.game.path("crop_lp").with_suffix(".json").read_text(encoding="utf-8"))["classes"])
                idx = pd.read_csv(self.game.path("crops_index"), usecols=["frame", "track_id"])
                lp = np.load(self.game.path("crop_lp"))
                self._crops = (classes, idx, idx.groupby("track_id").indices, lp)
        return self._crops

    def box(self, t):
        tr, ix = self.tracks()
        return tr.iloc[ix[t]].sort_values("frame") if t in ix else tr.iloc[:0]

    def color_runs(self, t, min_s=4.0, bench_y=1.0):
        """[(f0, f1)] of the track in the opponents' / referees' color group for >= min_s away from
        the bench"""
        d = self.box(t)
        if not len(d) or "L" not in d or not self.game.exists("team_groups"):
            return []
        from ..track import team as T
        bad = (T.box_teams(d, self.game, self.fps).isin(["them", "ref"]) & (d.y_m >= bench_y)).to_numpy()
        f = d.frame.to_numpy()
        e = np.flatnonzero(np.diff(np.r_[0, bad.astype(int), 0]))
        return [(int(f[a]), int(f[b - 1])) for a, b in zip(e[::2], e[1::2]) if f[b - 1] - f[a] + 1 >= min_s * self.fps]

    def timeline(self, t, min_s=2.0, min_conf=0.5):
        """per-crop prediction [(frame, label, conf)] and segments [(start_frame, label)]: runs of the
        same prediction; runs shorter than min_s (and unsure crops) merged into their neighbors"""
        classes, idx, by_t, lp = self.crops()
        d = self.box(t)
        if not len(d):
            return [], []
        ts = int(d.frame.iloc[0])
        if t not in by_t:
            return [], [(ts, "?")]
        ix = by_t[t][np.argsort(idx.frame.to_numpy()[by_t[t]])]
        p = np.asarray(lp[ix]).astype(np.float32)
        top, conf = p.argmax(1), np.exp(p.max(1))
        fr = idx.frame.to_numpy()[ix]
        lab = [classes[k] if c >= min_conf else "?" for k, c in zip(top, conf)]
        runs_c = self.color_runs(t)
        if runs_c:
            own_n = pd.Series([x for x in lab if x not in ("?", "00", "rr")]).value_counts()
            if len(own_n):
                lab = ["00" if any(a <= f <= b for a, b in runs_c) else x for x, f in zip(lab, fr)]
        tl = [(int(f), str(lb), round(float(c), 2)) for f, lb, c in zip(fr, classes[top], conf)]
        runs = []
        for i, lb in enumerate(lab):
            if runs and runs[-1][0] == lb:
                runs[-1][2] = i
            else:
                runs.append([lb, i, i])
        need = max(2, int(round(min_s * self.fps / CROP_EVERY)))
        while len(runs) > 1:
            n = [r[2] - r[1] + 1 for r in runs]
            bad = [k for k, r in enumerate(runs) if r[0] == "?" or n[k] < need]
            if not bad:
                break
            k = min(bad, key=lambda k: (runs[k][0] != "?", n[k]))
            if k == 0:
                j = 1
            elif k == len(runs) - 1:
                j = k - 1
            else:
                j = k - 1 if n[k - 1] >= n[k + 1] else k + 1
            lo, hi = min(k, j), max(k, j)
            keep = runs[j][0] if runs[j][0] != "?" else runs[k][0]
            runs[lo:hi + 1] = [[keep, runs[lo][1], runs[hi][2]]]
            m = []
            for r in runs:
                if m and m[-1][0] == r[0]:
                    m[-1][2] = r[2]
                else:
                    m.append(r)
            runs = m
        segs = [(ts, str(runs[0][0]))]
        for a, b in zip(runs, runs[1:]):
            segs.append((int((fr[a[2]] + fr[b[1]]) // 2) + 1, str(b[0])))
        return tl, segs

    # ---------- clip
    def clip_path(self, t):
        return self.dir / f"{t}.mp4"

    def clip_info(self, t):
        d = self.box(t)
        pad = int(round(PAD_S * self.fps))
        return {"f0": max(0, int(d.frame.iloc[0]) - pad), "ts": int(d.frame.iloc[0]),
                "te": int(d.frame.iloc[-1]), "fps": self.fps}

    def clip(self, t):
        """path of the clip of track t, rendered if needed (threads wait for each other)"""
        out = self.clip_path(t)
        if out.exists():
            return out
        with self._lock:
            ev = self._busy.get(t)
            mine = ev is None
            if mine:
                ev = self._busy[t] = threading.Event()
        if not mine:
            ev.wait()
            return out if out.exists() else None
        try:
            self._render(t, out)
        finally:
            with self._lock:
                self._busy.pop(t, None)
            ev.set()
        return out if out.exists() else None

    def _render(self, t, out):
        from ..render.overlay import font
        d = self.box(t)
        if not len(d):
            return
        info = self.clip_info(t)
        pad = info["ts"] - info["f0"]
        f0, f1 = info["f0"], info["te"] + pad
        tl, _ = self.timeline(t) if self.has_crops() else ([], [])
        tl_f = np.array([x[0] for x in tl]) if tl else np.zeros(0)
        frames = np.arange(f0, f1 + 1)
        cx = np.interp(frames, d.frame, (d.x1 + d.x2) / 2)
        cy = np.interp(frames, d.frame, (d.y1 + d.y2) / 2)
        k = max(1, int(self.fps // 2)) | 1
        ker = np.ones(k) / k
        cx = np.convolve(np.pad(cx, k // 2, mode="edge"), ker, mode="valid")
        cy = np.convolve(np.pad(cy, k // 2, mode="edge"), ker, mode="valid")
        side = int(np.clip(4.5 * float((d.y2 - d.y1).median()), 400, 1600))
        boxes = {int(r.frame): (r.x1, r.y1, r.x2, r.y2) for r in d.itertuples()}
        s = SIZE / side
        fnt = font(20, "SemiBold")
        import cv2
        with ffmpeg.Reader(self.game.path("video"), start=f0, count=len(frames)) as rd, \
                ffmpeg.Writer(out, SIZE, SIZE, self.fps, codec="h264", quality="draft") as w:
            for i, (f, im) in enumerate(rd):
                x0, y0 = int(cx[i] - side / 2), int(cy[i] - side / 2)
                canvas = np.zeros((side, side, 3), np.uint8)
                ax0, ay0 = max(0, x0), max(0, y0)
                ax1, ay1 = min(im.shape[1], x0 + side), min(im.shape[0], y0 + side)
                if ax1 > ax0 and ay1 > ay0:
                    canvas[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] = im[ay0:ay1, ax0:ax1]
                fr = cv2.resize(canvas, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                b = boxes.get(int(f))
                if b is not None:
                    p1 = (int((b[0] - x0) * s), int((b[1] - y0) * s))
                    p2 = (int((b[2] - x0) * s), int((b[3] - y0) * s))
                    cv2.rectangle(fr, p1, p2, (255, 255, 255), 3)
                    cv2.rectangle(fr, p1, p2, PURPLE[::-1], 2)
                    if len(tl_f):
                        j = int(np.argmin(np.abs(tl_f - f)))
                        if abs(tl_f[j] - f) <= 2 * CROP_EVERY:
                            im2 = Image.fromarray(fr[..., ::-1])
                            dr = ImageDraw.Draw(im2)
                            txt = f"{tl[j][1]} {tl[j][2]:.2f}"
                            l_, t_, r_, b_ = dr.textbbox((0, 0), txt, font=fnt)
                            x, y = p1[0], max(b_ + 6, p1[1] - 6)
                            dr.rectangle((x - 3, y - b_ - 4, x + r_ + 3, y + 3), fill=PURPLE)
                            dr.text((x, y - b_ - 1), txt, font=fnt, fill=(255, 255, 255))
                            fr = np.asarray(im2)[..., ::-1]
                w.write(fr)


def todo(game, groups=("?", "x", "switch"), max_p=None, min_seconds=2.0):
    """tracks of the review groups whose clip is missing (two players? and x first)"""
    a = pd.read_csv(game.path("assign"), dtype={"label": str})
    a = a[a.seconds >= min_seconds]
    a["switch"] = a.get("switch", pd.Series("", index=a.index)).fillna("")
    lab = a.label.copy()
    if game.exists("review"):
        dec = game.read_json("review").get("decisions", {})
        lab = a.track_id.astype(str).map(lambda t: dec.get(t, {}).get("label")).fillna(lab)
    pick = pd.Series(False, index=a.index)
    if "switch" in groups:
        pick |= a.switch != ""
    for k in groups:
        if k != "switch":
            pick |= lab == k
    if max_p is not None:
        pick |= (a.p < max_p) & (lab == a.label)
    a = a[pick].assign(first=lambda x: ~((x.switch != "") | (lab[x.index] == "x")))
    a = a.sort_values(["first", "seconds"])
    d = game.path("review_clips")
    done = {int(p.stem) for p in d.glob("*.mp4") if not p.name.endswith(".part.mp4")} if d.is_dir() else set()
    return [int(t) for t in a.track_id if int(t) not in done]


def run(game, groups=("?", "x", "switch"), max_p=None, min_seconds=2.0, limit=None, log=print, **_):
    c = Clips(game)
    ts = todo(game, groups, max_p, min_seconds)[:limit]
    log(f"{len(ts)} review clips to render")
    t0 = time.time()
    for i, t in enumerate(ts, 1):
        c.clip(t)
        if i % 20 == 0 or i == len(ts):
            log(f"  {i}/{len(ts)}  {(time.time() - t0) / 60:.1f} min")
