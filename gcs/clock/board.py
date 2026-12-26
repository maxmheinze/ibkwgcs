"""Reading the hall scoreboard (ports of scoreboard.py and gameclock.py's detection; the
algorithm functions copied unchanged):

  digits  boards whose seven-segment digits are readable (4K): score, period and clock are read
          every 0.2 s (old gameclock.py --digits)
  panel   boards too small to read: a running clock changes the clock area every second, a stopped
          one doesn't (old gameclock.py default, the blue panel of the October hall)

find_area_step: where the board is and which method fits (setup/board_area.json); when neither is
found, the person marks the area in the scoreboard tool.
"""
import json

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..core import ffmpeg

STEP_S = 0.2
SEGS = "abcdefg"
DIGITS = {0: "abcdef", 1: "bc", 2: "abdeg", 3: "abcdg", 4: "bcfg", 5: "acdfg", 6: "acdefg",
          7: "abc", 8: "abcdefg", 9: "abcdfg"}
FPS = None
GOP = None
STEP = None
SPREAD = 10
CLOCK = (0.33, 0.65, 0.12, 0.30)
SCORE_L = (0.06, 0.20, 0.14, 0.31)
SCORE_R = (0.78, 0.92, 0.14, 0.31)


class BoardError(ValueError):
    pass


def set_rate(fps):
    global FPS, GOP, STEP
    FPS, GOP = fps, round(0.4 * fps)
    STEP = max(1, GOP // 4)
    while GOP % STEP:
        STEP -= 1

LED = "green"     # set per game from board_area.json ("green": yellow-green LEDs, "red": red LEDs)


def lit(rgb, led=None):
    """LED brightness (uint8): yellow-green LEDs green minus blue; red LEDs red minus the brighter
    of green / blue (#8: the red 7-segment board of the 2026-12-19 hall)"""
    rgb = rgb.astype(np.int16)
    if (led or LED) == "red":
        return np.clip(rgb[..., 0] - np.maximum(rgb[..., 1], rgb[..., 2]), 0, 255).astype(np.uint8)
    return np.clip(rgb[..., 1] - rgb[..., 2], 0, 255).astype(np.uint8)


def find_boards(video, frames, led="green", pad=40, top=0.6, n=6):
    """candidate boxes (x, y, w, h) around lit digits in the top part of the frame, most lit first"""
    acc = None
    for f in frames:
        rgb = ffmpeg.frame(video, int(f))[..., ::-1].astype(np.int16)
        if led == "red":
            L = np.where((rgb[..., 0] > 120) & (rgb[..., 0] > 1.6 * rgb[..., 1]) & (rgb[..., 0] > 1.6 * rgb[..., 2]),
                         lit(rgb, "red"), 0)
        else:
            L = np.where((rgb[..., 1] > 1.1 * rgb[..., 0]) & (rgb[..., 1] > 120), lit(rgb, "green"), 0)
        acc = L if acc is None else np.maximum(acc, L)
    m = (acc > 60).astype(np.uint8)
    m[int(top * m.shape[0]):] = 0
    m = cv2.dilate(m, np.ones((41, 41), np.uint8))
    k_, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    cands = []
    for i in range(1, k_):
        x, y, w, h = st[i][:4]
        amount = int((acc[lab == i] > 60).sum())
        if amount < 20 or w > 0.12 * m.shape[1] or h > 0.08 * m.shape[0]:
            continue                                # ad boards, jerseys: a scoreboard is compact
        x, y = max(0, x - pad), max(0, y - pad)
        cands.append((amount, (int(x), int(y), int(w + 2 * pad + (w % 2)), int(h + 2 * pad + (h % 2)))))
    return [b for _, b in sorted(cands, reverse=True)[:n]]


def align(L, every=25):
    """Shift every reading back onto a reference reading: the camera may sag slowly
    (ibk_dry: 2 px over the game), enough to move thin segments out of place.
    Phase correlation on edges (board frame + digits), every `every`-th reading,
    smoothed and interpolated. Returns the aligned stack and the shifts."""
    import pandas as pd

    def edges(a):
        return cv2.Laplacian(cv2.GaussianBlur(a.astype(np.float32), (0, 0), 2), cv2.CV_32F)
    win = cv2.createHanningWindow(L.shape[:0:-1], cv2.CV_32F)
    ks = np.arange(0, len(L), every)
    ref = edges(np.median(L[ks[len(ks) // 2 - 5:len(ks) // 2 + 5]], axis=0))
    d = np.array([cv2.phaseCorrelate(ref, edges(L[k]), win)[0] for k in ks])
    d = pd.DataFrame(d).rolling(9, center=True, min_periods=1).median().to_numpy()
    dx = np.interp(np.arange(len(L)), ks, d[:, 0])
    dy = np.interp(np.arange(len(L)), ks, d[:, 1])
    out = np.empty_like(L)
    for k in range(len(L)):
        if abs(dx[k]) < 0.25 and abs(dy[k]) < 0.25:
            out[k] = L[k]
        else:
            M = np.float32([[1, 0, -dx[k]], [0, 1, -dy[k]]])
            out[k] = cv2.warpAffine(L[k], M, L.shape[:0:-1], flags=cv2.INTER_LINEAR)
    return out, dx, dy


def layout(L):
    """Digit blobs of the (nearly) brightest-ever image, grouped into score / period /
    clock. 99th percentile per pixel, not the maximum: a few frames while the camera is
    being set up would draw every digit twice."""
    M = np.empty(L.shape[1:], np.uint8)
    for y in range(0, L.shape[1], 16):
        M[y:y + 16] = np.percentile(L[::2, y:y + 16], 99, axis=0)
    thr, _ = cv2.threshold(M, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(thr, 50.0)          # lit LEDs ~110; wall around the board can pull Otsu down
    n, lab, st, _ = cv2.connectedComponentsWithStats((M > thr).astype(np.uint8), 8)
    hh, ww = M.shape
    comps = [dict(i=i, x=int(st[i][0]), y=int(st[i][1]), w=int(st[i][2]), h=int(st[i][3]))
             for i in range(1, n) if st[i][4] >= 20
             and st[i][0] > 0 and st[i][1] > 0                      # not touching the crop edge
             and st[i][0] + st[i][2] < ww and st[i][1] + st[i][3] < hh]
    if not comps:
        raise BoardError("scoreboard: no digits in the area")
    H = max(c["h"] for c in comps)
    cells = sorted([c for c in comps if c["h"] > 0.5 * H], key=lambda c: c["y"] + c["h"] / 2)
    small = [c for c in comps if c["h"] <= 0.5 * H]
    rows = [[cells[0]]]
    for c in cells[1:]:
        prev = rows[-1][-1]
        if (c["y"] + c["h"] / 2) - (prev["y"] + prev["h"] / 2) > 0.5 * H:
            rows.append([c])
        else:
            rows[-1].append(c)
    rows = [sorted(r, key=lambda c: c["x"]) for r in rows]
    if len(rows) < 2:
        raise BoardError(f"scoreboard: found {len(rows)} row(s) of digits, expected score and clock")
    score, clock = rows[0], rows[-1]
    period = rows[1] if len(rows) == 3 else []

    def split(row, what):
        """x where the row splits: a small blob (dash / colon) between two of its digits (the one
        nearest the row's middle), else the middle. Blobs outside the digits are ignored: lit bits
        at the edge of a generously found area moved the split by a whole digit (ibk_drh)."""
        y0 = min(c["y"] for c in row)
        y1 = max(c["y"] + c["h"] for c in row)
        middle = (row[0]["x"] + row[-1]["x"] + row[-1]["w"]) / 2
        gaps = [(a["x"] + a["w"], b["x"]) for a, b in zip(row[:-1], row[1:])]
        mids = [s["x"] + s["w"] / 2 for s in small if y0 <= s["y"] + s["h"] / 2 <= y1]
        mids = [m for m in mids if any(a <= m <= b for a, b in gaps)]
        return float(min(mids, key=lambda m: abs(m - middle))) if mids else middle

    xs, xc = split(score, "dash"), split(clock, "colon")
    # slant from the biggest blob (a full 8): center of each pixel row vs y
    big = max(cells, key=lambda c: c["w"] * c["h"])
    ys_, xs_ = np.nonzero(lab == big["i"])
    rr = np.unique(ys_)
    slant = np.polyfit(rr, [(xs_[ys_ == r].min() + xs_[ys_ == r].max()) / 2 for r in rr], 1)[0]
    return dict(lab=lab, thr=float(thr), H=H, slant=float(slant),
                score_l=[c for c in score if c["x"] + c["w"] / 2 < xs],
                score_r=[c for c in score if c["x"] + c["w"] / 2 >= xs],
                period=period,
                minutes=[c for c in clock if c["x"] + c["w"] / 2 < xc],
                seconds=[c for c in clock if c["x"] + c["w"] / 2 >= xc])


def lit_threshold(L, lay, share=0.45):
    """Per reading: a segment pixel is lit above `share` of the current LED
    brightness (98th percentile over the digit pixels, smoothed over 5 s). The
    camera's exposure drifts (ibk_drh: 95 -> 65 as the daylight faded)."""
    import pandas as pd
    m = lay["lab"] > 0
    ref = np.concatenate([np.percentile(L[k:k + 500][:, m], 98, axis=1)
                          for k in range(0, len(L), 500)])
    ref = pd.Series(ref).rolling(25, center=True, min_periods=1).median().to_numpy()
    return share * ref


def read_cell(L, cell, lay):
    """Digit per frame: -1 blank, -2 unreadable, else 0..9."""
    ys, xs = np.nonzero(cv2.dilate((lay["lab"] == cell["i"]).astype(np.uint8), np.ones((3, 3), np.uint8)))
    on = L[:, ys, xs] > lay["thr_k"][:, None]              # (n, pixels)
    u = xs - lay["slant"] * (ys - cell["y"])              # slant-corrected x
    out = np.full(len(L), -2, int)
    count = on.sum(1)
    blank = count < 12
    out[blank] = -1
    # lit width per frame: the widest pixel rows (95th percentile), so a 7
    # (one bar + a wide top) is not taken for a 1
    width = np.zeros(len(L))
    rows = ys - ys.min()
    for k in np.flatnonzero(~blank):
        r, uu = rows[on[k]], u[on[k]]
        lo = np.full(rows.max() + 1, np.inf)
        hi = np.full(rows.max() + 1, -np.inf)
        np.minimum.at(lo, r, uu)
        np.maximum.at(hi, r, uu)
        ext = (hi - lo)[np.isfinite(lo)]
        width[k] = np.percentile(ext, 95)
    narrow = ~blank & (width < 0.35 * cell["h"])        # a 1 is ~0.2 x its height wide, others ~0.6
    out[narrow] = 1
    wide = ~blank & ~narrow
    if not wide.any():
        return out
    # the seven segments, cut out of the union of the wide (non-1) shapes
    union = on[wide].any(0)
    uu, vv = u[union], ys[union]
    u0, u1, v0, v1 = uu.min(), uu.max(), vv.min(), vv.max()
    un = (u - u0) / max(u1 - u0, 1)
    vn = (ys - v0) / max(v1 - v0, 1)
    mid = (un > 0.25) & (un < 0.75)
    zones = {"a": mid & (vn < 0.2), "g": mid & (np.abs(vn - 0.5) < 0.09), "d": mid & (vn > 0.8),
             "f": (un < 0.3) & (vn > 0.12) & (vn < 0.4), "e": (un < 0.3) & (vn > 0.6) & (vn < 0.88),
             "b": (un > 0.7) & (vn > 0.12) & (vn < 0.4), "c": (un > 0.7) & (vn > 0.6) & (vn < 0.88)}
    zones = {s: z & union for s, z in zones.items() if (z & union).sum() >= 8}
    frac = {s: on[:, z].mean(1) for s, z in zones.items()}
    best_err = np.full(len(L), np.inf)
    best = np.full(len(L), -2)
    for d, pat in DIGITS.items():
        if not set(pat) <= set(zones):
            continue
        err = sum((frac[s] - (s in pat)) ** 2 for s in zones)
        better = err < best_err
        best_err[better], best[better] = err[better], d
    ok = wide & (best_err < 1.0)
    out[ok] = best[ok]
    return out


def number(L, cells, lay):
    """Value of a group of digit cells per frame (leading blanks = 0); NaN if unreadable."""
    if not cells:
        return np.full(len(L), np.nan)
    val = np.zeros(len(L))
    bad = np.zeros(len(L), bool)
    for k, c in enumerate(cells):
        d = read_cell(L, c, lay)
        last = k == len(cells) - 1
        bad |= (d == -2) | ((d == -1) & last)
        val = val * 10 + np.where(d >= 0, d, 0)
    return np.where(bad, np.nan, val)


def find_board(video, frames, fps, pad=40):
    """None when no lit digits are found"""
    """(x, y, w, h) around the lit digits in the top 45 % of the frame (several
    frames, so a momentarily blank board does not matter)."""
    acc = None
    for f in frames:
        rgb = ffmpeg.frame(video, int(f))[..., ::-1].astype(np.int16)
        # LEDs are greener than red (G ~1.2 R); orange / wooden walls are not
        L = np.where((rgb[..., 1] > 1.1 * rgb[..., 0]) & (rgb[..., 1] > 120), lit(rgb), 0)
        acc = L if acc is None else np.maximum(acc, L)
    m = (acc > 60).astype(np.uint8)
    m[int(0.45 * m.shape[0]):] = 0           # the (green) floor starts lower
    m = cv2.dilate(m, np.ones((61, 61), np.uint8))   # joins the rows of one board
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return None
    k = 1 + int(np.argmax([(acc[lab == i] > 60).sum() for i in range(1, n)]))
    x, y, w, h = st[k][:4]
    x, y = max(0, x - pad), max(0, y - pad)
    w, h = w + 2 * pad, h + 2 * pad
    return int(x), int(y), int(w + w % 2), int(h + h % 2)


def rebuild(q, fps):
    """Running segments and game seconds of a period from its stops (in place)."""
    gop = round(0.4 * fps)
    q["stops"] = sorted([list(map(int, st)) for st in q["stops"]])
    # a stop ending less than one keyframe interval before a period edge reaches it
    for st in q["stops"]:
        if q["end_frame"] - st[1] < gop:
            st[1] = q["end_frame"]
        if st[0] - q["start_frame"] < gop:
            st[0] = q["start_frame"]
    # game seconds at the period's first frame (> 0 when the video starts late)
    seg, t, f = [], float(q.get("start_seconds", 0.0)), q["start_frame"]
    for a0, a1 in q["stops"] + [[q["end_frame"], q["end_frame"]]]:
        if a0 > f:
            seg.append([int(f), int(a0), round(t, 2)])
            t += (a0 - f) / fps
        f = max(f, a1)
    q["running"], q["game_seconds"] = seg, round(t, 1)
    return q


def region(a, frac):
    h, w = a.shape[1:]
    x0, x1, y0, y1 = frac
    return a[:, int(y0 * h):int(np.ceil(y1 * h)), int(x0 * w):int(np.ceil(x1 * w))]


def runs(mask):
    """[(start, end)] of True runs, end exclusive."""
    m = np.r_[False, mask, False].astype(int)
    ch = np.flatnonzero(np.diff(m))
    return list(zip(ch[::2], ch[1::2]))


def gop_means(a, frac):
    """Mean image of the region per keyframe interval."""
    r = region(a, frac).astype(np.float32)
    k = GOP // STEP
    n = len(r) // k * k
    return r[:n].reshape(-1, k, *r.shape[1:]).mean(axis=1)


def spread(Gm):
    """Mean per-pixel standard deviation over SPREAD intervals, centered."""
    sd = np.full(len(Gm), np.inf, np.float32)
    v = sliding_window_view(Gm, SPREAD, axis=0).std(axis=-1).mean(axis=(1, 2))
    sd[SPREAD // 2:SPREAD // 2 + len(v)] = v
    return sd


def detect(Gm, sd, thr, periods, min_stop, tick_bias):
    """Stops per period as [start_frame, end_frame] and running seconds."""
    out = []
    for q in periods:
        k0, k1 = int(np.ceil(q["start_frame"] / GOP)), int(q["end_frame"] // GOP)
        cores = [(a + k0, b + k0) for a, b in runs(sd[k0:k1] < thr)
                 if (b - a) * GOP / FPS >= min_stop]
        found = []
        for a, b in cores:
            P = np.median(Gm[a:b], axis=0)  # the frozen clock
            lo = max(k0, a - 25)
            dP = np.abs(Gm[lo:min(k1, b + 25)] - P).mean(axis=(1, 2))
            core = dP[a - lo:b - lo]
            before = dP[:max(1, a - lo - 8)]
            t = (np.median(core) + np.median(before)) / 2
            s, e = a, b
            while s - 1 >= lo and dP[s - 1 - lo] < t:
                s -= 1
            while e < min(k1, b + 25) and dP[e - lo] < t:
                e += 1
            found.append([s, e])
        merged = []
        for s, e in sorted(found):
            if merged and s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        bias = int(round(tick_bias * FPS))
        stops = []
        for s, e in merged:
            f0 = max(q["start_frame"], s * GOP + (bias if s > k0 else 0))
            f1 = min(q["end_frame"], e * GOP - (bias if e < k1 else 0))
            if f1 > f0:
                stops.append([int(f0), int(f1)])
        play = (q["end_frame"] - q["start_frame"]) / FPS
        out.append((stops, play - sum(b - a for a, b in stops) / FPS))
    return out


def clock_stops(F, C, q, min_stop, period_s):
    """Stops [f0, f1] and the game time at the period start from the clock
    readings C (game seconds shown) at frames F inside period q."""
    s0, e0 = q["start_frame"], q["end_frame"]
    jumps = []
    full = np.flatnonzero(C >= period_s)
    if len(full):                         # the board resets after the period
        F, C = F[:full[0] + 1], C[:full[0] + 1]
    ch = np.flatnonzero(np.diff(C) != 0) + 1
    if len(ch) == 0:
        return [[s0, e0]], float(C[0]) if len(C) else 0.0, jumps
    T = (F[ch - 1] + F[ch]) / 2           # tick: between the two readings
    V = C[ch]
    stops = []
    if T[0] - FPS > s0:                   # clock not yet running at the period start
        stops.append([s0, T[0] - FPS])
        start_s = float(C[0])
    else:
        start_s = float(V[0] - (T[0] - s0) / FPS)
    for i in range(len(T) - 1):
        dv = V[i + 1] - V[i]
        if dv != 1:
            jumps.append((int(T[i + 1]), float(V[i]), float(V[i + 1])))
        gap = (T[i + 1] - T[i]) / FPS - max(dv, 0)
        if gap >= min_stop:
            a = T[i] + 0.5 * FPS
            stops.append([a, a + gap * FPS])
    a = T[-1] + (0 if V[-1] >= period_s else 0.5 * FPS)
    if e0 - a > min_stop * FPS:           # stopped at the end (period over)
        stops.append([a, e0])
    return [[int(round(a)), int(round(b))] for a, b in stops], start_s, jumps


def counter(C, F, persist=3):
    """Keep clock readings that fit a counter: the same value or up by at most the
    seconds since the last kept one (+1); anything else only if it holds for
    `persist` readings in a row (the board reset after a period, a correction)."""
    out = np.full(len(C), np.nan)
    ok = np.flatnonzero(np.isfinite(C))
    last = lf = None
    for n, j in enumerate(ok):
        v = C[j]
        if last is not None and last <= v <= last + (F[j] - lf) / FPS + 1:
            out[j], last, lf = v, v, F[j]
            continue
        nxt = C[ok[n:n + persist]]
        if len(nxt) == persist and np.all(np.diff(nxt) >= 0) and nxt[-1] - nxt[0] <= 1:
            out[j], last, lf = v, v, F[j]
    return out


def find_panel(video, frame):
    """Bounding box (x, y, w, h) of the blue scoreboard panel."""
    im = ffmpeg.frame(video, int(frame))
    b, g, r = (im[..., k].astype(int) for k in range(3))
    blue = ((b > 120) & (b - r > 60) & (b - g > 40)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(blue)
    if n < 2:
        return None
    # the most compact large blue blob in the upper half of the image
    best = None
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        if area < 300 or y > im.shape[0] * 0.6:
            continue
        fill = area / (w * h)
        if best is None or fill * area > best[0]:
            best = (fill * area, (int(x), int(y), int(w), int(h)))
    if best is None:
        return None
    return best[1]



def read_crop(video, box, step, led=None):
    """Lit image of the board crop at every step-th frame (n, h, w) uint8"""
    x, y, w, h = box
    out = []
    with ffmpeg.Reader(video, step=step, crop=(x, y, w, h)) as rd:
        for _, img in rd:
            out.append(lit(img[..., ::-1], led))
    return np.array(out)


def read_panel(video, box):
    """Grayscale panel (+4 px margin) of every STEP-th frame"""
    x, y, w, h = box
    x, y, w, h = x - 4, y - 4, w + 8, h + 8
    w, h = w + w % 2, h + h % 2
    out = []
    with ffmpeg.Reader(video, step=STEP, crop=(x, y, w, h)) as rd:
        for _, img in rd:
            out.append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    return np.array(out)


def read_board(video, fps, cache=None, box=None, probe_frames=None, log=print):
    """Readings every STEP_S seconds: dict of arrays frame, score_l, score_r, period, clock (game
    seconds shown, NaN if unreadable), and the board box (old scoreboard.read_board)"""
    step = max(1, round(STEP_S * fps))
    L = None
    if cache:
        try:
            d = np.load(cache)
            L, box, step = d["L"], tuple(int(v) for v in d["box"]), int(d["step"])
            log(f"scoreboard from {cache}")
        except OSError:
            L = None
    if L is None:
        box = box or find_board(video, probe_frames, fps)
        if box is None:
            raise BoardError("no lit scoreboard digits found: mark the board in the scoreboard tool")
        log(f"scoreboard: x {box[0]} y {box[1]} w {box[2]} h {box[3]}; reading the digits every {step} frames")
        L = read_crop(video, box, step, LED)
        if cache:
            np.savez_compressed(cache, L=L, box=np.array(box), step=step)
    L, dx, dy = align(L)
    log(f"scoreboard moved by up to {np.abs(dx).max():.1f} px sideways, {np.abs(dy).max():.1f} px up/down (corrected)")
    lay = layout(L)
    lay["thr_k"] = lit_threshold(L, lay)
    mins, secs = number(L, lay["minutes"], lay), number(L, lay["seconds"], lay)
    return dict(frame=np.arange(len(L)) * step, step=step, box=box,
                score_l=number(L, lay["score_l"], lay), score_r=number(L, lay["score_r"], lay),
                period=number(L, lay["period"], lay), clock=mins * 60 + secs,
                cells={k: len(lay[k]) for k in ("score_l", "score_r", "period", "minutes", "seconds")})


def test_read(video, box, frames, fps, led=None):
    """a quick read of a few frames in the area (the scoreboard tool's test, and the automatic
    check): the digit layout is found and the clock reads -> "digits", else None"""
    L = np.array([lit(ffmpeg.frame(video, int(f))[..., ::-1][box[1]:box[1] + box[3], box[0]:box[0] + box[2]], led)
                  for f in frames])
    try:
        lay = layout(L)
        lay["thr_k"] = lit_threshold(L, lay)
        mins, secs = number(L, lay["minutes"], lay), number(L, lay["seconds"], lay)
    except (BoardError, ValueError, IndexError):
        return None
    c = mins * 60 + secs
    ok = np.isfinite(c) & (secs < 60) & (c < 3600)     # a misgrouped clock reads e.g. 208:8
    return "digits" if ok.mean() >= 0.5 else None


def clock_row(video, box, frames, led="red"):
    """box (x, y, w, h) around the lowest row of lit digits inside a board candidate (the clock of a
    small score-over-clock LED board), None when the candidate has fewer than two rows"""
    x, y, w, h = box
    L = np.array([lit(ffmpeg.frame(video, int(f))[..., ::-1][y:y + h, x:x + w], led) for f in frames])
    on = L > 60
    steady = (on.mean(0) >= 0.7).sum() / max(on.any(0).sum(), 1)
    if not 0.3 <= steady <= 0.75:       # people move (low), printed logos never change (high);
        return None                     # a board's frame stays while its digits change
    M = np.percentile(L, 90, axis=0).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats((M > 60).astype(np.uint8), 8)
    comps = [st[i] for i in range(1, n) if st[i][4] >= 6]
    if len(comps) < 2:
        return None
    cy = np.array([c[1] + c[3] / 2 for c in comps])
    low = [c for c, v in zip(comps, cy) if v > cy.max() - max(c[3] for c in comps) * 0.6]
    if len(low) == len(comps):
        return None                                 # one row only: not score over clock
    x0 = min(c[0] for c in low) - 4
    y0 = min(c[1] for c in low) - 4
    x1 = max(c[0] + c[2] for c in low) + 4
    y1 = max(c[1] + c[3] for c in low) + 4
    if x1 - x0 < 1.2 * (y1 - y0):
        return None                                 # m:ss is wider than tall
    return int(x + x0), int(y + y0), int(x1 - x0 + (x1 - x0) % 2), int(y1 - y0 + (y1 - y0) % 2)


def find_area_step(game, log=print, **_):
    """where the scoreboard is and how to read it -> setup/board_area.json {kind, box, found}"""
    periods = json.loads(game.path("periods").read_text(encoding="utf-8"))["periods"]
    video = str(game.path("video"))
    fps = ffmpeg.fps(video)
    probe = [int(q["start_frame"] + (q["end_frame"] - q["start_frame"]) * u) for q in periods for u in (.2, .5, .8)]
    box, kind, led = None, None, "green"
    for led_ in ("green", "red"):                  # #8: every lit-digit candidate, both LED colors
        for b in find_boards(video, probe, led_):
            if test_read(video, b, probe, fps, led_):
                box, kind, led = b, "digits", led_
                break
        if kind:
            break
    extra = {}
    if kind is None:            # #8: a small red score-over-clock board: its clock row, read by change
        for b in find_boards(video, probe, "red"):
            cr = clock_row(video, b, probe)
            if cr:
                box, kind, led = cr, "panel", "red"
                extra = {"clock_frac": [0, 1, 0, 1]}
                break
    if kind is None:
        pb = find_panel(video, (periods[0]["start_frame"] + periods[0]["end_frame"]) // 2)
        if pb:
            box, kind = pb, "panel"
    if kind is None:
        raise BoardError("scoreboard not found: mark it in Tools > Scoreboard reading > Mark, or choose "
                         "\"No scoreboard in the picture\" there")
    out = {"kind": kind, "box": [int(v) for v in box], "found": "auto", "led": led, **extra}
    p = game.path("board_area")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    log(f"scoreboard: {kind}, x {box[0]} y {box[1]} w {box[2]} h {box[3]}")
    return out
