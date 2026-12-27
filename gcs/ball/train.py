"""Ball detector: labels and training on this computer (0.7.0; port of ball_label.py and
ball_train.py extract / train / eval).

Labels (game folder, ball/labels.json, travel with an exported game): short segments of the game
video (2 s, consecutive frames, so the network also sees the neighbors), and per frame
[x, y] (ball here), {"at": [x, y]} (hidden but there), "hidden" (not visible) or "unsure" (left out).
Pixels of the full game-video frame. New segments are added in batches:

  spread     over the running clock (a random start in each slice), a quarter around tagged shots
  struggles  where the current detector is weak in this game (no or a weak ball candidate over the
             running clock, from ball/det.csv.gz); without detections: like spread

Training (This computer > Networks): windows of 320 px around the labeled frames (two around the
ball, one random over the rink band, one at a player's feet: shoes and sticks are the hard cases)
in the models folder; every 10th segment of a game is held out (at least one per game). A small
U-Net on three consecutive frames (gcs.ball.detect.build_net), focal loss on a Gaussian, color /
scale / flip / time-reversal augmentation. Starts from the current network (fine-tuning) or from
scratch. Afterwards the new and the current network are compared on the held-out frames: the new
one is saved as ball_<date>.pt next to a report (.json) and is NOT used until the person says so.
"""
import datetime as dt
import hashlib
import json
import math
import random
import threading
import time
from pathlib import Path

import numpy as np

from ..core import ffmpeg, hw
from ..core.settings import game_fps
from .detect import band, build_net

SEG_S = 2.0
WIN, CROP, SIGMA = 320, 256, 2.0
TOL = 10.0                  # a hit: the top peak within this many pixels of the label
THR = 0.5                   # a detection: top peak score at least this (comparison default)
REF_THR = 0.3               # from scratch, no current network: best threshold put here (where ours is)
RECOMMEND_SCRATCH = 2000    # labeled frames advised before training from scratch
RECOMMEND_TUNE = 500


# ================================================================ labels
def load(game):
    if game.exists("ball_labels"):
        d = game.read_json("ball_labels")
        d.setdefault("segments", [])
        d.setdefault("labels", {})
        return d
    return {"segments": [], "labels": {}}


def clean(labels):
    out = {}
    for f, v in (labels or {}).items():
        f = str(int(f))
        if v in ("hidden", "unsure"):
            out[f] = v
        elif isinstance(v, dict) and isinstance(v.get("at"), list) and len(v["at"]) == 2:
            out[f] = {"at": [round(float(v["at"][0]), 1), round(float(v["at"][1]), 1)]}
        elif isinstance(v, list) and len(v) == 2:
            out[f] = [round(float(v[0]), 1), round(float(v[1]), 1)]
    return out


def save_labels(game, labels):
    d = load(game)
    seg = {s["f0"] + i for s in d["segments"] for i in range(s["n"])}
    d["labels"] = {f: v for f, v in clean(labels).items() if int(f) in seg}
    game.write_json("ball_labels", d)
    return counts(game, d)


def counts(game, d=None):
    d = d or load(game)
    v = list(d["labels"].values())
    ball = sum(isinstance(x, list) for x in v)
    return {"segments": len(d["segments"]), "frames": sum(s["n"] for s in d["segments"]),
            "labeled": len(v), "ball": ball, "unsure": sum(x == "unsure" for x in v),
            "hidden": len(v) - ball - sum(x == "unsure" for x in v),
            "usable": len(v) - sum(x == "unsure" for x in v)}


def _runs(game, n, fps):
    """frame stretches where a segment of n frames may start (running clock, 1 s from stops)"""
    m = round(fps)
    if game.exists("clock"):
        c = game.read_json("clock")
        runs = [(a + m, b - m - n) for p in c["periods"] for a, b, *_ in p.get("running", [])]
    else:
        runs = [(p["start_frame"] + m, p["end_frame"] - m - n) for p in game.read_json("periods")["periods"]]
    return [(a, b) for a, b in runs if b > a]


def _shot_frames(game):
    if not game.exists("shots"):
        return []
    try:
        sh = game.read_json("shots")
        sh = sh.get("shots", sh) if isinstance(sh, dict) else sh
        return [int(s.get("shot_frame", s.get("frame"))) for s in sh if s.get("frame") is not None]
    except (ValueError, TypeError, AttributeError):
        return []


def _weak_frames(game, runs, n):
    """segment starts where the current detector is weakest: mean top score per n-frame window over
    the running clock (no candidate = 0), the weakest third"""
    if not game.exists("ball_det"):
        return []
    import pandas as pd
    d = pd.read_csv(game.path("ball_det"), usecols=["frame", "rank", "score"])
    top = d[d["rank"] == 0].set_index("frame").score
    cand = []
    for a, b in runs:
        for f0 in range(a, b, n):
            cand.append((float(top.reindex(range(f0, f0 + n)).fillna(0).mean()), f0))
    cand.sort()
    return [f for _, f in cand[:max(1, len(cand) // 3)]]


def add_segments(game, count=20, mode="spread", seg_s=SEG_S, seed=None):
    """add `count` new segments (ids go on); returns the new ones"""
    d = load(game)
    fps = float(game_fps(game))
    n = int(d.get("seg_len") or round(seg_s * fps))
    d["seg_len"], d["fps"] = n, fps
    runs = _runs(game, n, fps)
    if not runs:
        raise ValueError("no running game time to take segments from (play periods / clock missing)")
    rng = random.Random(seed if seed is not None else f"ball-{game.uid}-{len(d['segments'])}")
    taken = [s["f0"] for s in d["segments"]]
    new = []

    def free(f0):
        return all(abs(f0 - t) >= n for t in taken)

    def take(f0, kind):
        taken.append(f0)
        new.append({"f0": int(f0), "n": n, "kind": kind})

    inside = lambda f0: any(a <= f0 <= b for a, b in runs)  # noqa: E731
    if mode == "struggles":
        weak = _weak_frames(game, runs, n)
        rng.shuffle(weak)
        for f0 in weak:
            if len(new) >= count:
                break
            if free(f0):
                take(f0, "weak")
    if len(new) < count:
        shots = _shot_frames(game)
        rng.shuffle(shots)
        k_shot = round((count - len(new)) * 0.25)
        for f in shots:
            if sum(s["kind"] == "shot" for s in new) >= k_shot:
                break
            f0 = f - round(0.6 * n)
            if inside(f0) and free(f0):
                take(f0, "shot")
        left = count - len(new)
        total = sum(b - a for a, b in runs)
        for i in range(left):
            for _ in range(50):
                u = (i + rng.random()) * total / max(1, left)
                f0 = runs[-1][1]
                for a, b in runs:
                    if u <= b - a:
                        f0 = int(a + u)
                        break
                    u -= b - a
                if free(f0):
                    take(f0, "random")
                    break
    nid = max((s["id"] for s in d["segments"]), default=-1) + 1
    for k, s in enumerate(sorted(new, key=lambda s: s["f0"])):
        s["id"] = nid + k
    d["segments"] = sorted(d["segments"] + new, key=lambda s: s["f0"])
    game.write_json("ball_labels", d)
    return new


def page_data(game):
    d = load(game)
    info = ffmpeg.probe(game.path("video"))
    y0, y1 = band(game, info["height"])
    st = game.settings()
    return {"game": game.id, "title": st.get("title") or game.id, "fps": float(game_fps(game)),
            "W": info["width"], "H": info["height"], "band": [y0, y1], "seg_len": d.get("seg_len"),
            "segments": d["segments"], "labels": d["labels"], "counts": counts(game, d)}


# ---------- frames of one segment (the rink band), decoded once, kept as JPEGs
_CACHE, _ORDER, _BUSY, _LOCK = {}, [], {}, threading.Lock()


def _decode(game, seg):
    import cv2
    info = ffmpeg.probe(game.path("video"))
    y0, y1 = band(game, info["height"])
    out = []
    with ffmpeg.Reader(game.path("video"), start=seg["f0"], count=seg["n"], crop=(0, y0, info["width"], y1 - y0)) as r:
        for _, img in r:
            out.append(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
    return out


def segment_frames(game, sid):
    seg = next((s for s in load(game)["segments"] if s["id"] == sid), None)
    if seg is None:
        raise KeyError(f"no segment {sid}")
    key = (game.uid, sid, seg["f0"])
    with _LOCK:
        if key in _CACHE:
            return _CACHE[key]
        ev = _BUSY.get(key)
        mine = ev is None
        if mine:
            ev = _BUSY[key] = threading.Event()
    if not mine:
        ev.wait()
        with _LOCK:
            return _CACHE.get(key, [])
    try:
        fr = _decode(game, seg)
    finally:
        with _LOCK:
            _BUSY.pop(key, None)
    with _LOCK:
        _CACHE[key] = fr
        _ORDER.append(key)
        while len(_ORDER) > 6:
            _CACHE.pop(_ORDER.pop(0), None)
    ev.set()
    return fr


def prefetch(game, sid):
    threading.Thread(target=lambda: _safe(segment_frames, game, sid), daemon=True).start()


def _safe(f, *a):
    try:
        f(*a)
    except Exception:      # noqa: BLE001
        pass


# ================================================================ training material
def _usable(d):
    """segment id -> [(index, frame, label)] of labeled, not unsure frames"""
    L, out = d["labels"], {}
    for s in d["segments"]:
        rows = [(i, s["f0"] + i, L[str(s["f0"] + i)]) for i in range(s["n"])
                if str(s["f0"] + i) in L and L[str(s["f0"] + i)] != "unsure"]
        if rows:
            out[s["id"]] = rows
    return out


def held_out(d):
    """ids of the held-out segments: every 10th labeled one, at least one per game (with >= 3)"""
    ids = sorted(_usable(d))
    out = {i for k, i in enumerate(ids) if k % 10 == 9}
    if not out and len(ids) >= 3:
        out = {ids[-1]}
    return out


def _feet(game, frames):
    if not game.exists("tracks"):
        return {}
    import pandas as pd
    t = pd.read_csv(game.path("tracks"), usecols=["frame", "x1", "y2", "x2"])
    t = t[t.frame.isin(frames)]
    p = np.c_[(t.x1 + t.x2) / 2, t.y2]
    return {f: p[(t.frame == f).to_numpy()] for f in np.unique(t.frame)}


def work_dir(cfg, game):
    return cfg.models_dir / "ball_training" / game.uid


def extract(game, log=print):
    """training windows of one game -> <models>/ball_training/<uid>/ (redone when the labels changed)"""
    import cv2
    import pandas as pd
    d = load(game)
    rows = _usable(d)
    out = work_dir(game.config, game)
    key = hashlib.sha1(json.dumps([d["segments"], d["labels"]], sort_keys=True).encode()).hexdigest()
    stamp = out / "labels.sha1"
    if stamp.exists() and stamp.read_text().strip() == key and (out / "windows.csv").exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("w*.jpg"):
        f.unlink()
    info = ffmpeg.probe(game.path("video"))
    W = info["width"]
    y0, y1 = band(game, info["height"])
    bh = y1 - y0
    if bh < WIN or W < WIN:
        raise ValueError("the rink band is smaller than a training window")
    feet = _feet(game, {f for r in rows.values() for _, f, _ in r})
    hold = held_out(d)
    segs = {s["id"]: s for s in d["segments"]}
    rng = random.Random(1)
    meta = []
    for n_done, (sid, lab) in enumerate(rows.items(), 1):
        imgs = [cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) for b in _decode(game, segs[sid])]
        n = len(imgs)
        if not n:
            continue
        for i, f, v in lab:
            if i >= n:
                continue
            trip = [imgs[max(0, i - 1)], imgs[i], imgs[min(n - 1, i + 1)]]
            ball = (v[0], v[1] - y0) if isinstance(v, list) else None
            wins = []
            if ball:
                for _ in range(2):
                    wins.append(("ball", ball[0] - rng.uniform(24, WIN - 24), ball[1] - rng.uniform(24, WIN - 24)))
            wins.append(("rand", rng.uniform(0, W - WIN), rng.uniform(0, bh - WIN)))
            fp = feet.get(f)
            if fp is not None and len(fp):
                x, y = fp[rng.randrange(len(fp))]
                wins.append(("feet", x - rng.uniform(60, WIN - 60), y - y0 - rng.uniform(80, WIN - 40)))
            for kind, wx, wy in wins:
                wx, wy = int(min(max(0, wx), W - WIN)), int(min(max(0, wy), bh - WIN))
                stack = np.concatenate([im[wy:wy + WIN, wx:wx + WIN] for im in trip], 0)
                bx = by = None
                if ball and 0 <= ball[0] - wx < WIN and 0 <= ball[1] - wy < WIN:
                    bx, by = round(ball[0] - wx, 1), round(ball[1] - wy, 1)
                k = len(meta)
                cv2.imwrite(str(out / f"w{k:06d}.jpg"), stack, [cv2.IMWRITE_JPEG_QUALITY, 95])
                meta.append({"k": k, "seg": sid, "frame": f, "kind": kind, "bx": bx, "by": by,
                             "held_out": int(sid in hold)})
        log(f"  {game.id}: segment {n_done}/{len(rows)}, {len(meta)} windows")
    pd.DataFrame(meta, columns=["k", "seg", "frame", "kind", "bx", "by", "held_out"]).to_csv(out / "windows.csv", index=False)
    stamp.write_text(key)
    return out


# ================================================================ training
def _focal(torch, logit, target):
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1).float()
    lp = -torch.log(p) * (1 - p) ** 2 * pos
    ln = -torch.log(1 - p) * p ** 2 * (1 - target) ** 4 * (1 - pos)
    return (lp.sum() + ln.sum()) / pos.sum().clamp(min=1)


class Windows:
    """training windows (map-style dataset; module level so DataLoader workers can pickle it)"""
    def __init__(self, items, train):
        self.items, self.train = items, train       # (path, bx, by)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        import cv2
        path, bx, by = self.items[k]
        st = cv2.imread(path, cv2.IMREAD_COLOR)
        trip = [st[i * WIN:(i + 1) * WIN] for i in range(3)]
        has = bx is not None
        r = random.Random() if self.train else random.Random(k)
        if self.train:
            s = math.exp(r.uniform(math.log(0.75), math.log(1.35)))
            sz = max(CROP + 2, int(round(WIN * s)))
            s = sz / WIN
            trip = [cv2.resize(t, (sz, sz), interpolation=cv2.INTER_LINEAR) for t in trip]
            if has:
                bx, by = bx * s, by * s
            if has and r.random() < 0.85:
                x0 = int(r.uniform(max(0, bx - CROP + 8), min(sz - CROP, bx - 8) + 1e-6))
                y0 = int(r.uniform(max(0, by - CROP + 8), min(sz - CROP, by - 8) + 1e-6))
            else:
                x0, y0 = r.randrange(sz - CROP + 1), r.randrange(sz - CROP + 1)
            x0, y0 = min(max(0, x0), sz - CROP), min(max(0, y0), sz - CROP)
            trip = [t[y0:y0 + CROP, x0:x0 + CROP] for t in trip]
            if has:
                bx, by = bx - x0, by - y0
                has = 0 <= bx < CROP and 0 <= by < CROP
            if r.random() < 0.5:
                trip = [t[:, ::-1] for t in trip]
                if has:
                    bx = CROP - 1 - bx
            if r.random() < 0.5:
                trip = trip[::-1]
            dh, ss, vv = r.uniform(-12, 12), r.uniform(0.6, 1.4), r.uniform(0.75, 1.25)
            gray = r.random() < 0.1
            out = []
            for t in trip:
                h = cv2.cvtColor(np.ascontiguousarray(t), cv2.COLOR_BGR2HSV).astype(np.float32)
                h[..., 0] = (h[..., 0] + dh / 2) % 180
                h[..., 1] = np.clip(h[..., 1] * ss, 0, 255)
                h[..., 2] = np.clip(h[..., 2] * vv, 0, 255)
                t = cv2.cvtColor(h.astype(np.uint8), cv2.COLOR_HSV2BGR)
                if gray:
                    t = cv2.cvtColor(cv2.cvtColor(t, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
                out.append(t)
            trip, size = out, CROP
        else:
            size = WIN
        tgt = np.zeros((size, size), np.float32)
        if has:
            yy, xx = np.mgrid[0:size, 0:size]
            tgt = np.exp(-((xx - bx) ** 2 + (yy - by) ** 2) / (2 * SIGMA ** 2)).astype(np.float32)
            tgt[min(size - 1, int(round(by))), min(size - 1, int(round(bx)))] = 1.0
        x = np.concatenate(trip, 2).transpose(2, 0, 1).astype(np.float32) / 255.0
        return x, tgt[None], np.array([bx if has else -1.0, by if has else -1.0], np.float32)


def best_f1(R):
    """(F1, threshold) at the best detection threshold: training shifts the score scale, so a fixed
    threshold would judge a network by its calibration instead of how well it finds the ball"""
    best = (0.0, THR)
    for th in np.arange(0.05, 0.951, 0.025):
        det = R[:, 0] >= th
        tp = float((det & (R[:, 2] > 0)).sum())
        fp, fn = float(det.sum()) - tp, float(R[:, 1].sum()) - tp
        f1 = 2 * tp / max(1.0, 2 * tp + fp + fn)
        if f1 > best[0]:
            best = (f1, float(th))
    return best


def _logit(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _load_net(torch, path, dev):
    net = build_net()
    if path:
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["state"])
    return net.to(dev)


def _heat(torch, net, trip, dev, tile=1280, pad=64):
    F = torch.nn.functional
    H, W = trip[0].shape[:2]
    x = torch.from_numpy(np.concatenate(trip, 2).transpose(2, 0, 1).copy()).float()[None] / 255.0
    Hp, Wp = (H + 7) // 8 * 8, (W + 7) // 8 * 8
    x = F.pad(x, (0, Wp - W, 0, Hp - H))
    out = torch.zeros(Hp, Wp)
    with torch.no_grad():
        for x0 in range(0, Wp, tile):
            a, b = max(0, x0 - pad), min(Wp, x0 + tile + pad)
            y = torch.sigmoid(net(x[..., a:b].to(dev)))[0, 0].cpu()
            out[:, x0:min(Wp, x0 + tile)] = y[:, x0 - a:x0 - a + min(tile, Wp - x0)]
    return out[:H, :W].numpy()


def _held_frames(games):
    """the held-out labeled frames of the games on the full rink band: [(jpegs, rows, band top)] per
    segment (kept as JPEGs, decoded when scored)"""
    out = []
    for game in games:
        d = load(game)
        rows = _usable(d)
        segs = {s["id"]: s for s in d["segments"]}
        y0 = band(game, ffmpeg.probe(game.path("video"))["height"])[0]
        for sid in sorted(held_out(d)):
            if rows.get(sid):
                out.append((_decode(game, segs[sid]), rows[sid], y0))
    return out


def _frame_scores(torch, net, held, dev):
    """(top score, ball visible, top peak on the ball) per held-out frame, scored on the full rink
    band as the detection step sees it"""
    import cv2
    was = net.training
    net.eval()
    out = []
    for jpegs, rows, y0 in held:
        imgs = [cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) for b in jpegs]
        n = len(imgs)
        for i, f, v in rows:
            if i >= n:
                continue
            hm = _heat(torch, net, [imgs[max(0, i - 1)], imgs[i], imgs[min(n - 1, i + 1)]], dev)
            j = int(hm.argmax())
            y, x = divmod(j, hm.shape[1])
            vis = isinstance(v, list)
            out.append((float(hm.flat[j]), vis, vis and math.hypot(x - v[0], y + y0 - v[1]) <= TOL))
    net.train(was)
    return np.array(out, float).reshape(-1, 3)


def summary(R, thr):
    """counts at a threshold from _frame_scores rows; false alarms = detections on frames without a
    visible ball, F1 also counts detections in the wrong place"""
    det, vis, on = R[:, 0] >= thr, R[:, 1] > 0, R[:, 2] > 0
    hits, dets = int((det & on).sum()), int(det.sum())
    nvis = int(vis.sum())
    return {"frames": len(R), "visible": nvis, "hits": hits, "detections": dets,
            "false_alarms": int((det & ~vis).sum()), "recall": round(hits / max(1, nvis), 3),
            "precision": round(hits / max(1, dets), 3),
            "f1": round(2 * hits / max(1, 2 * hits + (dets - hits) + (nvis - hits)), 3)}


def evaluate(games, nets, log=print, thr=THR):
    """the held-out frames of the games, full rink band, top peak per frame, for each network:
    {name: summary()}"""
    import torch
    d_ = hw.device()
    dev = torch.device(d_ if d_ in ("mps", "cuda") else "cpu")
    held = _held_frames(games)
    return {k: summary(_frame_scores(torch, _load_net(torch, p, dev), held, dev), thr) for k, p in nets.items() if p}


def train(cfg, games, minutes=None, fresh=False, dest=None, batch=16, lr=None, workers=None, log=print):
    """games: Game objects with ball labels. Returns the report (also written next to the network)."""
    import pandas as pd
    import torch
    if not games:
        raise ValueError("no games with ball labels chosen")
    cur = cfg.model("ball")
    start = None if fresh or not cur.exists() else cur
    minutes = float(minutes or (20 if start else 40))
    lr = lr or (1.5e-4 if start else 2e-3)
    n_lab = sum(counts(g)["usable"] for g in games)
    need = RECOMMEND_TUNE if start else RECOMMEND_SCRATCH
    if n_lab < need:
        log(f"WARNING: {n_lab} labeled frames; {'fine-tuning' if start else 'training from scratch'} "
            f"works better with at least {need}")
    log(f"preparing the training material ({len(games)} game(s), {n_lab} labeled frames)")
    train_items, val_items = [], []
    for g in games:
        w = extract(g, log)
        m = pd.read_csv(w / "windows.csv")
        for r in m.itertuples():
            it = (str(w / f"w{r.k:06d}.jpg"), None if pd.isna(r.bx) else float(r.bx), None if pd.isna(r.by) else float(r.by))
            (val_items if r.held_out else train_items).append(it)
    if not train_items:
        raise ValueError("no training windows: label some frames first")
    d_ = hw.device()
    dev = torch.device(d_ if d_ in ("mps", "cuda") else "cpu")
    workers = workers if workers is not None else (4 if d_ != "cpu" else 2)
    dl = torch.utils.data.DataLoader(Windows(train_items, True), batch_size=batch, shuffle=True, drop_last=True,
                                     num_workers=workers, persistent_workers=workers > 0)
    held = _held_frames(games)       # rounds are judged on these, as the detection step sees the rink
    net = _load_net(torch, start, dev)
    net.train()
    log(f"training {'from the current network' if start else 'from scratch'}: {len(train_items)} windows, "
        f"{sum(len(r) for _, r, _ in held)} held-out frames, {minutes:g} min on {d_}")
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M")
    dest = Path(dest) if dest else cfg.models_dir / f"ball_{stamp}.pt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    meta = {"games": [g.id for g in games], "from": str(start) if start else "scratch"}
    best, t_ref = -1.0, REF_THR
    if held and cur.exists():   # the current network's best threshold: the score scale to keep
        f1c, t_ref = best_f1(_frame_scores(torch, net if start else _load_net(torch, cur, dev), held, dev))
        log(f"  current network: held-out F1 {f1c:.2f} at threshold {t_ref:.2f}")
        if start:               # fine-tuning keeps the starting point unless a round beats it
            best = f1c
            torch.save({"state": net.state_dict(), "epoch": 0, **meta}, dest)
    t0, ep, budget = time.time(), 0, minutes * 60
    while time.time() - t0 < budget:
        ep += 1
        if len(dl) == 0:
            raise ValueError("too few training windows for one batch: label more frames")
        for x, t, _ in dl:
            frac = min(1.0, (time.time() - t0) / budget)
            for gr in opt.param_groups:
                warm = min(1.0, frac / 0.05) if start else 1.0       # fine-tuning: no big first steps
                gr["lr"] = lr * warm * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * frac)))
            loss = _focal(torch, net(x.to(dev)), t.to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            if time.time() - t0 >= budget:
                break
        f1 = best_f1(_frame_scores(torch, net, held, dev))[0] if held else 0.0
        if f1 > best or not held:
            best = f1
            torch.save({"state": net.state_dict(), "epoch": ep, **meta}, dest)
        log(f"  round {ep}: {(time.time() - t0) / 60:.1f} of {minutes:g} min, held-out F1 {f1:.2f}")
    # the later ball steps (path, flights) use score levels of the current network: shift the new
    # one's output so its best threshold sits where the current network's best threshold is
    calib = None
    if held:
        ck = torch.load(dest, map_location="cpu", weights_only=False)
        net = _load_net(torch, None, dev)
        net.load_state_dict(ck["state"])
        t_new = best_f1(_frame_scores(torch, net, held, dev))[1]
        shift = _logit(t_ref) - _logit(t_new)
        net.head.bias.data += shift
        calib = {"best_threshold": round(t_new, 3), "aligned_to": round(t_ref, 3), "logit_shift": round(shift, 3)}
        torch.save({**ck, "state": net.state_dict(), "calibration": calib}, dest)
        log(f"  score scale aligned: best threshold {t_new:.2f} -> {t_ref:.2f}")
    log("comparing the new network with the current one on the held-out frames")
    nets = {"new": dest, **({"current": cur} if cur.exists() else {})}
    cmp_ = {k: summary(_frame_scores(torch, _load_net(torch, p, dev), held, dev), t_ref) for k, p in nets.items()} if held else {}
    report = {"network": str(dest), "made": dt.datetime.now().isoformat(timespec="seconds"), "minutes": minutes,
              "fresh": start is None, "labeled_frames": n_lab, "train_windows": len(train_items),
              "held_out_windows": len(val_items), "best_f1": round(best, 3), "compare": cmp_,
              "threshold": round(t_ref, 3), "calibration": calib, **meta}
    report["better"] = better(cmp_)
    dest.with_suffix(".json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    n, c = cmp_.get("new", {}), cmp_.get("current")
    log(f"new: {n.get('hits', 0)} of {n.get('visible', 0)} balls found, {n.get('false_alarms', 0)} false alarms"
        + (f"; current: {c['hits']} of {c['visible']}, {c['false_alarms']} false alarms" if c else ""))
    log(f"saved {dest} (not used yet: This computer > Networks > Use this network)")
    return report


def better(cmp_):
    """is the new network better on the held-out frames: higher F1 at the shared threshold (older
    reports: more hits, false alarms counted against)"""
    n, c = cmp_.get("new"), cmp_.get("current")
    if not n:
        return False
    if not c:
        return True
    if "f1" in n and "f1" in c:
        return n["f1"] > c["f1"]
    return (n["hits"] - 0.5 * n["false_alarms"]) > (c["hits"] - 0.5 * c["false_alarms"])


def reports(cfg):
    """the trainings on this computer, newest first"""
    out = []
    for p in sorted(cfg.models_dir.glob("ball_*.json"), reverse=True):
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
            r["exists"] = Path(r["network"]).exists()
            out.append(r)
        except (ValueError, KeyError, OSError):
            pass
    return out
