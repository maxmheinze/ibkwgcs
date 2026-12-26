"""Ball detection over a game (port of ball_train.py detect): a small U-Net that sees three
consecutive frames and outputs a ball heatmap for the middle one; up to 5 peaks per frame (score
>= 0.1) over the rink band. Frames: the running clock +- 3 s, or the marked periods before the clock
exists (the choice is kept so a resumed run keeps its pieces). Resumable in pieces of 1500 frames.
Output: frame, rank, x, y, score (full-frame pixels)."""
import json
import time

import numpy as np
import pandas as pd

from ..core import ffmpeg, hw
from ..core.settings import game_fps


def _torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    return torch, nn, F


def build_net():
    torch, nn, F = _torch()

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class Net(nn.Module):
        def __init__(self, c=(16, 32, 64, 128)):
            super().__init__()
            self.e1, self.e2, self.e3, self.e4 = block(9, c[0]), block(c[0], c[1]), block(c[1], c[2]), block(c[2], c[3])
            self.d3, self.d2, self.d1 = block(c[3] + c[2], c[2]), block(c[2] + c[1], c[1]), block(c[1] + c[0], c[0])
            self.head = nn.Conv2d(c[0], 1, 1)
            self.head.bias.data.fill_(-4.0)

        def forward(self, x):
            e1 = self.e1(x)
            e2 = self.e2(F.max_pool2d(e1, 2))
            e3 = self.e3(F.max_pool2d(e2, 2))
            e4 = self.e4(F.max_pool2d(e3, 2))
            up = lambda t: F.interpolate(t, scale_factor=2, mode="nearest")  # noqa: E731
            d3 = self.d3(torch.cat([up(e4), e3], 1))
            d2 = self.d2(torch.cat([up(d3), e2], 1))
            d1 = self.d1(torch.cat([up(d2), e1], 1))
            return self.head(d1)
    return Net()


def peaks(net, trip, dev, k=5, thr=0.1, nms=9):
    torch, nn, F = _torch()
    H, W = trip[0].shape[:2]
    x = torch.from_numpy(np.concatenate(trip, 2).transpose(2, 0, 1).copy()).float()[None] / 255.0
    Hp, Wp = (H + 7) // 8 * 8, (W + 7) // 8 * 8
    x = F.pad(x, (0, Wp - W, 0, Hp - H)).to(dev)
    with torch.no_grad():
        p = torch.sigmoid(net(x))[..., :H, :W]
        m = F.max_pool2d(p, nms, 1, nms // 2)
        p = torch.where((p == m) & (p >= thr), p, torch.zeros_like(p)).flatten()
        sc, idx = p.topk(k)
    sc, idx = sc.cpu().numpy(), idx.cpu().numpy()
    return [(int(i % W), int(i // W), float(s)) for s, i in zip(sc, idx) if s > 0]


def band(game, H, pad_up=250, pad_down=60):
    """pixel rows of the rink outline + room above for a lofted ball"""
    r = game.read_json("rink")
    pts = np.array(r.get("rink_polygon") or r["corners_px"], float).reshape(-1, 2)
    y0, y1 = int(max(0, pts[:, 1].min() - pad_up)), int(pts[:, 1].max() + pad_down)
    return max(0, y0) // 2 * 2, min(H, y1 + 1) // 2 * 2


def spans_of(game, mode, pad_frames):
    if mode == "clock":
        clock = game.read_json("clock")
        spans = []
        for p_ in clock["periods"]:
            for s0, s1, *_ in p_["running"]:
                s0, s1 = max(p_["start_frame"], s0 - pad_frames), min(p_["end_frame"], s1 + pad_frames)
                if spans and s0 <= spans[-1][1]:
                    spans[-1][1] = max(spans[-1][1], s1)
                else:
                    spans.append([s0, s1])
        return spans
    return [[p_["start_frame"], p_["end_frame"]] for p_ in game.read_json("periods")["periods"]]


# 0.7.0: the default ball detector (trained on IBKW's games), downloaded on first use like the
# player detector; a release asset of its own so it doesn't change with every app version
DEFAULT_URL = "https://github.com/maxmheinze/ibkwgcs/releases/download/models-1/ball.pt"


class NoBallNetwork(RuntimeError):
    pass


def network(cfg, log=print):
    """path of the ball detector to use; the default one is downloaded once when it is missing"""
    p = cfg.model("ball")
    if p.exists():
        return p
    if (cfg.data.get("models") or {}).get("ball"):
        raise NoBallNetwork(f"the chosen ball detector is missing ({p}): choose another one in This computer > "
                            f"Networks, or go back to the default")
    import urllib.request
    log(f"downloading the default ball detector ({DEFAULT_URL})")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".part")
    try:
        req = urllib.request.Request(DEFAULT_URL, headers={"User-Agent": "Game-Center-Studio"})
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as fh:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                fh.write(b)
        tmp.replace(p)
    except Exception as e:      # noqa: BLE001
        tmp.unlink(missing_ok=True)
        raise NoBallNetwork(f"no ball detector on this computer and the download failed ({e}). Choose a file or "
                            f"train one in This computer > Networks, or switch Ball data off in the game settings")
    return p


def run(game, model=None, pad=3.0, chunk=1500, periods=False, limit=None, dest=None, log=print, **_):
    torch, nn, F = _torch()
    d = hw.device()
    dev = torch.device(d if d in ("mps", "cuda") else "cpu")
    ck = torch.load(model or network(game.config, log), map_location="cpu", weights_only=False)
    net = build_net()
    net.load_state_dict(ck["state"])
    net.to(dev).eval()
    video = game.path("video")
    info = ffmpeg.probe(video)
    W, H = info["width"], info["height"]
    fps = game_fps(game)
    y0, y1 = band(game, H)
    h = y1 - y0
    parts = game.cache("parts", "ball")
    mode_file = parts / "frames.txt"
    if mode_file.exists():
        mode = mode_file.read_text().strip()
    else:
        mode = "clock" if game.exists("clock") and not periods else "periods"
        mode_file.write_text(mode + "\n")
    spans = spans_of(game, mode, round(pad * fps))
    chunks = [(c, min(c + chunk, s1)) for s0, s1 in spans for c in range(s0, s1, chunk)]
    if limit:
        chunks = [(c0, min(c1, c0 + limit)) for c0, c1 in chunks[:1]]
    todo = [c for c in chunks if not (parts / f"{c[0]}.csv").exists()]
    left = sum(c1 - c0 for c0, c1 in todo)
    log(f"ball: {sum(c1 - c0 for c0, c1 in chunks)} frames in {len(chunks)} pieces ({mode}), {left} still to do")
    t0, done = time.time(), 0
    for c0, c1 in todo:
        r0 = max(0, c0 - 1)
        frames, rows = {}, []
        with ffmpeg.Reader(video, start=r0, count=c1 + 1 - r0, crop=(0, y0, W, h)) as rd:
            it = iter(rd)

            def read():
                try:
                    f, img = next(it)
                    frames[f] = img
                except StopIteration:
                    pass
            for _ in range(r0, min(c0 + 2, c1 + 1)):
                read()
            for f in range(c0, c1):
                if f + 2 <= c1:
                    read()
                if f not in frames:
                    continue
                trip = [frames.get(f - 1, frames[f]), frames[f], frames.get(f + 1, frames[f])]
                for rank, (x, y, sc) in enumerate(peaks(net, trip, dev)):
                    rows.append((f, rank, x, y + y0, round(sc, 4)))
                frames.pop(f - 1, None)
                done += 1
                if done % 1000 == 0:
                    rate = done / (time.time() - t0)
                    log(f"  ball: {done}/{left} frames, {rate:.1f}/s, {(left - done) / rate / 3600:.1f} h left")
        tmp = parts / f"{c0}.csv.tmp"
        pd.DataFrame(rows, columns=["frame", "rank", "x", "y", "score"]).to_csv(tmp, index=False)
        tmp.replace(parts / f"{c0}.csv")
    allp = pd.concat([pd.read_csv(parts / f"{c0}.csv") for c0, _ in chunks], ignore_index=True).sort_values(["frame", "rank"])
    out = dest or game.out("ball_det")
    allp.to_csv(out, index=False)
    log(f"ball: {len(allp)} peaks in {allp.frame.nunique()} frames")
