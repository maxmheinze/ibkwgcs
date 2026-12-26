"""The largest black-free 16:9 window of the game video (port of framing.py): output videos are
zoomed past the black undistortion borders. Border = the black area connected to the left / right
image edge in every sampled frame; the window as high up as possible, centered."""
import json

import cv2
import numpy as np

from ..core import ffmpeg


def border_mask(video, samples=6):
    n = ffmpeg.probe(video)["frames"]
    masks = [ffmpeg.frame(video, int(f)).max(axis=2) < 10 for f in np.linspace(n * 0.1, n * 0.9, samples).astype(int)]
    dark = np.logical_and.reduce(masks).astype(np.uint8)
    _, lab = cv2.connectedComponents(dark)
    edge = set(np.unique(lab[:, 0])) | set(np.unique(lab[:, -1]))
    edge.discard(0)
    black = np.isin(lab, list(edge)).astype(np.uint8)
    return cv2.dilate(black, np.ones((5, 5), np.uint8)).astype(bool)


def content_crop(black, aspect=16 / 9):
    h, w = black.shape
    ii = np.pad(black.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    def free(x0, y0, W, H):
        return ii[y0 + H, x0 + W] - ii[y0, x0 + W] - ii[y0 + H, x0] + ii[y0, x0] == 0

    for H in range(h - h % 2, 300, -2):
        W = int(round(H * aspect))
        if W > w:
            continue
        xs = sorted(range(0, w - W + 1, 2), key=lambda x: abs(x - (w - W) / 2))
        for y0 in range(0, h - H + 1, 2):
            for x0 in xs:
                if free(x0, y0, W, H):
                    return (int(x0), int(y0), int(W), int(H))
    return (0, 0, w, h)


def content_crop_step(game, log=print, **_):
    video = game.path("video")
    black = border_mask(video)
    crop = content_crop(black)
    out = game.path("crop")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"crop": list(crop), "zoom": round(black.shape[1] / crop[2], 4)}, indent=1),
                   encoding="utf-8")
    log(f"black-free window {crop} (zoom {black.shape[1] / crop[2]:.2f}x)")
    return crop


def zoom(img, crop, size=(1920, 1080)):
    x0, y0, w, h = crop
    return cv2.resize(img[y0:y0 + h, x0:x0 + w], size, interpolation=cv2.INTER_AREA if w > size[0] else cv2.INTER_CUBIC)
