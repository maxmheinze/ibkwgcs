"""Preparing a game's video:

  merge       the camera's chapter files, joined without re-encoding (ffmpeg concat) -> original
  undistort   straighten (lens profile), rotate, crop, lower frame rate -> the game video, one
              interpolation (port of undistort.py video); keyframe every 0.4 s; camera sound kept
  view_copy   1080p H.264 copy for the checking tools (fast to seek in a browser)

Settings: "camera" (lens profile), "fps" (game video frame rate; must divide the camera's),
"undistort" {balance, zoom, vpos, rotate_deg, out_size [w, h] (default: the camera width x 16:9)},
"sources" (the chapter files, in order).
"""
import json
import os
import tempfile
from pathlib import Path

import cv2

from ..core import ffmpeg
from . import lens as L


def merge(game, files=None, log=print, **_):
    files = [str(f) for f in (files or game.settings().get("sources") or [])]
    if not files:
        raise ValueError("choose the camera's files first (Prepare video > camera files)")
    out = game.path("original")
    out.parent.mkdir(parents=True, exist_ok=True)
    if len(files) == 1 and Path(files[0]).resolve() != out.resolve():
        game.link("original", files[0])          # one file: used where it is
        log(f"original: {files[0]} (linked, not copied)")
        return
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as fh:
        for f in files:
            fh.write("file '" + str(Path(f).resolve()).replace("'", "'\\''") + "'\n")
        lst = fh.name
    try:
        tmp = out.with_name(out.stem + ".part" + out.suffix)
        ffmpeg.run(["-f", "concat", "-safe", "0", "-i", lst, "-map", "0:v:0", "-map", "0:a:0?", "-c", "copy",
                    "-movflags", "+faststart", str(tmp)])
        os.replace(tmp, out)
    finally:
        os.remove(lst)
    log(f"merged {len(files)} files -> {out}")


def out_size(st, src_w):
    u = st.get("undistort") or {}
    if u.get("out_size"):
        return tuple(int(v) for v in u["out_size"])
    return src_w, int(round(src_w * 9 / 16 / 2)) * 2


def undistort(game, frames=None, quality="master", dest=None, log=print, **_):
    st = game.settings()
    src = game.path("original")
    info = ffmpeg.probe(src)
    p = L.get(st["camera"], game.config)
    u = st.get("undistort") or {}
    sw, sh = info["width"], info["height"]
    ow, oh = out_size(st, sw)
    sfps = info["fps"]
    fps = st.get("fps") or round(sfps)
    step = round(sfps / fps)
    if abs(sfps / step - fps) > 0.05:
        raise ValueError(f"the game video's frame rate {fps} must divide the camera's {sfps:g}")
    m1, m2 = L.undistort_maps(p, sw, sh, ow, oh, u.get("balance", 1.0), u.get("rotate_deg", 0.0),
                              u.get("zoom", 1.0), u.get("vpos", 0.5))
    out = Path(dest) if dest else game.path("video")
    n = 0
    total = (frames or info["frames"] // step)
    with ffmpeg.Reader(src, step=step, count=(frames * step if frames else None)) as rd, \
            ffmpeg.Writer(out, ow, oh, fps, codec="hevc", quality=quality, gop=round(0.4 * fps)) as w:
        for _, img in rd:
            w.write(cv2.remap(img, m1, m2, cv2.INTER_LINEAR))
            n += 1
            if n % 2000 == 0:
                log(f"  {n}/{total} frames")
    ffmpeg.copy_audio(out, src, [(0, n * step)], sfps)    # camera sound, frame n = n / fps s
    if not st.get("fps") and not dest:
        game.update_settings({"fps": fps})
    log(f"{n} frames ({ow}x{oh}, {fps} fps) -> {out}")


def view_copy(game, log=print, **_):
    src = game.path("video")
    out = game.path("view")
    fps = ffmpeg.fps(src)
    tmp = out.with_name(out.stem + ".part" + out.suffix)
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg.run(["-i", str(src), "-map", "0:v:0", "-map", "0:a:0?", "-vf", "scale=1920:-2:flags=area"]
               + ffmpeg.encode_args("h264", "web") + ["-g", str(round(0.4 * fps)), "-c:a", "aac", "-b:a", "128k",
                                                      "-movflags", "+faststart", str(tmp)])
    os.replace(tmp, out)
    log(f"viewing copy -> {out}")
