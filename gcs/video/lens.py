"""Camera lens profiles: which fisheye model straightens a camera's video.

Three sources, in this order in every list:
  verified   profiles this team has used on real games
  imported   profiles imported on this machine (config.lens_dir): a Gyroflow lens profile
             (.json), or our own format {brand, model, lens, setting, w, h, fps, K, D}
  shipped    action cameras from the Gyroflow lens profile database (CC0, assets/lenses.json.gz,
             built by dev/build_lens_db.py)

A profile is an OpenCV fisheye model (K 3x3, D k1..k4) for the frame size it was calibrated at
(w x h). A video of the same aspect at another size uses K scaled; another aspect (a crop mode
of the camera) needs its own profile.
"""
import functools
import gzip
import json
import re
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / "assets"

VERIFIED = [
    {"id": "ibkw-dji-osmo-action-6-wide-3840x2160", "brand": "DJI", "model": "Osmo Action 6", "lens": "Wide",
     "setting": "RockSteady off", "w": 3840, "h": 2160, "aspect": "16:9", "fps": 100.0,
     "K": [[1473.1207275390625, 0.0, 1920.0], [0.0, 1473.1207275390625, 1080.0], [0.0, 0.0, 1.0]],
     "D": [0.15513, 0.13714, -0.09386, 0.00417], "rms": None, "official": True,
     "note": "From the camera's own metadata track (the same in every clip); used for the "
             "November 2026 games. Same lens model at every frame rate.",
     "source": "verified"},
    {"id": "ibkw-gopro-hero7-silver-wide-1920x1440", "brand": "GoPro", "model": "HERO7 Silver", "lens": "Wide",
     "setting": "EIS-Y", "w": 1920, "h": 1440, "aspect": "4:3", "fps": 30.0,
     "K": [[928.9235195010089, 0.0, 965.7440994333168], [0.0, 928.49137864704, 715.9777125534939], [0.0, 0.0, 1.0]],
     "D": [0.11497029913333824, -0.04861042253188661, 0.01671361318143706, 0.0009865134381632635],
     "rms": None, "official": False,
     "note": "Gyroflow community profile GoPro_HERO7 Silver_Wide_EIS-Y_1440p_4by3_1920x1440-30.01fps; "
             "used for the October 2026 games.",
     "source": "verified"},
]
DEFAULT_ID = VERIFIED[0]["id"]


class LensError(ValueError):
    pass


@functools.lru_cache(maxsize=1)
def shipped():
    with gzip.open(ASSETS / "lenses.json.gz", "rt", encoding="utf-8") as fh:
        db = json.load(fh)
    for p in db["profiles"]:
        p["source"] = "shipped"
    return db["profiles"]


def imported(config=None):
    from ..core.config import Config
    d = (config or Config()).lens_dir
    out = []
    for f in sorted(d.glob("*.json")) if d.exists() else []:
        try:
            p = json.loads(f.read_text(encoding="utf-8"))
            p["source"] = "imported"
            out.append(p)
        except ValueError:
            continue
    return out


def profiles(config=None):
    return VERIFIED + imported(config) + shipped()


def get(pid, config=None):
    for p in profiles(config):
        if p["id"] == pid:
            return p
    raise LensError(f"unknown camera profile {pid}")


def label(p):
    """one line for the camera menu: which camera settings the profile is for"""
    fps = f"{p['fps']:g} fps" if p.get("fps") else "any fps"
    bits = [f"{p['brand']} {p['model']}", p.get("lens"), p.get("setting"),
            f"{p['w']}×{p['h']} ({p.get('aspect') or aspect(p['w'], p['h'])})", fps]
    return " · ".join(b for b in bits if b)


def aspect(w, h):
    for x, y in ((16, 9), (4, 3), (9, 16), (3, 4), (8, 7), (21, 9), (1, 1)):
        if abs(w / h - x / y) < 0.02:
            return f"{x}:{y}"
    return f"{w}:{h}"


def from_gyroflow(x):
    fp = x.get("fisheye_params") or {}
    cd = x.get("calib_dimension") or {}
    if x.get("digital_lens"):
        raise LensError("profiles with a digital lens (SuperView, HyperView) are not supported: "
                        "record in a plain wide mode")
    if x.get("distortion_model") not in (None, "opencv_fisheye"):
        raise LensError(f"lens model {x.get('distortion_model')} is not supported (OpenCV fisheye only)")
    return {"brand": (x.get("camera_brand") or "").strip(), "model": (x.get("camera_model") or "").strip(),
            "lens": (x.get("lens_model") or "").strip(), "setting": (x.get("camera_setting") or "").strip(),
            "w": cd.get("w"), "h": cd.get("h"), "fps": x.get("fps"), "K": fp.get("camera_matrix"),
            "D": fp.get("distortion_coeffs"), "rms": fp.get("RMS_error"), "note": x.get("note") or ""}


def check(p):
    errs = []
    if not p.get("brand") or not p.get("model"):
        errs.append("brand and model are needed")
    if not (isinstance(p.get("w"), int) and isinstance(p.get("h"), int) and p["w"] > 0 and p["h"] > 0):
        errs.append("w and h (calibration frame size in pixels) are needed")
    K, D = np.asarray(p.get("K") or [], float), np.asarray(p.get("D") or [], float)
    if K.shape != (3, 3) or K[0, 0] <= 0 or K[1, 1] <= 0:
        errs.append("K must be a 3x3 camera matrix with positive focal lengths")
    if D.shape != (4,):
        errs.append("D must be the 4 fisheye coefficients k1..k4")
    if errs:
        raise LensError("; ".join(errs))


def import_profile(path, config=None):
    """a Gyroflow lens profile or our own format -> saved on this machine; returns it"""
    from ..core.config import Config
    from ..core.layout import write_json
    x = json.loads(Path(path).read_text(encoding="utf-8"))
    p = from_gyroflow(x) if "fisheye_params" in x or "calib_dimension" in x else dict(x)
    for k in ("w", "h"):
        if isinstance(p.get(k), float) and p[k].is_integer():
            p[k] = int(p[k])
    check(p)
    p["aspect"] = aspect(p["w"], p["h"])
    p["id"] = "user-" + re.sub(r"[^a-z0-9]+", "-", f"{p['brand']} {p['model']} {p.get('lens', '')} "
                                                   f"{p.get('setting', '')} {p['w']}x{p['h']}".lower()).strip("-")
    p.pop("source", None)
    config = config or Config()
    write_json(config.lens_dir / f"{p['id']}.json", p)
    p["source"] = "imported"
    return p


def suggest(width, height, fps=None, config=None, limit=20):
    """profiles that fit a video: same aspect first, then nearest size and frame rate"""
    a = width / height

    def score(p):
        same = abs(p["w"] / p["h"] - a) < 0.01
        return (p["source"] != "verified", not same, abs(np.log(p["w"] / width)),
                abs((p.get("fps") or fps or 0) - (fps or 0)))
    return sorted((p for p in profiles(config) if abs(p["w"] / p["h"] - a) < 0.01), key=score)[:limit]


def model(p, width, height):
    """K, D for a video of this size (same aspect as the profile: K scaled)"""
    if abs(width / height - p["w"] / p["h"]) > 0.01:
        raise LensError(f"the video is {width}x{height} ({aspect(width, height)}), the profile is for "
                        f"{p['w']}x{p['h']} ({aspect(p['w'], p['h'])}): pick a profile of this recording mode")
    s = width / p["w"]
    K = np.asarray(p["K"], float).copy()
    K[:2] *= s
    return K, np.asarray(p["D"], float)


def undistort_maps(p, src_w, src_h, out_w, out_h, balance=1.0, rotate_deg=0.0, zoom=1.0, vpos=0.5):
    """maps from output pixels to source pixels, one interpolation for straighten + rotate +
    crop (port of undistort.build_maps): balance 0 = only valid pixels, 1 = the whole view;
    rotate_deg counterclockwise; the out_w x out_h window is centered horizontally and placed
    vertically by vpos (0 top, 1 bottom)"""
    import cv2
    K, D = model(p, src_w, src_h)
    newK = output_K(p, src_w, src_h, out_w, out_h, balance, zoom, vpos)
    a = np.deg2rad(rotate_deg)
    R = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return cv2.fisheye.initUndistortRectifyMap(K, D, R, newK, (out_w, out_h), cv2.CV_16SC2)


def output_K(p, src_w, src_h, out_w, out_h, balance=1.0, zoom=1.0, vpos=0.5):
    """camera matrix of the straightened video (pinhole; what undistort_maps renders into):
    used by the ball height fit to turn the rink homography into a 3D camera"""
    import cv2
    K, D = model(p, src_w, src_h)
    newK = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, D, (src_w, src_h), np.eye(3),
                                                                  balance=balance).copy()
    newK[0, 0] *= zoom
    newK[1, 1] *= zoom
    newK[0, 2] -= (src_w - out_w) / 2
    newK[1, 2] -= (src_h - out_h) * vpos
    return newK
