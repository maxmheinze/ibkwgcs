"""Build gcs/assets/lenses.json.gz: action-camera lens profiles from the Gyroflow lens profile
database (https://github.com/gyroflow/lens_profiles, CC0 1.0 public domain).

    git clone --depth 1 https://github.com/gyroflow/lens_profiles.git /tmp/lens_profiles
    python3 dev/build_lens_db.py /tmp/lens_profiles

Kept: action cameras (and small FPV / action-style cameras), OpenCV fisheye profiles without a
digital lens (GoPro SuperView / HyperView need a second warp, left out). Names cleaned up; per
camera setting (brand, model, lens, setting, size, fps) the best profile is kept: official
first, then the lowest calibration error, then the most calibration images.
"""
import collections
import datetime as dt
import gzip
import json
import re
import subprocess
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "gcs" / "assets"

ACTION_BRANDS = {
    "gopro": "GoPro", "insta360": "Insta360", "akaso": "AKASO", "sjcam": "SJCAM", "runcam": "RunCam",
    "eken": "EKEN", "apeman": "APEMAN", "mobius": "Mobius", "thieye": "ThiEYE", "crosstour": "Crosstour",
    "campark": "Campark", "drift": "Drift", "sioeye": "Sioeye", "wolfang": "Wolfang", "aee": "AEE",
    "cotuo": "COTUO", "niceboy": "Niceboy", "evolio": "Evolio", "blaupunkt": "Blaupunkt", "victure": "Victure",
    "vantop": "Vantop", "caddx": "Caddx", "foxeer": "Foxeer", "walksnail": "Walksnail", "hawkeye": "Hawkeye",
    "xtu": "XTU", "dji": "DJI", "xiaomi": "Xiaomi", "yi": "YI", "sony": "Sony", "garmin": "Garmin",
    "olfi": "Olfi", "denver": "Denver", "rollei": "Rollei", "midland": "Midland", "contour": "Contour",
}


def keep_model(brand, model):
    m = model.lower()
    if brand == "dji":
        return "action" in m or "pocket" in m or m.strip() == "osmo"
    if brand == "xiaomi":
        return bool(re.search(r"\byi\b|mijia|action", m))
    if brand == "sony":
        return bool(re.search(r"fdr-x|hdr-as|hdr-az|rx0|action", m))
    if brand == "garmin":
        return "virb" in m
    return True


def clean_model(brand, model):
    m = " ".join(model.replace("_", " ").split())
    if brand == "gopro":
        m = re.sub(r"(?i)\bhero\s*(\d+)\+?", lambda x: "HERO" + x.group(1) + ("+" if "+" in x.group(0) else ""), m)
        m = re.sub(r"(?i)\bhero\b", "HERO", m)
        m = re.sub(r"(?i)\b(black|silver|white|session|mini|max)\b", lambda x: x.group(1).capitalize(), m)
    if brand == "dji":
        mm = re.search(r"(?i)action\s*(\d*)", m)
        if mm:
            m = "Osmo Action" + (f" {mm.group(1)}" if mm.group(1) else "")
        mm = re.search(r"(?i)pocket\s*(\d*)", m)
        if mm and "action" not in m.lower():
            m = "Osmo Pocket" + (f" {mm.group(1)}" if mm.group(1) else "")
    if brand == "xiaomi":
        if re.search(r"(?i)\byi\b", m):
            m = re.sub(r"(?i)\byi\b", "YI", m)
            m = re.sub(r"(?i)\s*action\s*(cam(é|e)ra|cam)?", " Action", m).strip()
    return m.strip()


def aspect(w, h):
    from math import gcd
    g = gcd(w, h)
    a, b = w // g, h // g
    for (x, y) in ((16, 9), (4, 3), (9, 16), (3, 4), (8, 7), (21, 9), (1, 1)):
        if abs(w / h - x / y) < 0.02:
            return f"{x}:{y}"
    return f"{a}:{b}"


def main(src):
    src = Path(src)
    commit = subprocess.run(["git", "-C", str(src), "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    best = {}
    n_all = n_kept = 0
    for f in sorted(src.rglob("*.json")):
        try:
            x = json.loads(f.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError):
            continue
        n_all += 1
        b = (x.get("camera_brand") or "").strip().lower()
        if b not in ACTION_BRANDS or not keep_model(b, x.get("camera_model") or ""):
            continue
        if x.get("digital_lens") or (x.get("distortion_model") not in (None, "opencv_fisheye")):
            continue
        fp = x.get("fisheye_params") or {}
        K, D = fp.get("camera_matrix"), fp.get("distortion_coeffs")
        cd = x.get("calib_dimension") or {}
        if not (K and D and len(D) == 4 and cd.get("w") and cd.get("h")):
            continue
        brand = ACTION_BRANDS[b]
        model = clean_model(b, x.get("camera_model") or "")
        lens = " ".join((x.get("lens_model") or "").split())
        setting = " ".join((x.get("camera_setting") or "").split())
        note = " ".join((x.get("note") or "").split())
        if note and len(note) <= 40 and note.lower() not in setting.lower():
            setting = f"{setting} {note}".strip()
            note = ""
        w, h = int(cd["w"]), int(cd["h"])
        fps = round(float(x.get("fps") or 0), 2)
        key = (brand, model.lower(), lens.lower(), setting.lower(), w, h, round(fps))
        rank = (0 if x.get("official") else 1, fp.get("RMS_error") or 99, -(x.get("num_images") or 0))
        item = {"brand": brand, "model": model, "lens": lens, "setting": setting, "w": w, "h": h,
                "aspect": aspect(w, h), "fps": fps, "K": K, "D": D, "rms": fp.get("RMS_error"), "note": note[:300],
                "official": bool(x.get("official")), "source": f"gyroflow:{f.relative_to(src).as_posix()}"}
        n_kept += 1
        if key not in best or rank < best[key][0]:
            best[key] = (rank, item)
    # one spelling per model ("OneR", "ONE R", "One R" -> the most common one)
    spell = collections.defaultdict(collections.Counter)
    for v in best.values():
        spell[(v[1]["brand"], re.sub(r"[^a-z0-9+]", "", v[1]["model"].lower()))][v[1]["model"]] += 1
    for v in best.values():
        i = v[1]
        i["model"] = spell[(i["brand"], re.sub(r"[^a-z0-9+]", "", i["model"].lower()))].most_common(1)[0][0]
    items = sorted((v[1] for v in best.values()),
                   key=lambda i: (i["brand"], i["model"].lower(), i["lens"].lower(), -i["w"], i["fps"]))
    for n, i in enumerate(items):
        i["id"] = re.sub(r"[^a-z0-9]+", "-", f"{i['brand']} {i['model']} {i['lens']} {i['setting']} {i['w']}x{i['h']} {i['fps']}".lower()).strip("-")
    ids = collections.Counter(i["id"] for i in items)
    for i in items:
        if ids[i["id"]] > 1:
            i["id"] += "-" + i["source"].split("/")[-1][:6].lower()
    db = {"source": "Gyroflow lens profile database, https://github.com/gyroflow/lens_profiles "
                    f"(CC0 1.0 public domain), commit {commit}, built {dt.date.today().isoformat()}",
          "profiles": items}
    OUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT / "lenses.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(db, fh, ensure_ascii=False, separators=(",", ":"))
    (OUT / "LENSES_LICENSE.txt").write_text(
        "Lens profiles in lenses.json.gz come from the Gyroflow lens profile database\n"
        "https://github.com/gyroflow/lens_profiles, dedicated to the public domain under CC0 1.0\n"
        "(https://creativecommons.org/publicdomain/zero/1.0/). Thanks to Gyroflow and every\n"
        "contributor who calibrated a camera.\n", encoding="utf-8")
    models = {(i["brand"], i["model"]) for i in items}
    print(f"{n_all} profiles read, {n_kept} action-camera fisheye profiles, {len(items)} after keeping "
          f"the best per setting; {len(models)} camera models, "
          f"{len({i['brand'] for i in items})} brands -> {OUT / 'lenses.json.gz'} "
          f"({(OUT / 'lenses.json.gz').stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main(sys.argv[1])
