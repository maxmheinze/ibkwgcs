"""Second camera of a game (as for the October games): its video (linked, per machine), the time
mapping and the lens + pose per recording piece (copied into the game folder)."""
import json
import shutil
from pathlib import Path

CHECK = {"alt_sync": ("pieces", ("alt_start", "alt_end", "scale", "offset_scaled")),
         "alt_pose": ("pieces", ("rvec", "tvec"))}


def put(game, key, path):
    """copy a time mapping (alt_<g>.json) or lens + pose file (altcam_<g>.json) into the game
    folder, after checking it is one"""
    if key not in CHECK:
        raise ValueError(f"{key}: not an extra-camera file (alt_sync, alt_pose)")
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    lst, fields = CHECK[key]
    if not d.get(lst) or any(f not in pc for pc in d[lst] for f in fields):
        raise ValueError(f"{Path(path).name} is not a {'time mapping' if key == 'alt_sync' else 'lens + pose'} "
                         f"file (needs {lst} with {', '.join(fields)})")
    if key == "alt_pose" and not all(k in d for k in ("size", "f", "k")):
        raise ValueError(f"{Path(path).name}: lens (size, f, k) missing")
    dst = game.path(key)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, dst)
    return dst


def check(game):
    """what is missing for the second camera, and whether the pieces of both files match"""
    miss = [k for k in ("alt_video", "alt_sync", "alt_pose") if not game.exists(k)]
    if miss:
        return miss, None
    a, c = game.read_json("alt_sync"), game.read_json("alt_pose")
    if len(a["pieces"]) != len(c["pieces"]):
        return [], f"{len(a['pieces'])} pieces in the time mapping, {len(c['pieces'])} in the pose file"
    return [], None
