"""Running a media export (the GUI and `gcs export-media` both come here)."""
import importlib
import time
from pathlib import Path

from .catalog import EXPORT_BY_ID


class ExportRefused(RuntimeError):
    pass


def missing(game, export_id):
    x = EXPORT_BY_ID[export_id]
    miss = [k for k in x.needs if not game.exists(k)]
    if x.prepare_file and not game.exists(x.prepare_file):
        miss.append(x.prepare_file)
    return miss


def default_dest(game, export_id, folder):
    x = EXPORT_BY_ID[export_id]
    st = game.settings()
    stem = f"{st.get('date') or ''}_{(st.get('opponent') or {}).get('short') or game.id}_{export_id}".strip("_")
    ext = x.output[5:] if x.output.startswith("file:") else ""
    return Path(folder).expanduser() / (stem + ext)


def run(game, export_id, dest, log=print, **options):
    if export_id not in EXPORT_BY_ID:
        raise ExportRefused(f"unknown export {export_id!r}; exports: {', '.join(EXPORT_BY_ID)}")
    x = EXPORT_BY_ID[export_id]
    miss = missing(game, export_id)
    if miss:
        raise ExportRefused(f"{x.title}: missing {', '.join(miss)}")
    dest = Path(dest).expanduser()
    if x.output == "folder":
        dest.mkdir(parents=True, exist_ok=True)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
    mod, fn = x.func.split(":")
    t0 = time.time()
    getattr(importlib.import_module(mod), fn)(game, dest, log=log, **options)
    log(f"{x.title} -> {dest} ({time.time() - t0:.0f} s)")
    return dest
