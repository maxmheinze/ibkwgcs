"""The processing module (PyTorch, Ultralytics, EasyOCR): installed on demand into the Studio's own
Python environment with uv (the installers ship uv; in a development checkout uv or pip from PATH).
On Windows / Linux with an Nvidia card uv picks the matching CUDA build of PyTorch."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # the folder with gcs/, requirements-*.txt
EASYOCR = "easyocr==1.7.2"


def uv():
    """path of uv, or None (then pip of this Python is used)"""
    for c in (os.environ.get("GCS_UV"), shutil.which("uv")):
        if c and Path(c).is_file():
            return c
    return None


def requirements(name):
    p = ROOT / f"requirements-{name}.txt"
    if not p.exists():
        raise FileNotFoundError(f"{p.name} is missing from the Studio's folder ({ROOT})")
    return p


def _pip(args, log):
    u = uv()
    if u:
        cmd = [u, "pip", "install", "--python", sys.executable] + args
    else:
        cmd = [sys.executable, "-m", "pip", "install"] + args
    log("$ " + " ".join(Path(c).name if i == 0 else c for i, c in enumerate(cmd)))
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        line = line.rstrip()
        if line:
            log("  " + line)
    if p.wait():
        raise RuntimeError(f"installing failed (exit code {p.returncode}); see the lines above")


def compute(log=print):
    """install (or update) the processing module; idempotent"""
    req = requirements("compute")
    args = ["-r", str(req)]
    if uv() and sys.platform != "darwin":
        args += ["--torch-backend", "auto"]          # CUDA build when an Nvidia driver is there
    log("installing the processing module (PyTorch, Ultralytics; about 1-3 GB, a few minutes)")
    _pip(args, log)
    _pip(["--no-deps", EASYOCR], log)                  # without its own OpenCV (it would shadow ours)
    from importlib import invalidate_caches
    invalidate_caches()
    try:                                                # the start script updates it after Studio updates
        (Path(sys.prefix) / ".compute").write_text("1")
    except OSError:
        pass
    log("processing module installed")
