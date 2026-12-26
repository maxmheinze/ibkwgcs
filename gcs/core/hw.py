"""What this machine can do: GPU for the networks, keeping it awake during long runs, a short
summary for the start screen ("detection: Apple GPU, about 2.6 h per game")."""
import contextlib
import ctypes
import os
import platform
import shutil
import subprocess
import sys

from . import ffmpeg

# measured per game (4K Action 6, ~95k frames): Apple M-series GPU; others scaled roughly
DETECT_HOURS = {"mps": 2.6, "cuda": 1.5, "cpu": 30.0}


def compute_installed():
    """True when the compute module (PyTorch + Ultralytics) is installed"""
    try:
        import importlib.util
        return all(importlib.util.find_spec(m) for m in ("torch", "ultralytics"))
    except (ImportError, ValueError):
        return False


def device(prefer=None):
    """'cuda' | 'mps' | 'cpu' for PyTorch; prefer (or GCS_DEVICE) wins when it works"""
    prefer = prefer or os.environ.get("GCS_DEVICE")
    import torch
    ok = {"cpu": True, "cuda": torch.cuda.is_available(),
          "mps": getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()}
    if prefer:
        if not ok.get(prefer):
            raise RuntimeError(f"device {prefer} not available here")
        return prefer
    return "cuda" if ok["cuda"] else "mps" if ok["mps"] else "cpu"


def half_ok(dev):
    """half precision is a speed-up on GPUs, unsupported / slow on CPU"""
    return dev in ("cuda", "mps")


@contextlib.contextmanager
def keep_awake(reason="IBKW Game Center Studio: processing"):
    """No system sleep while the block runs (display may sleep). macOS: caffeinate;
    Windows: SetThreadExecutionState; Linux: systemd-inhibit when available."""
    proc = None
    try:
        if sys.platform == "darwin" and shutil.which("caffeinate"):
            proc = subprocess.Popen(["caffeinate", "-is", "-w", str(os.getpid())])
        elif sys.platform == "win32":
            ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        elif shutil.which("systemd-inhibit"):
            proc = subprocess.Popen(["systemd-inhibit", "--what=sleep:idle", f"--why={reason}",
                                     "--mode=block", "sleep", "infinity"])
        yield
    finally:
        if proc:
            proc.terminate()
        if sys.platform == "win32":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def summary():
    """dict for `gcs doctor` and the start screen"""
    s = {"system": f"{platform.system()} {platform.release()} ({platform.machine()})",
         "python": sys.version.split()[0], "compute_module": compute_installed()}
    try:
        s["ffmpeg"] = ffmpeg.binary("ffmpeg")
        s["encoder_hevc"] = ffmpeg.pick_encoder("hevc")
        s["encoder_h264"] = ffmpeg.pick_encoder("h264")
        s["decoder_accel"] = ffmpeg.hwaccel() or "software"
    except ffmpeg.FFmpegMissing as e:
        s["ffmpeg"] = f"missing: {e}"
    if s["compute_module"]:
        d = device()
        s["device"] = d
        s["detection_hours"] = DETECT_HOURS[d]
        s["detection_advice"] = ("fine" if d != "cpu" else
                                 "not recommended: no suitable GPU, detection would take more than a day")
    return s
