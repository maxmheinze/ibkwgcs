"""ffmpeg in one place: finding the binaries, probing videos, reading frames, writing videos,
choosing the hardware encoder / decoder of this machine.

Every video read or write in the Studio goes through Reader / Writer here, so the platform
differences (VideoToolbox on macOS, NVENC/CUDA on Nvidia, QSV on Intel, AMF on AMD, VAAPI on
Linux, the software encoders everywhere) are handled once.
"""
import functools
import json
import os
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

# encoder candidates per codec, best first; each with its quality option builder
# quality: 0 (draft) .. 100 (archival); "web" ~ 70, "master" ~ 85
_ENCODERS = {
    "hevc": [
        ("hevc_videotoolbox", lambda q: ["-q:v", str(round(q))]),
        ("hevc_nvenc", lambda q: ["-rc", "vbr", "-cq", str(_crf(q, 18, 38)), "-preset", "p5"]),
        ("hevc_qsv", lambda q: ["-global_quality", str(_crf(q, 18, 38))]),
        ("hevc_amf", lambda q: ["-rc", "cqp", "-qp_i", str(_crf(q, 18, 38)), "-qp_p", str(_crf(q, 18, 38))]),
        ("libx265", lambda q: ["-crf", str(_crf(q, 18, 34)), "-preset", "medium"]),
    ],
    "h264": [
        ("h264_videotoolbox", lambda q: ["-q:v", str(round(q))]),
        ("h264_nvenc", lambda q: ["-rc", "vbr", "-cq", str(_crf(q, 16, 34)), "-preset", "p5"]),
        ("h264_qsv", lambda q: ["-global_quality", str(_crf(q, 16, 34))]),
        ("h264_amf", lambda q: ["-rc", "cqp", "-qp_i", str(_crf(q, 16, 34)), "-qp_p", str(_crf(q, 16, 34))]),
        ("libx264", lambda q: ["-crf", str(_crf(q, 16, 30)), "-preset", "medium"]),
    ],
}
_HWACCEL = {"darwin": ["videotoolbox"], "win32": ["cuda", "d3d11va", "qsv"], "linux": ["cuda", "vaapi", "qsv"]}

QUALITY = {"draft": 45, "web": 65, "master": 80}


def _crf(q, best, worst):
    """quality 0..100 -> a CRF/CQ value between worst (q=0) and best (q=100)"""
    q = min(100, max(0, q))
    return round(worst - (worst - best) * q / 100)


class FFmpegMissing(RuntimeError):
    pass


@functools.lru_cache(None)
def binary(name):
    """ffmpeg / ffprobe: GCS_FFMPEG_DIR, then the Studio's bundled folder, then PATH. On macOS
    an x86 ffmpeg under Rosetta cannot use VideoToolbox's HEVC encoder: prefer arm64."""
    exe = name + (".exe" if sys.platform == "win32" else "")
    cands = []
    if os.environ.get("GCS_FFMPEG_DIR"):
        cands.append(Path(os.environ["GCS_FFMPEG_DIR"]) / exe)
    cands.append(Path(sys.prefix) / "bin" / exe)
    cands += [Path(p) / exe for p in ("/opt/homebrew/bin",) if sys.platform == "darwin"]
    w = shutil.which(name)
    if w:
        cands.append(Path(w))
    for c in cands:
        if c.is_file() and os.access(c, os.X_OK):
            return str(c)
    raise FFmpegMissing(f"{name} not found: install the Studio's ffmpeg or set GCS_FFMPEG_DIR")


def run(args, **kw):
    return subprocess.run([binary("ffmpeg"), "-hide_banner", "-nostdin", "-y", "-v", "error"] + list(args),
                          check=True, **kw)


@functools.lru_cache(None)
def encoders():
    out = subprocess.run([binary("ffmpeg"), "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    return {ln.split()[1] for ln in out.splitlines()[1:] if len(ln.split()) > 1 and ln.startswith(" V")}


@functools.lru_cache(None)
def _encoder_works(name):
    """listed is not enough (e.g. nvenc without an Nvidia card): encode 8 frames to /dev/null"""
    try:
        subprocess.run([binary("ffmpeg"), "-hide_banner", "-v", "error", "-f", "lavfi", "-i",
                        "color=c=black:s=320x240:r=25:d=0.32", "-c:v", name, "-f", "null", "-"],
                       check=True, capture_output=True, timeout=60)
        return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return False


@functools.lru_cache(None)
def pick_encoder(codec="hevc", software=False):
    """name of the best working encoder for the codec on this machine"""
    names = [n for n, _ in _ENCODERS[codec]]
    if software:
        names = names[-1:]
    avail = encoders()
    for n in names:
        if n in avail and _encoder_works(n):
            return n
    raise FFmpegMissing(f"no working {codec} encoder in this ffmpeg")


def encode_args(codec="hevc", quality="web", software=False):
    """ffmpeg output options for the codec at a quality ("draft" / "web" / "master" or 0..100)"""
    q = QUALITY.get(quality, quality)
    name = pick_encoder(codec, software)
    opts = dict(_ENCODERS[codec])[name](q)
    tag = ["-tag:v", "hvc1"] if codec == "hevc" else []      # plays in QuickTime / Safari
    return ["-c:v", name] + opts + tag + ["-pix_fmt", "yuv420p"]


@functools.lru_cache(None)
def hwaccel():
    """a decoding accelerator that works here, or None (then ffmpeg decodes in software)"""
    plat = "linux" if sys.platform.startswith("linux") else sys.platform
    for h in _HWACCEL.get(plat, []):
        try:
            subprocess.run([binary("ffmpeg"), "-hide_banner", "-v", "error", "-hwaccel", h, "-f", "lavfi",
                            "-i", "color=c=black:s=64x64:r=25:d=0.08", "-f", "null", "-"],
                           check=True, capture_output=True, timeout=30)
            return h
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            continue
    return None


# ---------------------------------------------------------------- probing

@functools.lru_cache(256)
def _probe(path, mtime):
    out = subprocess.run([binary("ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json", path],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def probe(path):
    """dict: width, height, fps (exact Fraction and float), frames, duration, audio (bool), codec"""
    path = str(path)
    d = _probe(path, os.path.getmtime(path))
    v = next(s for s in d["streams"] if s["codec_type"] == "video")
    rate = Fraction(v.get("avg_frame_rate") or v["r_frame_rate"])
    if rate == 0:
        rate = Fraction(v["r_frame_rate"])
    dur = float(v.get("duration") or d["format"].get("duration") or 0)
    frames = int(v["nb_frames"]) if v.get("nb_frames", "").isdigit() else round(dur * rate)
    fps = float(rate)
    return {"width": int(v["width"]), "height": int(v["height"]), "rate": rate,
            "fps": int(fps) if fps.is_integer() else round(fps, 3), "frames": frames,
            "duration": dur, "codec": v["codec_name"],
            "audio": any(s["codec_type"] == "audio" for s in d["streams"])}


def fps(path):
    return probe(path)["fps"]


# ---------------------------------------------------------------- frames

class Reader:
    """Frames of a video as BGR uint8 arrays, decoded by ffmpeg (hardware-accelerated where
    possible), optionally scaled and cropped on the way:

        with Reader(path, start=900, count=250, size=(1920, 1080)) as r:
            for f, img in r: ...           # f = frame number in the source video

    start / count are frame numbers of the source; step > 1 keeps every step-th frame
    (decoded anyway: video can't skip without decoding, but no copying of skipped frames).
    crop = (x, y, w, h) in source pixels, applied before scaling.
    """

    def __init__(self, path, start=0, count=None, step=1, size=None, crop=None, accel=True):
        self.info = probe(path)
        self.path, self.start, self.step = str(path), int(start), max(1, int(step))
        n = self.info["frames"] - self.start
        self.count = n if count is None else min(int(count), n)
        w, h = (crop[2], crop[3]) if crop else (self.info["width"], self.info["height"])
        self.w, self.h = (size or (w, h))
        filt = []
        if crop:
            filt.append(f"crop={crop[2]}:{crop[3]}:{crop[0]}:{crop[1]}")
        if (self.w, self.h) != (w, h):
            filt.append(f"scale={self.w}:{self.h}:flags=area")
        if self.step > 1:
            filt.append(f"select='not(mod(n\\,{self.step}))'")
        args = [binary("ffmpeg"), "-hide_banner", "-nostdin", "-v", "error"]
        if accel and hwaccel():
            args += ["-hwaccel", hwaccel()]
        if self.start:
            # accurate seek: -ss before -i seeks to the keyframe before and decodes up to the frame
            args += ["-ss", f"{self.start / float(self.info['rate']):.6f}"]
        args += ["-i", self.path, "-map", "0:v:0", "-frames:v", str(-(-self.count // self.step))]
        if filt:
            args += ["-vf", ",".join(filt)]
        if self.step > 1:
            args += ["-fps_mode", "passthrough"]
        args += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        self._args = args
        self._proc = None

    def __enter__(self):
        self._proc = subprocess.Popen(self._args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      bufsize=self.w * self.h * 3 * 4)
        return self

    def __iter__(self):
        if self._proc is None:
            self.__enter__()
        nb = self.w * self.h * 3
        f = self.start
        while f < self.start + self.count:
            buf = self._proc.stdout.read(nb)
            if len(buf) < nb:
                break
            yield f, np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3)
            f += self.step

    def __exit__(self, *exc):
        if self._proc:
            self._proc.stdout.close()
            self._proc.kill()
            self._proc.wait()
            self._proc = None


def frame(path, f, size=None):
    """one frame (BGR) of a video"""
    with Reader(path, start=f, count=1, size=size) as r:
        for _, img in r:
            return img.copy()
    raise IndexError(f"frame {f} not in {path}")


class Writer:
    """Encodes BGR frames piped in:

        with Writer(out, 1920, 1080, fps=25, codec="h264", quality="web") as w:
            w.write(img)
    """

    def __init__(self, path, width, height, fps, codec="h264", quality="web", software=False, gop=None):
        """gop: keyframe interval in frames (the game video: 0.4 s, which the clock reading uses)"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path, self.w, self.h = str(path), int(width), int(height)
        self.tmp = str(Path(path).with_name(Path(path).stem + ".part" + Path(path).suffix))
        self._args = ([binary("ffmpeg"), "-hide_banner", "-nostdin", "-y", "-v", "error",
                       "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{self.w}x{self.h}", "-r", str(fps),
                       "-i", "-"] + encode_args(codec, quality, software) + (["-g", str(int(gop))] if gop else [])
                      + ["-movflags", "+faststart", self.tmp])
        self._proc = None

    def __enter__(self):
        self._proc = subprocess.Popen(self._args, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        return self

    def write(self, img):
        if img.shape[:2] != (self.h, self.w):
            raise ValueError(f"frame {img.shape[1]}x{img.shape[0]} != writer {self.w}x{self.h}")
        self._proc.stdin.write(np.ascontiguousarray(img, np.uint8).tobytes())

    def __exit__(self, exc_type, *exc):
        self._proc.stdin.close()
        err = self._proc.stderr.read().decode(errors="replace")
        code = self._proc.wait()
        if exc_type is None and code != 0:
            raise RuntimeError(f"ffmpeg failed writing {self.path}: {err.strip()}")
        if exc_type is None:
            os.replace(self.tmp, self.path)       # only a finished video gets the real name
        elif os.path.exists(self.tmp):
            os.remove(self.tmp)


# ---------------------------------------------------------------- audio

def copy_audio(video, source, segments, rate):
    """Give `video` (no or wrong sound) the sound of `source`, cut to the same frame segments
    [(start_frame, end_frame), ...] of the source, back to back. In place; video copied."""
    if not probe(source)["audio"]:
        return False
    r = float(rate)
    parts = "".join(f"[1:a]atrim=start={a / r:.6f}:end={b / r:.6f},asetpts=PTS-STARTPTS[a{i}];"
                    for i, (a, b) in enumerate(segments))
    concat = "".join(f"[a{i}]" for i in range(len(segments))) + f"concat=n={len(segments)}:v=0:a=1[aout]"
    tmp = str(Path(video).with_name(Path(video).stem + ".audio" + Path(video).suffix))
    run(["-i", str(video), "-i", str(source), "-filter_complex", parts + concat,
         "-map", "0:v:0", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", tmp])
    os.replace(tmp, video)
    return True


def frames_at(path, frames, gap=60):
    """(frame, image) for each wanted frame number, in increasing order: runs of frames less than
    `gap` apart are decoded in one sequential read, a seek starts each run"""
    want = sorted(set(int(f) for f in frames))
    i = 0
    while i < len(want):
        j = i
        while j + 1 < len(want) and want[j + 1] - want[j] <= gap:
            j += 1
        a, b = want[i], want[j]
        keep = set(want[i:j + 1])
        with Reader(path, start=a, count=b - a + 1) as rd:
            for f, img in rd:
                if f in keep:
                    yield f, img
        i = j + 1
