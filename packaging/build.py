#!/usr/bin/env python3
"""Builds the installers of IBKW Game Center Studio.

    python3 packaging/build.py mac      [--arch arm64|x86_64]   -> dist/IBKW-Game-Center-Studio-<v>-mac-<arch>.dmg
    python3 packaging/build.py windows                          -> dist/IBKW-Game-Center-Studio-<v>-windows-x64.exe
    python3 packaging/build.py linux    [--arch x86_64|arm64]   -> dist/IBKW-Game-Center-Studio-<v>-linux-<arch>.AppImage

Each build runs on its own system (the GitHub workflow in .github/workflows/build.yml does all
three); needs Pillow (icons), on Windows Inno Setup 6 (iscc), on Linux appimagetool (downloaded).

What goes in (see gcs/bootstrap.py for how it starts):
    python/   standalone CPython (python-build-standalone, install_only)
    bin/      uv, ffmpeg, ffprobe (static builds)
    app/      gcs/, requirements-*.txt, LICENSE, NOTICE.md, README.md, docs/
The Python packages are not bundled: the first start installs them with uv (needs internet,
about 2 minutes) into the user's data folder; the processing module (PyTorch, ~1-3 GB) only when
someone installs it (This computer > Processing module).

Downloads are cached in packaging/build/cache/."""
import argparse
import io
import os
import platform
import plistlib
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def _build_dir():
    """packaging/build, or (macOS) a folder on the system disk when the repo sits on a drive that
    can't hold an app bundle (exFAT: no hard links, '._' side files break the signature)."""
    if os.environ.get("GCS_BUILD_DIR"):
        return Path(os.environ["GCS_BUILD_DIR"]).expanduser()
    d = HERE / "build"
    if sys.platform != "darwin":
        return d
    d.mkdir(parents=True, exist_ok=True)
    a, b = d / ".linktest", d / ".linktest2"
    try:
        a.touch()
        os.link(a, b)
        return d
    except OSError:
        local = Path.home() / "Library" / "Caches" / "IBKW-Game-Center-Studio" / "build"
        print(f"  this drive can't hold an app bundle: building in {local}")
        return local
    finally:
        a.unlink(missing_ok=True)
        b.unlink(missing_ok=True)


BUILD = _build_dir()
CACHE = BUILD / "cache"
DIST = REPO / "dist"
NAME = "IBKW Game Center Studio"
SLUG = "IBKW-Game-Center-Studio"
BUNDLE_ID = "at.ibkw.gamecenter.studio"

UV = "0.13.15"
PY = "3.11.18"
PBS = "20261211"
FFMPEG = "9.1"

TRIPLE = {("mac", "arm64"): "aarch64-apple-darwin", ("mac", "x86_64"): "x86_64-apple-darwin",
          ("windows", "x86_64"): "x86_64-pc-windows-msvc",
          ("linux", "x86_64"): "x86_64-unknown-linux-gnu", ("linux", "arm64"): "aarch64-unknown-linux-gnu"}
APP_FILES = ["gcs", "requirements-core.txt", "requirements-compute.txt", "LICENSE", "NOTICE.md", "README.md", "docs"]


def version():
    return re.search(r'__version__ = "([^"]+)"', (REPO / "gcs" / "__init__.py").read_text()).group(1)


def fetch(url, name=None):
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / (name or url.rsplit("/", 1)[-1])
    if not p.exists():
        print(f"  downloading {url}", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "studio-build"})
        with urllib.request.urlopen(req) as r, open(p.with_suffix(".part"), "wb") as fh:
            shutil.copyfileobj(r, fh)
        p.with_suffix(".part").replace(p)
    return p


def unpack(archive, dest):
    dest.mkdir(parents=True, exist_ok=True)
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                out = z.extract(info, dest)
                mode = info.external_attr >> 16
                if mode:
                    os.chmod(out, mode)
    else:
        with tarfile.open(archive) as t:
            t.extractall(dest, filter="tar") if hasattr(tarfile, "data_filter") else t.extractall(dest)
    return dest


def executable(p):
    p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


# ---------------------------------------------------------------- the parts
def put_python(target, arch, root):
    t = TRIPLE[(target, arch)]
    a = fetch(f"https://github.com/astral-sh/python-build-standalone/releases/download/{PBS}/"
              f"cpython-{PY}+{PBS}-{t}-install_only.tar.gz")
    tmp = BUILD / f"py-{t}"
    shutil.rmtree(tmp, ignore_errors=True)
    unpack(a, tmp)
    shutil.copytree(tmp / "python", root / "python", symlinks=True)


def put_uv(target, arch, root):
    t = TRIPLE[(target, arch)]
    ext = "zip" if target == "windows" else "tar.gz"
    a = fetch(f"https://github.com/astral-sh/uv/releases/download/{UV}/uv-{t}.{ext}")
    tmp = BUILD / f"uv-{t}"
    shutil.rmtree(tmp, ignore_errors=True)
    unpack(a, tmp)
    exe = "uv.exe" if target == "windows" else "uv"
    src = next(tmp.rglob(exe))
    (root / "bin").mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, root / "bin" / exe)
    executable(root / "bin" / exe)


def put_ffmpeg(target, arch, root):
    b = root / "bin"
    b.mkdir(parents=True, exist_ok=True)
    if target == "mac":       # static macOS builds by Martin Riedl (with VideoToolbox)
        a_ = "arm64" if arch == "arm64" else "amd64"
        for tool in ("ffmpeg", "ffprobe"):
            z = fetch(f"https://ffmpeg.martin-riedl.de/redirect/latest/macos/{a_}/release/{tool}.zip",
                      f"ffmpeg-mac-{a_}-{tool}.zip")
            tmp = BUILD / f"ff-mac-{a_}-{tool}"
            shutil.rmtree(tmp, ignore_errors=True)
            unpack(z, tmp)
            shutil.copy2(next(tmp.rglob(tool)), b / tool)
            executable(b / tool)
        return
    # Windows / Linux: static GPL builds from the FFmpeg-Builds project (BtbN)
    plat = {"windows": "win64", "linux": "linux64" if arch == "x86_64" else "linuxarm64"}[target]
    ext = "zip" if target == "windows" else "tar.xz"
    a = fetch(f"https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/latest/"
              f"ffmpeg-n{FFMPEG}-latest-{plat}-gpl-{FFMPEG}.{ext}")
    tmp = BUILD / f"ff-{plat}"
    shutil.rmtree(tmp, ignore_errors=True)
    unpack(a, tmp)
    for tool in ("ffmpeg", "ffprobe"):
        exe = tool + (".exe" if target == "windows" else "")
        shutil.copy2(next(tmp.rglob(f"bin/{exe}")), b / exe)
        executable(b / exe)


def put_app(root):
    app = root / "app"
    app.mkdir(parents=True, exist_ok=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "._*", ".DS_Store")
    for f in APP_FILES:
        src = REPO / f
        if not src.exists():
            raise SystemExit(f"{f} is missing")
        if src.is_dir():
            shutil.copytree(src, app / f, ignore=ignore)
        else:
            shutil.copy2(src, app / f)


def icons(dest):
    """studio.png (512), studio.ico (Windows), studio.icns (macOS, needs iconutil)"""
    from PIL import Image
    dest.mkdir(parents=True, exist_ok=True)
    logo = Image.open(REPO / "gcs" / "assets" / "logo.png").convert("RGBA")
    big = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
    big.paste(logo.resize((1000, 1000), Image.LANCZOS), (12, 12))
    big.resize((512, 512), Image.LANCZOS).save(dest / "studio.png")
    big.save(dest / "studio.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    if shutil.which("iconutil"):
        # macOS: the logo on the rounded app tile (gcs/assets/app_icon_mac.png; the Dock uses it too)
        big = Image.open(REPO / "gcs" / "assets" / "app_icon_mac.png").convert("RGBA")
        iset = dest / "studio.iconset"
        iset.mkdir(exist_ok=True)
        for s in (16, 32, 128, 256, 512):
            big.resize((s, s), Image.LANCZOS).save(iset / f"icon_{s}x{s}.png")
            big.resize((2 * s, 2 * s), Image.LANCZOS).save(iset / f"icon_{s}x{s}@2x.png")
        subprocess.run(["iconutil", "-c", "icns", str(iset), "-o", str(dest / "studio.icns")], check=True)
        shutil.rmtree(iset)
    return dest


# ---------------------------------------------------------------- macOS
LAUNCHER_MAC = """#!/bin/sh
# IBKW Game Center Studio: start (first start: setup) - see app/gcs/bootstrap.py
R="$(cd "$(dirname "$0")/../Resources" && pwd)"
exec "$R/python/bin/python3" "$R/app/gcs/bootstrap.py" "$@"
"""


def build_mac(arch):
    v = version()
    out = BUILD / f"mac-{arch}"
    shutil.rmtree(out, ignore_errors=True)
    app = out / f"{NAME}.app"
    res = app / "Contents" / "Resources"
    (app / "Contents" / "MacOS").mkdir(parents=True)
    put_python("mac", arch, res)
    # the Dock shows the running program's file name: the interpreter under the app's name too
    py = res / "python" / "bin"
    try:
        os.link(py / "python3.11", py / NAME)
    except OSError:
        shutil.copy2(py / "python3.11", py / NAME)
    put_uv("mac", arch, res)
    put_ffmpeg("mac", arch, res)
    put_app(res)
    ic = icons(BUILD / "icons")
    shutil.copy2(ic / "studio.icns", res / "studio.icns")
    launcher = app / "Contents" / "MacOS" / "studio"
    launcher.write_text(LAUNCHER_MAC)
    executable(launcher)
    with open(app / "Contents" / "Info.plist", "wb") as fh:
        plistlib.dump({"CFBundleName": NAME, "CFBundleDisplayName": NAME, "CFBundleIdentifier": BUNDLE_ID,
                       "CFBundleVersion": v, "CFBundleShortVersionString": v, "CFBundleExecutable": "studio",
                       "CFBundleIconFile": "studio.icns", "CFBundlePackageType": "APPL",
                       "LSMinimumSystemVersion": "12.0", "NSHighResolutionCapable": True,
                       "LSApplicationCategoryType": "public.app-category.sports",
                       "NSHumanReadableCopyright": "AGPL-3.0; IBK Währing name and logo: see NOTICE.md"}, fh)
    # ad-hoc signature: Apple Silicon refuses unsigned code; no Apple developer account needed
    subprocess.run(["codesign", "--force", "--deep", "--sign", "-", str(app)], check=False)
    DIST.mkdir(exist_ok=True)
    dmg = DIST / f"{SLUG}-{v}-mac-{arch}.dmg"
    dmg.unlink(missing_ok=True)
    (out / "Applications").symlink_to("/Applications")
    subprocess.run(["hdiutil", "create", "-volname", NAME, "-srcfolder", str(out), "-ov", "-format", "UDZO",
                    str(dmg)], check=True)
    print(f"built {dmg}")
    return dmg


# ---------------------------------------------------------------- Windows
def build_windows(arch="x86_64"):
    v = version()
    out = BUILD / "windows"
    shutil.rmtree(out, ignore_errors=True)
    root = out / "root"
    put_python("windows", arch, root)
    put_uv("windows", arch, root)
    put_ffmpeg("windows", arch, root)
    put_app(root)
    ic = icons(BUILD / "icons")
    shutil.copy2(ic / "studio.ico", root / "studio.ico")
    (root / "gcs.cmd").write_text('@"%~dp0python\\python.exe" "%~dp0app\\gcs\\bootstrap.py" --cli %*\r\n', newline="")
    iss = (HERE / "windows" / "studio.iss").read_text(encoding="utf-8")
    iss = iss.replace("@VERSION@", v).replace("@ROOT@", str(root)).replace("@DIST@", str(DIST)) \
             .replace("@OUTNAME@", f"{SLUG}-{v}-windows-x64").replace("@LICENSE@", str(REPO / "LICENSE"))
    (out / "studio.iss").write_text(iss, encoding="utf-8")
    iscc = shutil.which("iscc") or r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
    DIST.mkdir(exist_ok=True)
    subprocess.run([iscc, str(out / "studio.iss")], check=True)
    exe = DIST / f"{SLUG}-{v}-windows-x64.exe"
    print(f"built {exe}")
    return exe


# ---------------------------------------------------------------- Linux
APPRUN = """#!/bin/sh
# IBKW Game Center Studio: start (first start: setup) - see app/gcs/bootstrap.py
R="$(dirname "$(readlink -f "$0")")/usr"
exec "$R/python/bin/python3" "$R/app/gcs/bootstrap.py" "$@"
"""
DESKTOP = """[Desktop Entry]
Type=Application
Name=IBKW Game Center Studio
Comment=Floorball game video analysis
Exec=AppRun
Icon=ibkw-game-center-studio
Categories=Video;Sports;
Terminal=false
"""


def build_linux(arch):
    v = version()
    out = BUILD / f"linux-{arch}"
    shutil.rmtree(out, ignore_errors=True)
    appdir = out / "Studio.AppDir"
    root = appdir / "usr"
    put_python("linux", arch, root)
    put_uv("linux", arch, root)
    put_ffmpeg("linux", arch, root)
    put_app(root)
    ic = icons(BUILD / "icons")
    shutil.copy2(ic / "studio.png", appdir / "ibkw-game-center-studio.png")
    (appdir / "ibkw-game-center-studio.desktop").write_text(DESKTOP)
    (appdir / "AppRun").write_text(APPRUN)
    executable(appdir / "AppRun")
    a_ = "x86_64" if arch == "x86_64" else "aarch64"
    tool = fetch(f"https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-{a_}.AppImage")
    executable(tool)
    DIST.mkdir(exist_ok=True)
    img = DIST / f"{SLUG}-{v}-linux-{arch}.AppImage"
    env = dict(os.environ, ARCH=a_, APPIMAGE_EXTRACT_AND_RUN="1")
    subprocess.run([str(tool), str(appdir), str(img)], check=True, env=env)
    print(f"built {img}")
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", choices=("mac", "windows", "linux"))
    ap.add_argument("--arch", choices=("arm64", "x86_64"))
    a = ap.parse_args()
    m = platform.machine().lower()
    arch = a.arch or ("arm64" if m in ("arm64", "aarch64") else "x86_64")
    if a.target == "windows" and arch != "x86_64":
        raise SystemExit("Windows: x86_64 only")
    print(f"{NAME} {version()}: {a.target} {arch}")
    {"mac": build_mac, "windows": build_windows, "linux": build_linux}[a.target](arch)


if __name__ == "__main__":
    main()
