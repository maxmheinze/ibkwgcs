"""Start of the installed Studio (the desktop icon runs this with the bundled Python; standard
library only). The installers lay the Studio out as

    <root>/python/      standalone Python (python-build-standalone)
    <root>/bin/         uv, ffmpeg, ffprobe
    <root>/app/         gcs/, requirements-*.txt, LICENSE, docs/

On the first start (and after an update that changed the requirements) it makes the Studio's own
environment in the user's data folder with uv and installs the core packages (needs internet,
about 2 minutes; a small window shows the progress). The processing module, when it was
installed before, is brought up to date too. Then it starts the app (gcs.app).

    <bundled python> <root>/app/gcs/bootstrap.py [--repair] [app options]
    <bundled python> <root>/app/gcs/bootstrap.py --cli <gcs command ...>     (the command line)"""
import hashlib
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

APP = Path(__file__).resolve().parents[1]          # <root>/app
ROOT = APP.parent
NAME = "IBKW Game Center Studio"
WIN = sys.platform == "win32"


def data_dir():
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / NAME / "runtime"
    if WIN:
        return Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / NAME / "runtime"
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "ibkw-game-center-studio" / "runtime"


def tool(name):
    return ROOT / "bin" / (name + (".exe" if WIN else ""))


def env_python(env, gui=False):
    if WIN:
        return env / "Scripts" / ("pythonw.exe" if gui else "python.exe")
    return env / "bin" / "python"


def app_python(env):
    """the interpreter that runs the app window. macOS: under the app's name (the Dock shows the
    program's file name): env/bin/<name> -> the installer's hard link <python>/bin/<name>"""
    if sys.platform != "darwin":
        return env_python(env, gui=True)
    named = Path(sys.executable).resolve().parent / NAME
    link = env / "bin" / NAME
    if named.exists():
        try:
            if not link.is_symlink() or Path(os.readlink(link)) != named:
                link.unlink(missing_ok=True)
                link.symlink_to(named)
            return link
        except OSError:
            pass
    return env_python(env)


def stamp_of():
    h = hashlib.sha256()
    h.update(str(Path(sys.executable).resolve()).encode())
    for f in ("requirements-core.txt", "requirements-compute.txt"):
        p = APP / f
        h.update(p.read_bytes() if p.exists() else b"")
    return h.hexdigest()[:16]


def environment():
    """variables for everything the Studio starts"""
    e = dict(os.environ)
    e.pop("PYTHONHOME", None)
    e["PYTHONPATH"] = str(APP) + (os.pathsep + e["PYTHONPATH"] if e.get("PYTHONPATH") else "")
    e["GCS_UV"] = str(tool("uv"))
    e["GCS_FFMPEG_DIR"] = str(ROOT / "bin")
    e["GCS_APP_ROOT"] = str(ROOT)
    e["UV_PYTHON_DOWNLOADS"] = "never"
    e["PYTHONNOUSERSITE"] = "1"
    return e


def setup(env, log):
    """make / update the environment; raises on failure"""
    run = lambda cmd: _run(cmd, log)          # noqa: E731
    uv = str(tool("uv"))
    had_compute = (env / ".compute").exists()
    log("Making the Studio's Python environment …")
    run([uv, "venv", "--python", sys.executable, "--allow-existing", str(env)])
    log("Installing the core packages (about 400 MB, first start only) …")
    run([uv, "pip", "install", "--compile-bytecode", "--python", str(env_python(env)), "-r",
         str(APP / "requirements-core.txt")])
    log("Preparing fonts and the first start …")
    run([str(env_python(env)), "-c", "import matplotlib.pyplot, cv2, pandas, scipy.optimize, sklearn.cluster; "
         "import gcs.ui.server, gcs.app"])
    if had_compute:
        log("Updating the processing module …")
        run([str(env_python(env)), "-m", "gcs.cli", "install-compute"])


def _run(cmd, log):
    kw = {"creationflags": 0x08000000} if WIN else {}          # CREATE_NO_WINDOW
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                         env=environment(), **kw)
    for line in p.stdout:
        if line.strip():
            log("  " + line.rstrip())
    if p.wait():
        raise RuntimeError(f"{Path(cmd[0]).name} {cmd[1] if len(cmd) > 1 else ''} failed (exit code {p.returncode})")


def with_window(work):
    """run work(log) with a small progress window; False when it failed"""
    try:
        import tkinter as tk
        from tkinter import scrolledtext
        root = tk.Tk()
    except Exception:       # noqa: BLE001  (no display / no Tk: plain console)
        try:
            work(print)
            return True
        except Exception as e:       # noqa: BLE001
            print(f"setup failed: {e}")
            return False
    root.title(NAME)
    root.geometry("720x360")
    root.configure(bg="#1a1220")
    try:
        # macOS: Tk puts this in the Dock, so the rounded app tile there
        icon = "app_icon_mac.png" if sys.platform == "darwin" else "logo_64.png"
        root.iconphoto(True, tk.PhotoImage(file=str(APP / "gcs" / "assets" / icon)))
    except Exception:       # noqa: BLE001
        pass
    head = tk.Label(root, text="Setting up the Studio (first start: needs internet, about 2 minutes)",
                    bg="#1a1220", fg="#eeebde", font=("Helvetica", 14, "bold"), anchor="w")
    head.pack(fill="x", padx=16, pady=(14, 6))
    box = scrolledtext.ScrolledText(root, height=14, bg="#0b0710", fg="#cfc7dd", insertbackground="#cfc7dd",
                                    relief="flat", font=("Menlo" if sys.platform == "darwin" else "Courier", 10))
    box.pack(fill="both", expand=True, padx=16, pady=(0, 14))
    result = {"ok": None}

    def log(s):
        root.after(0, lambda: (box.insert("end", s + "\n"), box.see("end")))

    def go():
        try:
            work(log)
            result["ok"] = True
            root.after(300, root.destroy)
        except Exception as e:       # noqa: BLE001
            result["ok"] = False
            log(f"\nSetup failed: {e}\nCheck the internet connection and start the Studio again.")
            root.after(0, lambda: head.configure(text="Setup failed", fg="#ff8a8a"))
    threading.Thread(target=go, daemon=True).start()
    root.mainloop()
    return bool(result["ok"])


def main():
    args = sys.argv[1:]
    cli = bool(args) and args[0] == "--cli"
    if cli:
        args = args[1:]
    repair = "--repair" in args and not cli
    args = [a for a in args if a != "--repair"] if not cli else args
    rt = data_dir()
    env = rt / "env"
    stamp = rt / "env.json"
    want = stamp_of()
    try:
        have = json.loads(stamp.read_text())["stamp"] if stamp.exists() and env.exists() else None
    except (ValueError, KeyError, OSError):
        have = None
    if repair or have != want:
        rt.mkdir(parents=True, exist_ok=True)
        if cli:                                  # in a terminal: progress there
            try:
                setup(env, print)
            except Exception as e:       # noqa: BLE001
                sys.exit(f"setup failed: {e}")
        elif not with_window(lambda log: setup(env, log)):
            sys.exit(1)
        stamp.write_text(json.dumps({"stamp": want}))
    if cli:
        cmd = [str(env_python(env)), "-m", "gcs.cli"] + args
        if WIN:
            sys.exit(subprocess.call(cmd, env=environment()))
        os.execve(cmd[0], cmd, environment())
    cmd = [str(app_python(env)), "-m", "gcs.app"] + args
    if WIN:
        subprocess.Popen(cmd, env=environment(), creationflags=0x00000008)      # DETACHED_PROCESS
    else:
        os.execve(cmd[0], cmd, environment())


if __name__ == "__main__":
    main()
