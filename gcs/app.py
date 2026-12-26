"""The Studio as a desktop app: the local server plus its own window (pywebview: WebKit on macOS,
Edge WebView2 on Windows). Where no window toolkit is available (most Linux systems, or
--browser) the pages open in Chrome / Chromium / Edge as an app window, else in the default
browser; the Studio then quits from This computer > Quit.

    python -m gcs.app [--browser] [--port N] [--debug]

One Studio per machine: a second start opens a window onto the running one."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

from . import APP_NAME

ICON = Path(__file__).parent / "assets" / "logo.png"
MAC_ICON = Path(__file__).parent / "assets" / "app_icon_mac.png"   # the logo on the rounded macOS app tile


def _lock_file():
    from .core.config import config_dir
    return config_dir() / "running.json"


def _running_url():
    """url of a Studio already running on this machine, or None"""
    try:
        d = json.loads(_lock_file().read_text(encoding="utf-8"))
        with urllib.request.urlopen(d["url"] + "api/state?light=1", timeout=2) as r:
            if r.status == 200:
                return d["url"]
    except (OSError, ValueError, KeyError):
        pass
    return None


def _app_browser(url):
    """Chrome / Chromium / Edge in app mode (own window, no tabs), else the default browser"""
    names = ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge"]
    cands = [shutil.which(n) for n in names]
    if sys.platform == "darwin":
        cands += ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                  "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"]
    if sys.platform == "win32":
        pf = [os.environ.get(k, "") for k in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")]
        cands += [str(Path(p) / "Google/Chrome/Application/chrome.exe") for p in pf if p]
        cands += [str(Path(p) / "Microsoft/Edge/Application/msedge.exe") for p in pf if p]
    for c in cands:
        if c and Path(c).is_file():
            subprocess.Popen([c, f"--app={url}", "--window-size=1440,900"], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
            return
    webbrowser.open(url)


def _mac_name(name):
    """the menu bar's app name (Python's otherwise): before the window toolkit starts"""
    try:
        from Foundation import NSBundle
        info = NSBundle.mainBundle().infoDictionary()
        if info is not None:
            info["CFBundleName"] = name
    except Exception:       # noqa: BLE001  (cosmetic only)
        pass


def _mac_dock(name):
    """the Dock icon (Python's otherwise)"""
    try:
        from AppKit import NSApplication, NSImage
        img = NSImage.alloc().initWithContentsOfFile_(str(MAC_ICON))
        if img is not None:
            NSApplication.sharedApplication().setApplicationIconImage_(img)
    except Exception:       # noqa: BLE001  (cosmetic only)
        pass


WIN_APP_ID = "IBKW.GameCenterStudio"          # same as the installer's shortcuts: the taskbar shows their icon


def _win_icon(title):
    """title bar / Alt+Tab icon on Windows (the window toolkit takes Python's otherwise)"""
    try:
        import ctypes
        ico = Path(os.environ.get("GCS_APP_ROOT", "")) / "studio.ico"
        if not ico.exists():
            return
        u = ctypes.windll.user32
        for _ in range(50):                       # the window appears a moment after start
            h = u.FindWindowW(None, title)
            if h:
                break
            time.sleep(0.1)
        else:
            return
        for size, which in ((16, 0), (32, 1)):    # ICON_SMALL, ICON_BIG
            img = u.LoadImageW(None, str(ico), 1, size, size, 0x10)      # IMAGE_ICON, LR_LOADFROMFILE
            if img:
                u.SendMessageW(h, 0x80, which, img)                       # WM_SETICON
    except Exception:       # noqa: BLE001  (cosmetic only)
        pass


def _on_start():
    if sys.platform == "darwin":
        _mac_dock(APP_NAME)
    elif sys.platform == "win32":
        _win_icon(APP_NAME)


def _merge_view_menu():
    """macOS: pywebview adds its own View menu (Enter Full Screen) and would add ours as a second
    "View" next to it. Put our items into that one menu instead (Windows has only ours)."""
    try:
        from webview.platforms import cocoa
    except Exception:       # noqa: BLE001
        return
    BV = cocoa.BrowserView
    if getattr(BV, "_gcs_merged", False):
        return
    orig = BV._add_custom_menu

    def add_custom_menu(self, mainMenu, app_menu_list):
        rest = []
        for m in app_menu_list or []:
            target = None
            for i in range(mainMenu.numberOfItems()):
                sub = mainMenu.itemAtIndex_(i).submenu()
                if sub is not None and sub.title() == m.title:
                    target = sub
                    break
            if target is None:
                rest.append(m)
                continue
            target.addItem_(cocoa.AppKit.NSMenuItem.separatorItem())
            self._process_menu_items(m.items, target)
        return orig(self, mainMenu, rest or None)
    BV._add_custom_menu = add_custom_menu
    BV._gcs_merged = True


def window(url, own_server=None, debug=False):
    """the app window; False when no window toolkit could be started"""
    try:
        import webview
        from webview.menu import Menu, MenuAction
    except Exception:       # noqa: BLE001
        return False
    from .core.config import config_dir
    from .ui import jobs, server
    state = {"quit": False}
    win = webview.create_window(APP_NAME, url, width=1440, height=900, min_size=(1100, 700),
                                background_color="#1a1220", text_select=True, zoomable=True)

    def ask_quit():
        n = len(jobs.running())
        if win.create_confirmation_dialog("Quit the Studio?", f"{n} job{'s' if n > 1 else ''} still running "
                                          "(their progress so far is kept, a rerun continues where possible). "
                                          "Quit anyway?"):
            state["quit"] = True
            win.destroy()

    def closing():
        if own_server is None or state["quit"] or not jobs.running():
            return True
        threading.Thread(target=ask_quit, daemon=True).start()
        return False
    win.events.closing += closing
    if own_server is not None:          # This computer > Quit (browser windows onto this Studio)
        def quit_window():
            state["quit"] = True
            win.destroy()
        server.ON_QUIT.append(quit_window)

    def here():
        try:
            return win.get_current_url() or url
        except Exception:       # noqa: BLE001
            return url
    menu = [Menu("View", [MenuAction("Open this page in the browser", lambda: webbrowser.open(here())),
                          MenuAction("Reload", lambda: win.load_url(here()))])]
    if sys.platform == "darwin":
        _merge_view_menu()
    store = config_dir() / "webview"
    store.mkdir(parents=True, exist_ok=True)
    try:
        if sys.platform == "darwin":
            _mac_name(APP_NAME)
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(WIN_APP_ID)
        webview.start(func=_on_start,
                      private_mode=False, storage_path=str(store), menu=menu, debug=debug,
                      icon=str(MAC_ICON if sys.platform == "darwin" else ICON))   # sets the Dock icon on macOS
    except Exception as e:       # noqa: BLE001  (no GUI backend, e.g. Linux without GTK / Qt)
        print(f"no app window ({type(e).__name__}: {e}); opening the browser instead", flush=True)
        return False
    if own_server is not None:
        server.shutdown(own_server)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m gcs.app", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--browser", action="store_true", help="open the pages in a browser instead of the app window")
    ap.add_argument("--port", type=int, default=int(os.environ.get("GCS_PORT", 8765)))
    ap.add_argument("--debug", action="store_true", help="web inspector in the app window")
    a = ap.parse_args(argv)
    url = _running_url()
    if url:                                     # a Studio is running: another window onto it
        if a.browser or not window(url, None, a.debug):
            _app_browser(url)
        return
    from .ui import server
    srv, url = server.create(a.port)
    lock = _lock_file()
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(json.dumps({"url": url, "pid": os.getpid()}), encoding="utf-8")
    print(f"{APP_NAME}: {url}", flush=True)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        if a.browser or not window(url, srv, a.debug):
            _app_browser(url)
            while t.is_alive():                 # until This computer > Quit (or Ctrl+C)
                time.sleep(0.5)
    except KeyboardInterrupt:
        server.shutdown(srv)
    finally:
        try:
            if json.loads(lock.read_text(encoding="utf-8")).get("pid") == os.getpid():
                lock.unlink()
        except (OSError, ValueError):
            pass


if __name__ == "__main__":
    main()
