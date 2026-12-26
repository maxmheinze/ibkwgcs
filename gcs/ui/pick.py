"""Native file / folder dialogs for the page (a browser cannot give full paths)."""
import subprocess
import sys

TK = r'''
import sys, tkinter as tk
from tkinter import filedialog as fd
r = tk.Tk(); r.withdraw(); r.attributes("-topmost", True)
kind, title, init = sys.argv[1], sys.argv[2], sys.argv[3]
if kind == "folder": p = fd.askdirectory(title=title, initialdir=init or None)
elif kind == "save": p = fd.asksaveasfilename(title=title, initialfile=init or None)
elif kind == "files": p = "\n".join(fd.askopenfilenames(title=title))
else: p = fd.askopenfilename(title=title)
print(p or "")
'''


def _osa(script):
    r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def pick(kind="folder", title="Choose", default=""):
    """kind: folder | file | files | save -> path(s) ('' / [] when canceled)"""
    if sys.platform == "darwin":
        t = title.replace('"', "'")
        if kind == "folder":
            p = _osa(f'POSIX path of (choose folder with prompt "{t}")')
        elif kind == "save":
            name = default.split("/")[-1].replace('"', "'") if default else ""
            p = _osa(f'POSIX path of (choose file name with prompt "{t}" default name "{name}")')
        elif kind == "files":
            p = _osa(f'set fs to choose file with prompt "{t}" with multiple selections allowed\n'
                     'set out to ""\nrepeat with f in fs\nset out to out & POSIX path of f & linefeed\nend repeat\nreturn out')
            return [x for x in p.splitlines() if x]
        else:
            p = _osa(f'POSIX path of (choose file with prompt "{t}")')
        return p
    r = subprocess.run([sys.executable, "-c", TK, kind, title, default], capture_output=True, text=True)
    out = r.stdout.strip()
    return [x for x in out.splitlines() if x] if kind == "files" else out
