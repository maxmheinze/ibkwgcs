"""Long work started from the GUI runs as a `gcs` command-line process (the same code the terminal
uses), so it can be stopped and never blocks the GUI. Progress is read from its log lines."""
import itertools
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import deque

PCT = re.compile(r"(\d+(?:\.\d+)?) ?%")
FRAC = re.compile(r"\b(\d+)/(\d+)\b")
_ids = itertools.count(1)
JOBS = {}
LOCK = threading.Lock()


class Job:
    def __init__(self, title, game, args, steps=()):
        self.id = next(_ids)
        self.title, self.game, self.args = title, game, args
        self.steps = list(steps)          # for progress: the steps it will run, in order
        self.step = None
        self.status = "running"
        self.log = deque(maxlen=400)
        self.pct = None
        self.started, self.ended = time.time(), None
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONWARNINGS="ignore")
        kw = {"start_new_session": True} if os.name != "nt" else {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        self.proc = subprocess.Popen([sys.executable, "-m", "gcs.cli"] + args, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, bufsize=1, env=env,
                                     cwd=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                     **kw)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            line = line.rstrip()
            if not line:
                continue
            self.log.append(line)
            m = re.match(r"== (\w+)", line)
            if m:
                self.step, self.pct = m.group(1), 0.0
            else:
                p = PCT.search(line)
                f = FRAC.search(line)
                if p:
                    self.pct = float(p.group(1))
                elif f and int(f.group(2)) > 0 and "frames" in line or (f and "parts" in line):
                    self.pct = 100.0 * int(f.group(1)) / max(1, int(f.group(2)))
        rc = self.proc.wait()
        self.ended = time.time()
        if self.status == "running":
            self.status = "done" if rc == 0 else "failed"

    def stop(self):
        if self.status != "running":
            return
        self.status = "stopped"
        try:
            if os.name != "nt":
                os.killpg(self.proc.pid, signal.SIGTERM)
            else:
                self.proc.send_signal(signal.CTRL_BREAK_EVENT)
        except (ProcessLookupError, OSError):
            pass

    def overall(self):
        """0..100 over all its steps"""
        if self.status == "done":
            return 100.0
        if not self.steps:
            return self.pct
        k = self.steps.index(self.step) if self.step in self.steps else 0
        return round(100.0 * (k + (self.pct or 0) / 100) / len(self.steps), 1)

    def info(self, lines=60):
        return {"id": self.id, "title": self.title, "game": self.game, "status": self.status,
                "step": self.step, "steps": self.steps, "pct": self.pct, "overall": self.overall(),
                "started": self.started, "ended": self.ended, "log": list(self.log)[-lines:]}


def start(title, game, args, steps=()):
    j = Job(title, game, args, steps)
    with LOCK:
        JOBS[j.id] = j
    return j


def running(game=None):
    return [j for j in JOBS.values() if j.status == "running" and (game is None or j.game == game)]
