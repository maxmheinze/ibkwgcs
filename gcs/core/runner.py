"""Status of every step of a game, and running steps.

Status (derived from the files only, no hidden state):
  done     all outputs there, none older than the newest input
  stale    outputs there, but an input changed since: rerun to update
  ready    all inputs there, outputs missing
  waiting  inputs missing (listed)
  off      switched off in the game settings (e.g. no ball data)
  manual   a person step whose inputs are there: open its tool
  running  being run right now (<media>/<uid>/cache/running/<step>.running, with a live process id)
A step stopped or crashed halfway leaves its .running file behind: its outputs may be partial,
so it counts as stale until it is run again.

Protection: a file that a person step edited (labels after the label check, the clock after
the stop check) is not silently overwritten by rerunning the step that first wrote it: run()
refuses unless overwrite=True, and then the edited file goes to backup/ first.
"""
import datetime as dt
import importlib
import json
import os
import sys
import shutil
import time
import traceback
from dataclasses import dataclass, field

from . import hw
from .layout import FILES
from .steps import BY_ID, STEPS, editors_of

TOL = 1.0   # s: file times within this are "the same time" (copies, coarse file systems)


@dataclass
class State:
    step: str
    status: str
    missing: list = field(default_factory=list)
    stale_by: list = field(default_factory=list)
    reason: str = ""


OFF_REASON = {"alt.sources": "no files chosen for the extra camera (Game settings › Extra cameras)",
              "alt": "this game has no extra camera (Game settings › Extra cameras)",
              "goalie": "no goalies in this mode of play (Game settings › Rink and play): no expected goals",
              "ball_main": "the ball data of this game comes from the second camera (old pipeline): "
                           "these steps work on the main camera and would replace it"}


def _enabled(step, settings):
    """a step with "when" runs only if that setting is on; a dotted setting ("alt.sources", a
    group's entry) counts as off while it is missing"""
    if not step.when:
        return True
    if step.when == "alt":             # second camera: on once anything of it is set for the game
        return bool(settings.get("alt"))
    if step.when == "ball_main":       # ball made on the second camera: never redo it from the main one
        return bool(settings.get("ball", True)) and settings.get("ball_camera", "main") != "alt"
    if step.when == "goalie":          # modes of play without goalies: no xG model for them
        from .settings import play
        return play(settings)["goalie"]
    if "." not in step.when:
        return bool(settings.get(step.when, True))
    v = settings
    for k in step.when.split("."):
        v = v.get(k) if isinstance(v, dict) else None
    return bool(v)


def state(game, step, settings=None):
    settings = settings if settings is not None else game.settings()
    if not _enabled(step, settings):
        why = step.when if step.when != "ball_main" or settings.get("ball", True) else "ball"
        return State(step.id, "off", reason=OFF_REASON.get(why, f"{why} is off for this game"))
    run_mark = _running(game, step)
    if run_mark.exists():
        try:
            pid = json.loads(run_mark.read_text())["pid"]
        except (ValueError, KeyError, OSError):
            pid = None
        if pid and _alive(pid):
            return State(step.id, "running")
        if any(game.exists(k) for k in step.outputs):
            return State(step.id, "stale", reason="stopped before it finished: outputs may be incomplete")
    missing = [k for k in step.inputs if not game.exists(k)]
    outs = step.outputs or step.edits
    have = [k for k in outs if game.exists(k)]
    if step.kind == "person" and not step.outputs:
        # pure editing steps (label check, stop check) are never "done" by files alone:
        # done when their edit marker exists
        mark = _marker(game, step)
        if missing:
            return State(step.id, "waiting", missing=missing)
        return State(step.id, "done" if mark.exists() else "manual")
    if missing and len(have) < len(outs):
        return State(step.id, "waiting", missing=missing)
    if len(have) < len(outs):
        return State(step.id, "manual" if step.kind == "person" else "ready")
    out_t = min(game.mtime(k) for k in outs)
    newer = [k for k in step.inputs + tuple(o for o in step.optional if game.exists(o))
             if game.exists(k) and game.mtime(k) > out_t + TOL]
    if newer and step.kind != "person":
        return State(step.id, "stale", stale_by=newer)
    return State(step.id, "done")


def status(game):
    settings = game.settings()
    return [checked(game, state(game, s, settings)) for s in STEPS]


def checked(game, st):
    """#11: a step whose output a person has checked since (clock after the stop check, labels
    after Label issues) is done: a Run must not redo it over the checked work"""
    if st.status in ("ready", "stale"):
        prot = protected(game, BY_ID[st.step])
        if prot:
            return State(st.step, "done", reason="checked by a person in " + ", ".join(
                BY_ID[e].title for _, e in prot) + " (rerun it on purpose to replace that)")
    return st


def _marker(game, step):
    return game.path("reports") / f"{step.id}.done"


def _running(game, step):
    """per machine (the media cache, never shared): a process id means nothing elsewhere"""
    return game.cache("running") / f"{step.id}.running"


def _alive(pid):
    if pid == os.getpid():
        return True
    if sys.platform == "win32":
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))     # QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return code.value == 259                                             # STILL_ACTIVE
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def mark_done(game, step_id, who=None):
    """person editing steps (label check, stop check): the tool calls this when the person
    finishes, so the step shows as done"""
    p = _marker(game, BY_ID[step_id])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"at": dt.datetime.now().isoformat(timespec="seconds"), "by": who}))


def protected(game, step):
    """outputs of `step` that a later person step has edited (their marker is newer)"""
    out = []
    for k in step.outputs:
        for e in editors_of(k):
            m = _marker(game, e)
            if m.exists() and game.exists(k):
                out.append((k, e.id))
    return out


def backup(game, key, why):
    """copy a file / folder of the game to backup/<time>_<why>/<its path>"""
    src = game.path(key)
    if not src.exists():
        return None
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    try:
        rel = src.relative_to(game.dir)          # extra cameras: their own file names (#40)
    except ValueError:
        rel = FILES[key.split("@")[0]][1].rstrip("/")
    dst = game.dir / "backup" / f"{stamp}_{why}" / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    (shutil.copytree if src.is_dir() else shutil.copy2)(src, dst)
    return dst


class StepRefused(RuntimeError):
    pass


def run(game, step_id, overwrite=False, log=print, **options):
    """Run one step (not person steps: those happen in their tool). Returns the seconds taken."""
    step = BY_ID[step_id]
    if step.kind == "person" and not step.func:
        raise StepRefused(f"{step.title} is done by a person in the '{step.tool}' tool")
    settings = game.settings()
    if not _enabled(step, settings):
        why = step.when if step.when != "ball_main" or settings.get("ball", True) else "ball"
        raise StepRefused(f"{step.title}: " + OFF_REASON.get(why, f"{why} is switched off for this game"))
    if "compute" in step.needs and not hw.compute_installed():
        raise StepRefused(f"{step.title} needs the compute module (This computer > Install)")
    missing = [k for k in step.inputs if not game.exists(k)]
    if missing:
        raise StepRefused(f"{step.title}: missing {', '.join(missing)}")
    prot = protected(game, step)
    if prot and not overwrite:
        names = ", ".join(f"{k} (checked in '{BY_ID[e].title}')" for k, e in prot)
        raise StepRefused(f"{step.title} would overwrite checked work: {names}. Run with overwrite "
                          f"to replace it (a backup is kept).")
    for k, e in prot:
        log(f"backup of {k} -> {backup(game, k, 'before-' + step.id)}")
        _marker(game, BY_ID[e]).unlink(missing_ok=True)
    rm = _running(game, step)
    rm.write_text(json.dumps({"pid": os.getpid(), "at": dt.datetime.now().isoformat(timespec="seconds")}))
    t0 = time.time()
    _log_line(game, f"start {step.id}")
    try:
        mod, fn = step.func.split(":")
        func = getattr(importlib.import_module(mod), fn)
        func(game, log=log, **options)
    except Exception:
        _log_line(game, f"FAILED {step.id}\n{traceback.format_exc()}")
        raise
    for k in step.outputs:          # #10: a folder output kept old files (thumbnails of known
        d = game.path(k)            # tracks): stamp it, so its time is the run's time
        if d.is_dir():
            (d / ".gcs_stamp").write_text(dt.datetime.now().isoformat(timespec="seconds"))
    rm.unlink(missing_ok=True)       # only on success: a failed or killed step stays marked
    took = time.time() - t0
    _log_line(game, f"done {step.id} in {took:.0f} s")
    return took


def _log_line(game, text):
    p = game.path("reports") / "log.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(f"{dt.datetime.now().isoformat(timespec='seconds')} {text}\n")


def plan(game, targets=None, stages=None, steps=None):
    """automatic steps that are ready or stale, in pipeline order, optionally limited to
    stages, to given steps (a tool's) or to what the target steps need. A step whose inputs
    an earlier planned step makes counts as ready."""
    st = {s.step: s for s in status(game)}
    todo, coming = [], set()
    for s in STEPS:
        if stages and s.stage not in stages:
            continue
        if steps and s.id not in steps:
            continue
        if s.kind != "person" and st[s.id].status == "waiting" and st[s.id].missing \
                and all(k in coming for k in st[s.id].missing):
            todo.append(s.id)
            coming.update(s.outputs)
            continue
        if targets and s.id not in _needed_for(targets):
            continue
        if s.kind != "person" and st[s.id].status in ("ready", "stale"):
            todo.append(s.id)
            coming.update(s.outputs)
    return todo


def _needed_for(targets):
    need, stack = set(), list(targets)
    while stack:
        sid = stack.pop()
        if sid in need:
            continue
        need.add(sid)
        s = BY_ID[sid]
        for k in s.inputs:
            stack += [w.id for w in STEPS if k in w.outputs]
    return need


def run_chain(game, step_ids, log=print, stop_on_error=True, **options):
    """run several steps in order, keeping the machine awake; re-checks readiness before each
    (an earlier step may have produced the inputs)"""
    done, failed = [], []
    queue, scope = list(step_ids), options.pop("replan", None)
    with hw.keep_awake():
        while queue:
            sid = queue.pop(0)
            st = state(game, BY_ID[sid])
            if st.status not in ("ready", "stale"):
                log(f"skip {sid}: {st.status} {' '.join(st.missing)}")
                continue
            log(f"== {sid}")
            try:
                run(game, sid, log=log, **options.get(sid, {}))
                done.append(sid)
                if scope:        # #24: re-check what this step made stale / ready
                    order = [s.id for s in STEPS]
                    more = [x for x in plan(game, steps=scope) if x not in queue and x != sid and done.count(x) < 2
                            and not protected(game, BY_ID[x])]
                    if more:
                        log(f"-- also: {' '.join(more)}")
                        queue = sorted(set(queue) | set(more), key=order.index)
            except Exception as e:     # noqa: BLE001  report and go on / stop
                failed.append((sid, str(e)))
                log(f"!! {sid}: {e}")
                if stop_on_error:
                    break
    return done, failed
