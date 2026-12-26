"""Label issues, the keyboard reviewer (#21): the review_issues.py workflow as a Studio page.
One issue at a time in a loop; click a box to select its track, type a label + Enter, s splits the
selected track at the current frame, d removes its label, empty Enter = issue done. Every change is
saved at once (labels + per-detection rows) and recorded for the ID check; every decision goes to
issues_reviewed.csv. Before the step is marked done the duplicate check runs again (#28c): fixes
that put one number on two tracks at once come back as new issues."""
import csv
import datetime as dt
import threading

import numpy as np
import pandas as pd

from . import labels as LB
from ..core.settings import game_fps

_LOCK = threading.Lock()
_CACHE = {}
OWN_SKIP = ("00", "rr")


class State:
    """tracks with the person's splits applied, sorted by frame, kept in memory per game"""

    def __init__(self, game):
        self.game = game
        self.labels, self.splits = LB.load(game.path("labels"))
        tr = pd.read_csv(game.path("tracks"), usecols=["frame", "track_id", "x1", "y1", "x2", "y2", "row"])
        tr = LB.apply_splits(tr, self.splits)
        tr = tr.sort_values(["frame", "track_id"], kind="stable").reset_index(drop=True)
        self.tr = tr
        self.FR = tr.frame.to_numpy()
        self.TID = tr.track_id.to_numpy().copy()
        self.BOX = tr[["x1", "y1", "x2", "y2"]].to_numpy().astype(np.float32)
        self.fps = float(game_fps(game))
        self.key = self._key()

    def _key(self):
        g = self.game
        return tuple(g.path(k).stat().st_mtime if g.exists(k) else 0 for k in ("tracks", "labels"))

    def save(self):
        LB.save(self.game.path("labels"), self.labels, self.splits)
        tr = self.tr.copy()
        tr["track_id"] = self.TID
        LB.save_rows(self.game.path("labels_rows"), tr, self.labels)
        self.key = self._key()

    def frames_of(self, t):
        return self.FR[self.TID == t]


def state(game):
    with _LOCK:
        s = _CACHE.get(str(game.dir))
        if s is None or s.key != s._key():
            s = _CACHE[str(game.dir)] = State(game)
        return s


def _issues(game):
    return pd.read_csv(game.path("issues"), dtype={"label": str}).fillna("") if game.exists("issues") else pd.DataFrame()


def _done_keys(game):
    """decisions made on this issue list (an issue listed again by a newer check needs a new look)"""
    p = game.path("issues_reviewed")
    if not p.exists() or not game.exists("issues"):
        return set()
    rv = pd.read_csv(p, dtype={"label": str})
    made = pd.Timestamp.fromtimestamp(game.path("issues").stat().st_mtime).floor("s")
    rv = rv[pd.to_datetime(rv.time) >= made]
    return {(str(k), str(l), int(a), int(b)) for k, l, a, b in zip(rv.kind, rv.label, rv.f0, rv.f1)}


def overview(game):
    s = state(game)
    iss = _issues(game)
    done = _done_keys(game)
    rows = iss.to_dict("records") + rink_rows(game, s.fps, len(iss))
    for r in rows:
        r["done"] = (str(r["kind"]), str(r["label"]), int(r["f0"]), int(r["f1"])) in done
    rc = game.read_json("rink_count") if game.exists("rink_count") else {}
    low = rc.get("low_players") or []
    rink_note = ("Little time on the rink compared with their linemates (tracks of them likely without a label; "
                 "look in the too-few stretches): " + ", ".join(
                     f"#{x['player']} {x['seconds'] // 60}:{x['seconds'] % 60:02d} (line {x['line_median'] // 60}:"
                     f"{x['line_median'] % 60:02d})" for x in low)) if low else ""
    return {"issues": rows, "rink_note": rink_note, "fps": s.fps, "last_frame": int(s.FR[-1]) if len(s.FR) else 0,
            "labels": {str(k): v for k, v in s.labels.items()}}


def rink_rows(game, fps, n0):
    """#23c: stretches with too few / too many of our players on the rink, as extra list items
    (recomputed when the labels changed since the last count)"""
    if not game.exists("clock"):
        return []
    try:
        from .rinkcount import check
        p = game.path("rink_count")
        if not p.exists() or p.stat().st_mtime < game.path("labels").stat().st_mtime:
            check(game, log=lambda *a: None)
        rc = game.read_json("rink_count")
    except Exception:      # noqa: BLE001
        return []
    out = []
    for k, r in enumerate(rc.get("runs", [])[:60]):
        t = r["f0"] / fps
        few = r["kind"] == "fewer"
        out.append({"issue": n0 + k + 1, "kind": "too few on rink" if few else "too many on rink", "label": "",
                    "time": f"{t // 60:02.0f}:{t % 60:04.1f}", "seconds": r["seconds"], "f0": r["f0"], "f1": r["f1"],
                    "tracks": " ".join(map(str, r.get("tracks", []))),
                    "info": f"{r['expected']} of ours expected, {r['seen']} with a number"
                    + ((f"; missing from the line on the rink: #{', #'.join(r['missing'])}" if r.get("missing") else "")
                       + (f"; unlabeled tracks in our colors: {', '.join(map(str, r['tracks']))} (Tab cycles)"
                          if r.get("tracks") else "; no unlabeled track in our colors: maybe not detected")
                       if few else ": a number twice, or a bench player counted on the rink")})
    return out


def boxes(game, lo, hi):
    """every box in frames lo..hi: parallel lists (game-video pixels)"""
    s = state(game)
    a, b = np.searchsorted(s.FR, [int(lo), int(hi) + 1])
    box = np.round(s.BOX[a:b], 1)
    tids = s.TID[a:b]
    return {"lo": int(lo), "hi": int(hi), "f": s.FR[a:b].tolist(), "t": tids.tolist(),
            "b": box.tolist(), "labels": {str(t): s.labels.get(int(t)) for t in np.unique(tids)}}


def track(game, t):
    s = state(game)
    fs = s.frames_of(int(t))
    return {"t": int(t), "label": s.labels.get(int(t)), "first": int(fs[0]) if len(fs) else None,
            "last": int(fs[-1]) if len(fs) else None}


def assign(game, t, lab, issue=None):
    """label track t; returns the overlap conflict / long-track warning like review_issues.py"""
    from . import review
    s = state(game)
    t, lab = int(t), LB.norm(lab)
    old = s.labels.get(t)
    s.labels[t] = lab
    s.save()
    review.record_fixes(game, {t: lab})
    out = {"ok": True, "label": lab}
    fr = s.frames_of(t)
    if lab not in OWN_SKIP:
        for u, l2 in s.labels.items():
            if l2 == lab and u != t:
                ov = np.intersect1d(s.frames_of(u), fr)
                if len(ov) > 5:
                    out["conflict"] = {"t": int(u), "from": int(ov[0]), "to": int(ov[-1]),
                                       "note": f"#{lab} is also on track {u} for {len(ov) / s.fps:.1f} s "
                                               f"(magenta) - Tab selects it"}
                    break
    grp = lambda x: "own" if x not in (None,) + OWN_SKIP else "other"  # noqa: E731
    if "conflict" not in out and old is not None and old != lab and issue and len(fr):
        span = (fr.max() - fr.min() + 1) / s.fps
        f0, f1 = int(issue["f0"]), int(issue["f1"])
        part = (f1 - f0 + 1) / s.fps
        if span > max(10.0, 2 * part) and (fr.min() < f0 - 2 * s.fps or fr.max() > f1 + 2 * s.fps):
            # 0.3.2: the fix covers the whole track, the issue only a part: offer the split
            before = (min(f0, int(fr.max())) - int(fr.min())) / s.fps
            out["partial"] = {"t": t, "old": old, "label": lab, "first": int(fr.min()), "last": int(fr.max()),
                              "f0": f0, "f1": f1}
            out["warn"] = (f"track {t} was #{old} for the whole {span:.0f} s; this issue shows only {part:.0f} s. "
                           f"It runs {before:.0f} s before the issue: if that part really is #{old}, split "
                           f"where the other player takes over")
    return out


def assign_from(game, t, lab, f, old):
    """0.3.2: track t keeps `old` before frame f and gets `lab` from f on (a split)"""
    from . import review
    s = state(game)
    t = int(t)
    d = split(game, t, f)
    if not d["ok"]:
        return d
    s.labels[d["new"]] = LB.norm(lab)
    if old in (None, ""):
        s.labels.pop(t, None)
    else:
        s.labels[t] = LB.norm(old)
    s.save()
    review.record_fixes(game, {t: old or ""})
    return {"ok": True, "new": d["new"], "label": LB.norm(lab),
            "note": f"split at this frame: track {t} stays #{old or '-'}, track {d['new']} is {LB.norm(lab)}"}


def unlabel(game, t):
    from . import review
    s = state(game)
    if s.labels.pop(int(t), None) is not None:
        s.save()
        review.record_fixes(game, {int(t): ""})
    return {"ok": True}


def split(game, t, f):
    s = state(game)
    t, f = int(t), int(f)
    fs = s.frames_of(t)
    if not len(fs) or not (fs[0] < f <= fs[-1]):
        return {"ok": False, "note": "split: the selected track must exist before and at this frame"}
    new_id = int(max(s.TID.max(), max(s.labels, default=0), max((x[2] for x in s.splits), default=0))) + 1
    s.TID[(s.TID == t) & (s.FR >= f)] = new_id
    s.splits.append((t, f, new_id))
    s.save()
    return {"ok": True, "new": new_id, "note": f"split: from here on track {new_id} (no label) - type its label"}


def decide(game, issue, decision, actions):
    p = game.path("issues_reviewed")
    new = not p.exists()
    with open(p, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["time", "issue", "kind", "label", "f0", "f1", "decision", "actions"])
        w.writerow([dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), issue["issue"], issue["kind"], issue["label"],
                    int(issue["f0"]), int(issue["f1"]), decision, " ".join(actions or [])])
    return {"ok": True}


def dup_recheck(game, min_s=0.5):
    """#28c: same number on two tracks at the same time after the fixes -> new issues appended to the
    list (kind "dup after fixes"); returns how many"""
    s = state(game)
    by = {}
    for t, lab in s.labels.items():
        if lab not in OWN_SKIP:
            by.setdefault(lab, []).append(t)
    iss = _issues(game)
    seen = {(str(r.label), str(r.tracks)) for r in iss.itertuples()} if len(iss) else set()
    new = []
    for lab, ts in by.items():
        if len(ts) < 2:
            continue
        fr = {t: s.frames_of(t) for t in ts}
        for i, a in enumerate(ts):
            for b in ts[i + 1:]:
                ov = np.intersect1d(fr[a], fr[b])
                if len(ov) >= min_s * s.fps:
                    key = (lab, f"{a} {b}")
                    if key in seen or (lab, f"{b} {a}") in seen:
                        continue
                    f0, f1 = int(ov[0]), int(ov[-1])
                    sec = f0 / s.fps
                    new.append({"kind": "dup after fixes", "label": lab,
                                "time": f"{int(sec // 60)}:{sec % 60:04.1f}", "seconds": round((f1 - f0) / s.fps, 1),
                                "f0": f0, "f1": f1, "tracks": f"{a} {b}",
                                "info": f"#{lab} on tracks {a} and {b} at once for {len(ov) / s.fps:.1f} s"})
    if new:
        df = pd.concat([iss, pd.DataFrame(new)], ignore_index=True)
        df["issue"] = np.arange(1, len(df) + 1)
        mt = game.path("issues").stat().st_mtime
        df[["issue", "kind", "label", "time", "seconds", "f0", "f1", "tracks", "info"]].to_csv(game.path("issues"), index=False)
        import os
        os.utime(game.path("issues"), (mt, mt))      # decisions made so far stay valid
    return len(new)
