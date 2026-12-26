"""Player labels per track (labels/labels.json) and per detection (labels/labels_rows.npz).

labels.json: {"labels": {track_id: label}, "splits": [[track_id, frame, new_id], ...]}
  label = jersey number, "00" = opponent, "rr" = referee / spectator / ghost; "0" means "00".
labels_rows.npz: row (line of the detections file), tid (track at labeling time), label.
  It is the ground truth that survives re-tracking.
"""
import json
import os

import numpy as np
import pandas as pd

from ..core.layout import write_json


def norm(lab):
    lab = str(lab)
    return "00" if lab == "0" else lab


def load(path):
    """(labels {track_id: label}, splits [(tid, frame, new_id)])"""
    if not path or not os.path.exists(path):
        return {}, []
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    if "labels" not in d:
        return {int(k): norm(v) for k, v in d.items()}, []
    return ({int(k): norm(v) for k, v in d["labels"].items()},
            [tuple(int(x) for x in s) for s in d.get("splits", [])])


def save(path, labels, splits=()):
    write_json(path, {"labels": {str(k): v for k, v in sorted(labels.items())},
                      "splits": [list(s) for s in splits]})


def apply_splits(tr, splits):
    """Rows of track tid from `frame` on get new_id; splits in order (a later split may cut a
    track an earlier one created). Same result as the old per-split full-table mask, but per
    track: O(rows of the split track) instead of O(all rows) per split."""
    if not splits:
        return tr
    tid = tr.track_id.to_numpy().copy()
    fr = tr.frame.to_numpy()
    rows = pd.Series(np.arange(len(tid))).groupby(tid).apply(lambda s: s.to_numpy()).to_dict()
    for t, f, new in splits:
        idx = rows.get(t)
        if idx is None or not len(idx):
            continue
        m = fr[idx] >= f
        if not m.any():
            continue
        moved = idx[m]
        tid[moved] = new
        rows[t] = idx[~m]
        rows[new] = np.sort(np.r_[rows.get(new, np.empty(0, int)), moved])
    tr = tr.copy()
    tr["track_id"] = tid
    return tr


def load_rows(path):
    d = np.load(path)
    return d["row"], d["tid"], d["label"]


def check_rows(path, tr, tol=0.005):
    """message if the tracks no longer match the per-detection labels (re-tracked since)"""
    if not path or not os.path.exists(path) or "row" not in tr:
        return None
    row, tid, _ = load_rows(path)
    if not len(row):
        return None
    cur = pd.Series(tr.track_id.to_numpy(), index=tr.row.to_numpy())
    now = cur.reindex(row).to_numpy()
    bad = float(np.mean(~(now == tid)))
    if bad > tol:
        return (f"{bad:.0%} of the labeled detections now belong to other tracks: the tracks were "
                f"changed after labeling; carry the labels over first")
    return None


def save_rows(path, tr, labels):
    """label of every detection (row of the detections file) of a labeled track"""
    tid = tr.track_id.to_numpy()
    ids = np.array(sorted(labels), dtype=tid.dtype)
    m = np.isin(tid, ids)
    lab = np.array([labels[int(t)] for t in ids], dtype="<U3")
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, row=tr.row.to_numpy()[m].astype(np.int64), tid=tid[m].astype(np.int64),
                 label=lab[np.searchsorted(ids, tid[m])] if m.any() else lab[:0])
    os.replace(tmp, path)
