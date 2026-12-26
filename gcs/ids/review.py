"""The checked identification into the labels (port of apply_review.py). Per track: the person's
decision in review.json (changed or confirmed) wins; tracks nobody looked at get the proposal when
its probability is >= min_p (listed in labels_auto.json); "x" (two players) and "?" stay unlabeled.
Labels set by hand earlier (not in an earlier labels_auto.json) are never changed. A track split in
the video view (decision with "segs") becomes several tracks (splits, new ids; labels_review.json
lists them so a rerun replaces instead of adding them twice)."""
import json
import shutil

import pandas as pd

from . import labels as LB


def apply(game, min_p=0.9, dry_run=False, log=print, low_colour=True, **_):
    a = pd.read_csv(game.path("assign"), dtype={"label": str})
    raw = game.read_json("review")["decisions"]
    dec = {int(t): d["label"] for t, d in raw.items()}
    segs = {int(t): d["segs"] for t, d in raw.items() if len(d.get("segs") or []) > 1}
    lpath, apath, rpath = game.path("labels"), game.path("labels_auto"), game.path("labels_review")
    labels, splits = LB.load(lpath)
    old_auto = {int(t): v for t, v in json.loads(apath.read_text(encoding="utf-8")).items()} if apath.exists() else {}
    old_rev = json.loads(rpath.read_text(encoding="utf-8")) if rpath.exists() else {"splits": [], "ids": []}
    rev_splits = {tuple(x) for x in old_rev["splits"]}
    splits = [s for s in splits if tuple(s) not in rev_splits]
    rev_ids = set(old_rev["ids"])
    hand = {t: v for t, v in labels.items() if old_auto.get(t) != v and t not in dec and t not in rev_ids}
    new, auto = dict(hand), {}
    n = {"checked": 0, "automatic": 0, "kept by hand": len(hand), "split": 0}
    tr = pd.read_csv(game.path("tracks"), usecols=lambda c: c in ("frame", "track_id", "row", "y_m"))
    next_id = int(max([tr.track_id.max()] + [s[2] for s in splits])) + 1
    split_tracks = {s[0] for s in splits}
    new_splits, new_ids = [], []
    for t, v in dec.items():
        if t in segs and t not in hand:
            if t in split_tracks:
                log(f"track {t}: already split by hand, video split ignored")
            else:
                prev = t
                for k, (f, lab) in enumerate(sorted(segs[t])):
                    cur = t
                    if k:
                        cur, next_id = next_id, next_id + 1
                        new_splits.append((prev, int(f), cur))
                        new_ids.append(cur)
                    if lab not in ("x", "?"):
                        new[cur] = lab
                    prev = cur
                n["split"] += 1
                continue
        if v not in ("x", "?") and t not in hand:
            new[t] = v
            n["checked"] += 1
    for r in a.itertuples():
        t = int(r.track_id)
        if t in new or t in dec or r.label == "?" or r.p < min_p:
            continue
        new[t] = r.label
        auto[t] = r.label
        n["automatic"] += 1
    low = auto_low(game, a, tr, new, dec, splits + new_splits, min_p, log) if low_colour else {}
    new.update(low)
    auto.update(low)
    n["auto-low"] = len(low)
    log(f"{len(new)} labeled tracks ({', '.join(f'{v} {k}' for k, v in n.items())})")
    if dry_run:
        return n
    if lpath.exists():
        shutil.copy2(lpath, str(lpath) + ".bak")
    splits = splits + new_splits
    lpath.parent.mkdir(parents=True, exist_ok=True)
    LB.save(lpath, new, splits)
    game.write_json("labels_auto", {str(t): v for t, v in sorted(auto.items())})
    game.write_json("labels_review", {"splits": [list(x) for x in new_splits], "ids": new_ids,
                                      "auto_low": {str(t): v for t, v in sorted(low.items())}})
    LB.save_rows(game.path("labels_rows"), LB.apply_splits(tr, splits), new)
    if game.exists("clock"):                       # #23c
        try:
            from .rinkcount import check
            check(game, log)
        except Exception as e:      # noqa: BLE001  a report, never a reason for Apply to fail
            log(f"rink count skipped: {e}")
    return n


def auto_low(game, a, tr, labels, dec, splits, min_p, log=print, max_overlap=0.1, line_p=0.7):
    """#23a: unchecked tracks in our color group get their lineup proposal below min_p too
    (checked proposals of 0.5-0.9 were ~88 % right in DRL). Never ?/x/00/rr, never ref / unclear /
    their colors, never a track the person decided or a split source; skipped when > 10 % of
    its frames already carry that number. #30: a proposal below line_p is left for the check list
    when the track runs mostly with >= 3 players of another line and < 2 of its own."""
    import numpy as np
    from ..data import lineup as LU
    if not (game.exists("team") and game.exists("lineup")):
        return {}
    lines = LU.load(game.path("lineup"))
    nums = set(LU.numbers(lines))
    gk = set(LU.goalies(lines))
    line_of = {k: v for k, v in LU.line_of(lines).items() if k not in gk}
    team = pd.read_csv(game.path("team")).set_index("track_id").team
    src = {s[0] for s in splits}
    cand = a[~a.track_id.isin(labels) & ~a.track_id.isin(dec) & ~a.track_id.isin(src)
             & a.label.isin(nums) & (a.p < min_p) & (a.track_id.map(team) == "us")]
    if not len(cand):
        return {}
    trs = LB.apply_splits(tr, splits)
    lab = trs[trs.track_id.isin(labels)].assign(lab=lambda d: d.track_id.map(labels))
    taken = set(zip(lab.lab, lab.frame))
    rink = lab[lab.y_m >= -0.3] if "y_m" in lab else lab        # on the rink, not on the bench
    on = rink.groupby("frame").lab.apply(set).to_dict()
    fr_of = tr[tr.track_id.isin(cand.track_id)].groupby("track_id").frame.apply(np.asarray)
    tc = tr[tr.track_id.isin(cand.track_id)]
    rink_of = (tc[tc.y_m >= -0.3] if "y_m" in tc else tc).groupby("track_id").frame.apply(np.asarray)
    add, n_ov, n_line, pr = {}, 0, 0, {}
    for r in cand.sort_values("p", ascending=False).itertuples():
        f = fr_of.get(r.track_id)
        if f is None or not len(f):
            continue
        if np.mean([(r.label, x) in taken for x in f]) > max_overlap:
            n_ov += 1
            continue
        add[int(r.track_id)] = r.label
        pr[int(r.track_id)] = r.p
        taken.update((r.label, x) for x in f)
        fr_r = rink_of.get(r.track_id)
        for x in (fr_r if fr_r is not None else ()):
            on.setdefault(x, set()).add(r.label)
    for t, lab_ in list(add.items()):      # second pass, with every new label on the rink
        fr_r = rink_of.get(t)
        if pr[t] >= line_p or lab_ not in line_of or fr_r is None or not len(fr_r):
            continue
        cnt = pd.Series([q for x in fr_r for q in on.get(x, ()) if q != lab_]).value_counts()
        mates = [q for q, k in cnt.items() if k >= 0.5 * len(fr_r) and q in line_of]
        other = [q for q in mates if line_of[q] != line_of[lab_]]
        same = [q for q in mates if line_of[q] == line_of[lab_]]
        if len(other) >= 3 and len(same) < 2:
            del add[t]
            n_line += 1
    log(f"own-color tracks below {min_p:g}: {len(add)} labeled (auto-low), {n_ov} skipped (number "
        f"already on), {n_line} left for checking (other line on)")
    return add


def record_fixes(game, fixes):
    """label fixes made later (Label issues: {track id in the labels: label, "" = none}) also into
    the ID check's decisions, so that applying the check again keeps them. A piece of a track split
    in the ID check (an id from labels_review.json) changes that piece's label in its decision."""
    if not game.exists("review"):
        return 0
    R = game.read_json("review")
    dec = R.setdefault("decisions", {})
    rp = game.path("labels_review")
    rv = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {"splits": []}
    parent = {int(c): (int(p), int(f)) for p, f, c in rv.get("splits", [])}
    n = 0
    for t, lab in fixes.items():
        t = int(t)
        lab = LB.norm(lab) if lab not in ("", None) else "?"
        root, start = t, None
        if t in parent:
            start = parent[t][1]
            while root in parent:
                root = parent[root][0]
        d = dec.get(str(root))
        segs = (d or {}).get("segs") or []
        if len(segs) > 1:
            k = 0 if start is None else next((i for i, s in enumerate(segs) if int(s[0]) == start), None)
            if k is None:
                continue
            segs[k][1] = lab
            d["label"] = segs[0][1]
        elif start is None:
            dec[str(t)] = {**(d or {}), "label": lab, "sw_ok": True, "by": "user"}
        else:
            continue
        n += 1
    game.write_json("review", R)
    return n
