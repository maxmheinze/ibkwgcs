"""Inconsistencies in the labels, biggest first, for the label issues tool (port of check_labels.py,
checks verbatim): dup (a number on two boxes > 2 m apart), speed (a number jumps faster than a
player runs), count (7+ of ours while the opponents have < 6, or the reverse), id (the network sees
someone else for 2 s: needs the per-crop predictions), color (jersey color model trained on the
labels), team (box in the other team's color group), bench (an own track passes the bench: often a
substitution inside one track). Incidents marked ok in issues_reviewed.csv are not listed again.

    find(game)   -> issues.csv; on games with the identification network: dup speed id team bench
"""
import json
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import labels as LB
from ..core.settings import game_fps

DEFAULTS = dict(periods=True, dup_dist=2.0, max_speed=9.0, speed=False, jump_m=4.0, net=False, id_seconds=2.0,
                id_conf=0.8, net_ok=0.5, bench_y=1.0, bench_pass_y=0.5, only=None, min_seconds=1 / 3,
                color_seconds=2)

FPS = None   # frame rate of the game's video, set in main()
OWN, OPP, RR = "own", "opp", "rr"


def group_of(lab):
    return OPP if lab == "00" else RR if lab == "rr" else OWN


def runs_of(frames, max_gap):
    """[(first, last)] of runs in sorted frames, allowing gaps up to max_gap."""
    if len(frames) == 0:
        return []
    br = np.where(np.diff(frames) > max_gap)[0]
    starts = np.r_[0, br + 1]
    ends = np.r_[br, len(frames) - 1]
    return [(int(frames[a]), int(frames[b])) for a, b in zip(starts, ends)]


def color_proba(tr, k=15, folds=5, seed=0):
    """P(own/opp/rr) per (track, second), each track predicted without its own data."""
    from sklearn.neighbors import KNeighborsClassifier
    d = tr.dropna(subset=["L"]).copy()
    d["w"] = d.frame // FPS
    W = d.groupby(["track_id", "w"]).agg(L=("L", "median"), a=("a", "median"),
                                         b=("b", "median"), grp=("grp", "first"),
                                         n=("frame", "size")).reset_index()
    W = W[W.n >= FPS / 3].reset_index(drop=True)
    tids = W.track_id.unique()
    fold = dict(zip(tids, np.random.default_rng(seed).integers(0, folds, len(tids))))
    W["fold"] = W.track_id.map(fold)
    X = W[["L", "a", "b"]].to_numpy(float) * np.array([0.5, 1.0, 1.0])
    P = np.zeros((len(W), 3))
    classes = [OWN, OPP, RR]
    for f in range(folds):
        m = (W.fold == f).to_numpy()
        if not m.any():
            continue
        knn = KNeighborsClassifier(k).fit(X[~m], W.grp[~m])
        pr = knn.predict_proba(X[m])
        for j, c in enumerate(knn.classes_):
            P[m, classes.index(c)] = pr[:, j]
    W["p_own"], W["p_opp"], W["p_rr"] = P[:, 0], P[:, 1], P[:, 2]
    return W


def net_proba(tr, game, win=1.0):
    """Per crop of the labeled tracks: frame, track_id, label class index and the
    network's class probabilities, smoothed over +-win/2 s within the track."""
    lp = np.load(game.path("crop_lp")).astype(np.float32)
    with open(game.path("crop_lp").with_suffix(".json")) as fh:
        classes = json.load(fh)["classes"]
    idx = pd.read_csv(game.path("crops_index"), usecols=["row"])
    cix = {c: k for k, c in enumerate(classes)}
    d = tr[["row", "frame", "track_id", "lab"]].merge(
        pd.DataFrame({"row": idx.row.to_numpy(), "k": np.arange(len(idx))}), on="row")
    d = d.sort_values(["track_id", "frame"]).reset_index(drop=True)
    P = np.zeros((len(d), len(classes)), np.float32)
    for t, ix in d.groupby("track_id").indices.items():
        f = d.frame.to_numpy()[ix]
        x = lp[d.k.to_numpy()[ix]]
        c = np.vstack([np.zeros((1, x.shape[1]), np.float32), np.cumsum(x, 0)])
        lo = np.searchsorted(f, f - win * FPS / 2)
        hi = np.searchsorted(f, f + win * FPS / 2, side="right")
        m = (c[hi] - c[lo]) / (hi - lo)[:, None]
        e = np.exp(m - m.max(1, keepdims=True))
        P[ix] = e / e.sum(1, keepdims=True)
    d["y"] = [cix.get(x, cix["rr"]) for x in d.lab]
    return d, P, classes



def find(game, log=print, **options):
    global FPS
    o = dict(options)
    if "net" not in o and game.exists("crop_lp"):
        # the identification network's per-crop view: the 4K games' set of checks
        o.setdefault("net", True)
        o.setdefault("speed", True)
        o.setdefault("only", ["dup", "speed", "id", "team", "bench"])
    args = SimpleNamespace(**{**DEFAULTS, **{k: v for k, v in o.items() if k in DEFAULTS}})
    args.periods = args.periods and game.exists("periods")
    FPS = game_fps(game)
    min_frames = round(args.min_seconds * FPS)
    half = round(FPS / 2)

    labels, splits = LB.load(game.path("labels"))
    tr = pd.read_csv(game.path("tracks"), usecols=["frame", "track_id", "row", "x_m", "y_m",
                                           "L", "a", "b"])
    tstr = lambda f: f"{f / FPS // 60:02.0f}:{f / FPS % 60:04.1f}"  # noqa: E731
    tr = LB.apply_splits(tr, splits)
    msg = LB.check_rows(game.path("labels_rows"), tr)
    if msg:
        raise ValueError(msg)
    if args.periods:
        with open(game.path("periods")) as fh:
            per = json.load(fh)["periods"]
        m = np.zeros(len(tr), bool)
        for q in per:
            m |= (tr.frame >= q["start_frame"]) & (tr.frame < q["end_frame"])
        tr = tr[m]
    tr["lab"] = tr.track_id.map(labels)
    tr = tr.dropna(subset=["lab"]).copy()
    tr["grp"] = tr.lab.map(group_of)
    tr["bt"] = None
    if game.exists("team_groups"):
        from ..track import team as T
        tr["bt"] = T.box_teams(tr, game, FPS)
    else:
        log("no team groups: team check skipped")
    tr["bench"] = tr.y_m < args.bench_y
    own = tr[tr.grp == OWN]
    inc = []  # dict(kind, label, f0, f1, tracks, info)

    if args.net:
        nd, NP, ncls = net_proba(tr, game)
        ncix = {c: k for k, c in enumerate(ncls)}

    def net_view(ts, lab, f0, f1):
        """'net: <track> #24 91%, ...': the network's probability of `lab` per track."""
        if not args.net or lab not in ncix:
            return ""
        out = []
        for t in ts:
            m = ((nd.track_id == t) & nd.frame.between(f0, f1)).to_numpy()
            if m.any():
                out.append(f"{t} {NP[m, ncix[lab]].mean():.0%}")
        return f"; net says #{lab}: " + ", ".join(out) if out else ""

    # ---- dup: same number, two boxes far apart, same frame
    g = own.groupby(["lab", "frame"])
    n = g.track_id.nunique()
    spread = np.hypot(g.x_m.max() - g.x_m.min(), g.y_m.max() - g.y_m.min())
    bad = n[(n > 1) & (spread > args.dup_dist)].index.to_frame(index=False)
    for lab, fr in bad.groupby("lab").frame:
        for f0, f1 in runs_of(np.sort(fr.to_numpy()), half):
            if f1 - f0 + 1 < min_frames:
                continue
            seg = own[(own.lab == lab) & own.frame.between(f0, f1)]
            ts = seg.track_id.value_counts().index.tolist()
            sp = float(spread.loc[lab].loc[f0:f1].max())
            inc.append(dict(kind="dup", label=lab, f0=f0, f1=f1, tracks=ts,
                            info=f"#{lab} twice, up to {sp:.0f} m apart"
                            + net_view(ts, lab, f0, f1)))

    # ---- jump: a number continues in another track further away than a player
    # can run. Positions = median of the 5 boxes at the end / start of each track,
    # so 1-2-frame feet jitter does not count; only jumps over --jump-m.
    srt = own.sort_values("frame")
    head = srt.groupby("track_id").head(5).groupby("track_id")
    tail = srt.groupby("track_id").tail(5).groupby("track_id")
    se = pd.DataFrame({"lab": head.lab.first(), "s": head.frame.min(), "e": tail.frame.max(),
                       "x0": head.x_m.median(), "y0": head.y_m.median(),
                       "x1": tail.x_m.median(), "y1": tail.y_m.median()})
    for lab, d in (se.groupby("lab") if args.speed else []):
        d = d.sort_values("s")
        for (ta, A), (tb, B) in zip(d.iloc[:-1].iterrows(), d.iloc[1:].iterrows()):
            gap = B.s - A.e
            # a short overlap (< min-frames, too short for the dup check) counts too
            if gap < -min_frames or gap > 2 * FPS:
                continue
            dist = float(np.hypot(B.x0 - A.x1, B.y0 - A.y1))
            v = max(dist - 1.5, 0) / (max(gap, 1) / FPS)
            if dist > args.jump_m and v > args.max_speed:
                inc.append(dict(kind="speed", label=lab, f0=int(A.e) - half, f1=int(B.s) + half,
                                tracks=[int(ta), int(tb)],
                                info=f"#{lab} jumps {dist:.0f} m in {gap / FPS:.1f} s"))

    # ---- id: the network sees someone else in a stretch of the track
    if args.net:
        own_c = [k for k, c in enumerate(ncls) if c not in ("00", "rr")]
        top = NP.argmax(1)
        ptop = NP.max(1)
        py = NP[np.arange(len(nd)), nd.y.to_numpy()]
        # 00 <-> rr is not an error worth a look (both hidden in the outputs)
        hidden = ~np.isin(nd.y.to_numpy(), own_c) & ~np.isin(top, own_c)
        bad = (top != nd.y.to_numpy()) & (ptop >= args.id_conf) & (py < 0.2) & ~hidden
        fr_all = nd.frame.to_numpy()
        for t, ix in nd.groupby("track_id").indices.items():
            b = ix[bad[ix]]
            if not len(b):
                continue
            for f0, f1 in runs_of(fr_all[b], half):
                if f1 - f0 + 1 < args.id_seconds * FPS:
                    continue
                m = ix[(fr_all[ix] >= f0) & (fr_all[ix] <= f1)]
                k = np.bincount(top[m], minlength=len(ncls)).argmax()
                lab = labels[t]
                if group_of(lab) != OWN and ncls[k] not in ("00", "rr") and tr.bt.notna().any():
                    b_ = tr.bt[(tr.track_id == t) & tr.frame.between(f0, f1)]
                    if len(b_) and b_.isin(["them", "ref"]).mean() >= 0.6:
                        continue   # an opponent's jersey: the network is wrong here
                who = "00" if ncls[k] == "00" else "rr" if ncls[k] == "rr" else "#" + ncls[k]
                tf0, tf1 = fr_all[ix].min(), fr_all[ix].max()
                where = ("whole track" if f0 - tf0 < FPS and tf1 - f1 < FPS
                         else f"from {tstr(f0)}" if f0 - tf0 >= FPS and tf1 - f1 < FPS
                         else f"until {tstr(f1)}" if f0 - tf0 < FPS
                         else f"{tstr(f0)}-{tstr(f1)}")
                inc.append(dict(kind="id", label=lab, f0=int(f0), f1=int(f1), tracks=[int(t)],
                                info=f"{'#' if group_of(lab) == OWN else ''}{lab} track looks like "
                                     f"{who} ({NP[m, k].mean():.0%}, {where})"))

    # ---- color model
    W = color_proba(tr)
    yw = tr.assign(w=tr.frame // FPS).groupby(["track_id", "w"]).y_m.median()
    W = W[~(np.asarray(W.set_index(["track_id", "w"]).index.map(yw), float) < args.bench_y)]
    W = W.sort_values(["track_id", "w"])
    for t, d in W.groupby("track_id"):
        grp = d.grp.iloc[0]
        if grp == OWN:
            badw = d.w[d.p_own < 0.5].to_numpy()
            need, what = args.color_seconds, "looks like " + "opponent/rr"
        else:
            badw = d.w[d.p_own > 0.5].to_numpy()
            need, what = args.color_seconds + 1, "looks like own jersey"
        for w0, w1 in runs_of(badw, 1):
            if w1 - w0 + 1 < need:
                continue
            seg = d[d.w.between(w0, w1)]
            other = "opp" if seg.p_opp.mean() >= seg.p_rr.mean() else "rr"
            if grp != OWN:
                info = f"{labels[t]} track {what} ({seg.p_own.mean():.0%})"
            else:
                info = (f"#{labels[t]} track looks like {other} "
                        f"({1 - seg.p_own.mean():.0%})")
            inc.append(dict(kind="color", label=labels[t], f0=int(w0 * FPS),
                            f1=int((w1 + 1) * FPS - 1), tracks=[int(t)], info=info))

    # ---- count: too many of one team while the other has too few
    pk = W.set_index(["track_id", "w"])
    co = own[~own.bench].groupby("frame").lab.nunique()
    cp = tr[(tr.grp == OPP) & ~tr.bench].groupby("frame").track_id.nunique()
    allf = np.union1d(co.index, cp.index)
    co, cp = co.reindex(allf, fill_value=0), cp.reindex(allf, fill_value=0)
    from ..core.settings import play
    nf = play(game)["on_floor"]                  # 6 in 5 + goalie, 4 in 4 on 4 / 3 + goalie
    for cond, sus_grp, pcol, txt in (
            ((co > nf) & (cp < nf), OWN, "p_own", f"{nf + 1}+ own numbers, <{nf} opponents"),
            ((cp > nf) & (co < nf), OPP, "p_own", f"{nf + 1}+ opponents, <{nf} own numbers")):
        for f0, f1 in runs_of(allf[cond.to_numpy()], round(FPS / 3)):
            if f1 - f0 + 1 < min_frames:
                continue
            seg = tr[(tr.grp == sus_grp) & tr.frame.between(f0, f1)]
            # suspect: the track whose jersey fits its label worst in this window
            best, score = None, None
            for t in seg.track_id.unique():
                ws = [(t, w) for w in range(f0 // FPS, f1 // FPS + 1) if (t, w) in pk.index]
                if not ws:
                    continue
                po = float(pk.loc[ws, pcol].mean())
                sc = -po if sus_grp == OWN else po  # own: least own-like; opp: most
                if score is None or sc > score:
                    best, score = t, sc
            if best is None:
                continue
            inc.append(dict(kind="count", label=labels[best], f0=f0, f1=f1,
                            tracks=[int(best)], info=f"{txt}; suspect {labels[best]}"))

    # ---- team: boxes in the other team's color group (swap inside the track)
    if tr.bt.notna().any():
        # numbers whose boxes are mostly not in our color group (the goalie) are skipped
        us_share = tr[tr.grp == OWN].groupby("lab").bt.apply(lambda b: (b == "us").mean())
        field = set(us_share.index[us_share >= 0.5])
        wrong = (((tr.grp == OWN) & tr.lab.isin(field) & tr.bt.isin(["them", "ref"]))
                 | ((tr.grp == OPP) & (tr.bt == "us"))) & ~tr.bench
        for t, d in tr[wrong].groupby("track_id"):
            whole = tr[tr.track_id == t].frame
            tf0, tf1 = int(whole.min()), int(whole.max())
            for f0, f1 in runs_of(np.sort(d.frame.to_numpy()), half):
                if f1 - f0 + 1 < args.color_seconds * FPS:
                    continue
                lab = labels[t]
                if group_of(lab) != OWN:
                    # our colors on a 00 track are often only our player passing in
                    # front: needs >= 4 s and the network seeing one of our numbers there
                    # too (without --net: at least 5 s)
                    if f1 - f0 + 1 < 4 * FPS:
                        continue
                    if args.net:
                        m = ((nd.track_id == t) & nd.frame.between(f0, f1)).to_numpy()
                        own_k = [ncix[c] for c in ncls if c not in ("00", "rr")]
                        if m.sum() < 3 or np.isin(NP[m].argmax(1), own_k).mean() < 0.5:
                            continue
                    elif f1 - f0 + 1 < 5 * FPS:
                        continue
                where = ("whole track" if f0 - tf0 < FPS and tf1 - f1 < FPS
                         else f"split at {tstr(f1 + 1)}" if f0 - tf0 < FPS
                         else f"split at {tstr(f0)}" if tf1 - f1 < FPS
                         else f"{tstr(f0)}-{tstr(f1)}: split twice")
                who = "an opponent / referee" if group_of(lab) == OWN else "our player"
                inc.append(dict(kind="team", label=lab, f0=int(f0), f1=int(f1), tracks=[int(t)],
                                info=f"{'#' if group_of(lab) == OWN else ''}{lab} track in the "
                                     f"colors of {who} for {(f1 - f0 + 1) / FPS:.0f} of "
                                     f"{(tf1 - tf0 + 1) / FPS:.0f} s ({where})"))

    # ---- bench: an own track passes the bench (substitution inside one track?)
    for t, d in own.sort_values("frame").groupby("track_id"):
        y = d.y_m.rolling(half, center=True, min_periods=1).median().to_numpy()
        f = d.frame.to_numpy()
        atb = y < args.bench_pass_y
        e = np.flatnonzero(np.diff(np.r_[0, atb.astype(int), 0]))
        for a, b in zip(e[::2], e[1::2]):
            if b - a < half:
                continue
            if (y[:a] > 1).sum() < 3 * FPS or (y[b:] > 1).sum() < 3 * FPS:
                continue
            inc.append(dict(kind="bench", label=labels[t], f0=int(f[a]) - FPS,
                            f1=int(f[b - 1]) + FPS, tracks=[int(t)],
                            info=f"#{labels[t]} track passes the bench {tstr(f[a])}-"
                                 f"{tstr(f[b - 1])}: a substitution inside the track? "
                                 f"(split there if someone else comes out)"))

    # ---- with the network: drop color / count flags where it clearly sees the label
    n_net_ok = 0
    if args.net:
        keep = []
        for r in inc:
            if r["kind"] in ("color", "count"):
                t = r["tracks"][0]
                m = ((nd.track_id == t) & nd.frame.between(r["f0"], r["f1"])).to_numpy()
                lab = labels[t]
                pl = (NP[m][:, [ncix["00"], ncix["rr"]]].sum(1) if lab in ("00", "rr")
                      else NP[m, ncix[lab]] if lab in ncix else np.zeros(int(m.sum())))
                if m.sum() >= 3 and pl.mean() >= args.net_ok:
                    n_net_ok += 1
                    continue
            keep.append(r)
        inc = keep

    # ---- merge overlapping incidents that share a track
    inc.sort(key=lambda r: r["f0"])
    merged = []
    for r in inc:
        for m in merged[::-1]:
            if m["f1"] + FPS < r["f0"]:
                continue
            if set(m["tracks"]) & set(r["tracks"]):
                m["f0"], m["f1"] = min(m["f0"], r["f0"]), max(m["f1"], r["f1"])
                m["tracks"] += [t for t in r["tracks"] if t not in m["tracks"]]
                if r["kind"] not in m["kind"].split("+"):
                    m["kind"] += "+" + r["kind"]
                if r["info"] not in m["info"]:
                    m["info"] += "; " + r["info"]
                break
        else:
            merged.append(dict(r, tracks=list(r["tracks"])))

    # ---- drop what was reviewed as ok
    rpath = game.path("issues_reviewed")
    n_ok = 0
    if os.path.exists(rpath):
        rv = pd.read_csv(rpath, dtype={"label": str})
        # the latest decision counts (an issue can be revisited and fixed later)
        rv = rv.drop_duplicates(["kind", "label", "f0", "f1"], keep="last")
        rv = rv[rv.decision == "ok"]
        keep = []
        for m in merged:
            o = rv[(rv.label == m["label"]) & (rv.f0 <= m["f1"]) & (rv.f1 >= m["f0"])]
            # only an "ok" on the same checks hides it
            kinds = set(m["kind"].split("+"))
            o = o[np.array([kinds <= set(k.split("+")) for k in o.kind], dtype=bool)]
            ov = [min(m["f1"], b) - max(m["f0"], a) for a, b in zip(o.f0, o.f1)]
            if ov and max(ov) >= 0.5 * (m["f1"] - m["f0"]):
                n_ok += 1
                continue
            keep.append(m)
        merged = keep

    if args.only:
        merged = [m for m in merged if set(m["kind"].split("+")) & set(args.only)]
    df = pd.DataFrame(merged)
    if len(df) == 0:
        df = pd.DataFrame(columns=["kind", "label", "f0", "f1", "tracks", "info"])
    df["seconds"] = ((df.f1 - df.f0 + 1) / FPS).round(1)
    df["n_kinds"] = df.kind.str.count(r"\+") + 1
    df = df.sort_values(["n_kinds", "seconds"], ascending=False).reset_index(drop=True)
    df["time"] = [tstr(f) for f in df.f0]
    df["tracks"] = [" ".join(map(str, t)) for t in df.tracks]
    df.insert(0, "issue", range(1, len(df) + 1))
    df[["issue", "kind", "label", "time", "seconds", "f0", "f1", "tracks", "info"]].to_csv(
        game.out("issues"), index=False)

    kinds = pd.Series([k for ks in df.kind for k in ks.split("+")]).value_counts()
    log(f"{len(df)} issues ({len(inc)} incidents before merging"
          + (f", {n_ok} reviewed as ok" if n_ok else "")
          + (f", {n_net_ok} color / count flags dropped: the network sees the label" if args.net else "")
          + ")")
    log("  by check: " + ", ".join(f"{k} {v}" for k, v in kinds.items()))
    log(f"  own-player seconds involved: {df[df.label.map(group_of) == OWN].seconds.sum():.0f}")
    return df

