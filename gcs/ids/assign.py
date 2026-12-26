"""One consistent proposal per track from the identification network's probabilities (port of
assign.py, rules verbatim): greedily from the most certain and longest track down, a number on at
most one track at a time, consecutive tracks of a number reachable, at most 7 of ours on the rink
(the mode of play's players on the floor + 1),
bench tracks apart, goalies only near our goal, then a second pass with line-mate help. Flags tracks
that look like two players (per-crop prediction or jersey color changes, a pass by the bench).
Output: assign.csv (track_id, start, end, seconds, label, p, second, p2, how, x_mean, blocked, bench,
team, switch).
"""
import json
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ..core.settings import game_fps, mirror_x
from ..data import lineup as LU
from .pseudo import period_of

DEFAULTS = dict(overlap=0.3, max_speed=9.0, slack=2.0, max_own=7, goal_x=30.0, line_bonus=0.5, line_prior=0.5,
                bench_y=1.0, bench_share=0.8, min_p=0.3, switch_seconds=2.0)


def switches(game, d, min_s, fps):
    """Tracks whose per-crop prediction (crops every 5th frame) is clearly another
    player than the track's label for >= min_s seconds in a row: {track: "a->b at f"}."""
    import json
    with open(game.path("crop_lp").with_suffix(".json")) as fh:
        classes = json.load(fh)["classes"]
    idx = pd.read_csv(game.path("crops_index"), usecols=["frame", "track_id"])
    lp = np.load(game.path("crop_lp"), mmap_mode="r")
    top = np.asarray(lp).argmax(1)
    conf = np.exp(np.asarray(lp).max(1).astype(np.float32))
    lab = d.set_index("track_id").label
    need = max(2, int(round(min_s * fps / 5)))
    out = {}
    for t, ix in idx.groupby("track_id").indices.items():
        if t not in lab.index or lab[t] == "?":
            continue
        ix = ix[np.argsort(idx.frame.to_numpy()[ix])]
        c = np.array([classes[k] for k in top[ix]])
        grp = lambda x: x if x not in ("00", "rr") else "other"  # noqa: E731
        bad = (np.vectorize(grp)(c) != grp(lab[t])) & (conf[ix] >= 0.8)
        run = 0
        fr = idx.frame.to_numpy()[ix]
        for k, b in enumerate(bad):
            run = run + 1 if b else 0
            if run >= need:
                s0 = k - run + 1
                e = k
                while e + 1 < len(bad) and bad[e + 1]:
                    e += 1
                # #18: players in time order (piece before the split -> piece after)
                if (~bad[:s0]).sum() >= (~bad[e + 1:]).sum():
                    out[t] = f"{lab[t]}->{c[k]} at {int(fr[s0])}"
                else:
                    out[t] = f"{c[k]}->{lab[t]} at {int(fr[min(e + 1, len(fr) - 1)])}"
                break
    return out


def color_switches(game, d, fps, goalies, min_s=4.0, bench_y=1.0):
    """Tracks whose jersey color (team.box_teams, 1-s median) contradicts the proposal
    for >= min_s s away from the bench (our number on opponent colors, 00 on ours: a
    swap the network may not see because it learned the swapped crops), and own
    tracks that pass the bench mid-way (a substitution inside one track):
    {track: "a->them at f" / "a: bench at f"}. Our colors on a 00 track count only
    where the per-crop prediction (work/crop_lp.npy) sees one of our numbers in at
    least half of the crops (often it is only our player passing in front)."""
    import json
    from ..track import team as T
    ownc = None
    if game.exists("crop_lp"):
        with open(game.path("crop_lp").with_suffix(".json")) as fh:
            cls = json.load(fh)["classes"]
        ci = pd.read_csv(game.path("crops_index"), usecols=["frame", "track_id"])
        top = np.load(game.path("crop_lp"), mmap_mode="r").argmax(1)
        ci["own"] = ~np.isin(np.array(cls)[top], ["00", "rr"])
        ownc = ci.groupby("track_id")
    if not game.exists("team_groups"):
        return {}
    tr = pd.read_csv(game.path("tracks"), usecols=["frame", "track_id", "y_m", "L", "a", "b"])
    lab = d.set_index("track_id").label
    tr = tr[tr.track_id.map(lab).isin([c for c in lab.unique() if c not in ("?", "rr")])]
    tr = tr.assign(bt=T.box_teams(tr, game, fps), lab=tr.track_id.map(lab)).sort_values(
        ["track_id", "frame"])
    need, half = int(round(min_s * fps)), int(round(fps / 2))
    out = {}
    for t, g in tr.groupby("track_id"):
        l = g.lab.iloc[0]
        own = l != "00"
        if l in goalies:
            continue
        f = g.frame.to_numpy()
        y = g.y_m.rolling(half, center=True, min_periods=1).median().to_numpy()
        bad = (g.bt.isin(["them", "ref"]) if own else g.bt.eq("us")).to_numpy() & (y >= bench_y)
        e = np.flatnonzero(np.diff(np.r_[0, bad.astype(int), 0]))
        for a, b in zip(e[::2], e[1::2]):
            if f[b - 1] - f[a] + 1 < need:
                continue
            if not own:
                if ownc is None or t not in ownc.groups:
                    continue
                c = ownc.get_group(t)
                c = c[c.frame.between(f[a], f[b - 1])]
                if len(c) < 3 or c.own.mean() < 0.5:
                    continue
            out[t] = f"{l}->{'them' if own else 'us'} (colors) at {int(f[a])}"
            break
        if t in out or not own:
            continue
        atb = y < 0.5
        e = np.flatnonzero(np.diff(np.r_[0, atb.astype(int), 0]))
        for a, b in zip(e[::2], e[1::2]):
            if b - a >= half and (y[:a] > 1).sum() >= 3 * fps and (y[b:] > 1).sum() >= 3 * fps:
                out[t] = f"{l}: passes the bench at {int(f[a])}"
                break
    return out



def run(game, dest=None, log=print, **options):
    args = SimpleNamespace(**{**DEFAULTS, **{k: v for k, v in options.items() if k in DEFAULTS}})
    from ..core.geometry import dims
    from ..core.settings import play
    pl, D = play(game), dims(game)
    if "max_own" not in options:          # the mode of play: players on the floor + 1 for changes
        args.max_own = pl["on_floor"] + 1
    if "goal_x" not in options:           # our end quarter (30 m on the large field)
        args.goal_x = D.L * 0.75
    args.team = game.exists("team")
    fps = game_fps(game)
    lines = LU.load(game.path("lineup"))
    goalies = set(LU.goalies(lines)) if pl["goalie"] else set()
    line_of = LU.line_of(lines)
    z = np.load(game.path("pred_probs"))
    classes = [str(c) for c in z["classes"]]
    P = pd.DataFrame(z["p"], index=z["track_id"], columns=classes)
    own_cls = [c for c in classes if c not in ("00", "rr")]

    tr = pd.read_csv(game.path("tracks"), usecols=["frame", "track_id", "x_m", "y_m"])
    tr["x_m"] = mirror_x(game.settings(), tr.x_m, period_of(game, tr.frame.to_numpy()))   # we defend x = 40
    g = tr.groupby("track_id")
    info = pd.DataFrame({"start": g.frame.min(), "end": g.frame.max(),
                         "x_mean": g.x_m.mean(),
                         "goal_share": g.x_m.apply(lambda s: (s >= args.goal_x).mean()),
                         "bench": g.y_m.apply(lambda s: (s < args.bench_y).mean())})
    first = tr.sort_values("frame").groupby("track_id").first()
    last = tr.sort_values("frame").groupby("track_id").last()
    info["x0"], info["y0"] = first.x_m, first.y_m
    info["x1"], info["y1"] = last.x_m, last.y_m
    info = info.loc[info.index.intersection(P.index)]
    P = P.loc[info.index]
    info["seconds"] = (info.end - info.start + 1) / fps
    n_frames = int(info.end.max()) + 2
    ov = int(args.overlap * fps)

    assigned = {}                    # track -> label
    blocked = {}                     # track -> why its best class was not allowed
    by_label = {c: [] for c in own_cls}   # label -> [(start, end, track)]
    own_count = np.zeros(n_frames, np.int16)

    def allowed(t, c):
        s, e = int(info.start[t]), int(info.end[t])
        if c in ("00", "rr"):
            return None
        if c in goalies and info.goal_share[t] < 0.8:
            return "goalie away from goal"
        if info.bench[t] < args.bench_share:   # bench players don't count
            full = own_count[s:e + 1] >= args.max_own   # brief excess allowed (changes)
            if full.sum() > max(fps, 0.05 * (e - s + 1)):
                return f"{args.max_own} of ours on already"
        for s2, e2, u in by_label[c]:
            if s2 <= e - ov and s + ov <= e2:      # overlap beyond the tolerance
                return f"overlaps {u}"
            # reachability: gap between the two tracks
            if e2 < s:
                dt, d = (s - e2) / fps, np.hypot(info.x0[t] - info.x1[u], info.y0[t] - info.y1[u])
            elif e < s2:
                dt, d = (s2 - e) / fps, np.hypot(info.x0[u] - info.x1[t], info.y0[u] - info.y1[t])
            else:
                continue
            if dt < 3 and d > args.max_speed * dt + args.slack:
                return f"too far from {u}"
        return None

    def take(t, c, how):
        assigned[t] = (c, how)
        if c in own_cls:
            by_label[c].append((int(info.start[t]), int(info.end[t]), t))
            if info.bench[t] < args.bench_share:
                own_count[int(info.start[t]):int(info.end[t]) + 1] += 1

    def run(probs, how, only=None):
        cand = probs.index if only is None else only
        # long, certain tracks first: they set the constraints for the short pieces
        order = sorted(cand, key=lambda t: -(probs.loc[t].max() * min(info.seconds[t], 120)))
        for t in order:
            if t in assigned:
                continue
            for c in probs.columns[np.argsort(-probs.loc[t].to_numpy())]:
                pc = probs.loc[t, c]
                if pc < args.min_p:
                    break
                why = allowed(t, c)
                if why is None:
                    take(t, c, how)
                    break
                blocked.setdefault(t, f"{c}: {why}")

    # pass 1: only confident tracks, so they set the constraints for the rest
    conf = P.max(axis=1)
    run(P, "first", only=list(P.index[conf >= 0.8]))
    # pass 2: everything left, with the line-mate bonus
    if line_of:
        Q = P.copy()
        left = [t for t in P.index if t not in assigned]
        team = (pd.read_csv(game.path("team")).set_index("track_id").team
                if args.team else pd.Series(dtype=str))
        for t in left:
            if team.get(t) in ("them", "ref"):   # colors say: not ours -> no line help
                continue
            if info.bench[t] >= args.bench_share:   # at the bench: the other lines sit there
                continue
            s, e = int(info.start[t]), int(info.end[t])
            on = set()
            for c, lst in by_label.items():
                if any(s2 <= e and s <= e2 for s2, e2, _ in lst):
                    on.add(c)
            own_p = 1 - P.loc[t, "00"] - P.loc[t, "rr"]   # looks like one of ours
            for c in own_cls:
                if c in line_of:
                    mates = sum(1 for m in on if m != c and line_of.get(m) == line_of[c])
                    size = sum(1 for m in line_of if line_of[m] == line_of[c] and m not in goalies)
                    Q.loc[t, c] *= 1 + args.line_bonus * mates
                    # missing line mate: most of c's line is on, c is not -> prior for c
                    # (also for players the network barely knows)
                    if c not in on and c not in goalies and size > 1:
                        Q.loc[t, c] += args.line_prior * own_p * (mates / (size - 1)) ** 2
            Q.loc[t] /= Q.loc[t].sum()
        run(Q, "line", only=left)
    else:
        run(P, "first")

    rows = []
    game_cls = [c for c in classes if c in set(LU.numbers(lines)) | {"00", "rr"}]      # #16
    Pg = P[game_cls].div(P[game_cls].sum(1).replace(0, 1), axis=0)
    for t in info.index:
        lab, how = assigned.get(t, ("?", "?"))
        q = Pg.loc[t].drop(lab, errors="ignore")
        nxt = q.idxmax() if len(q) else "?"
        rows.append((t, int(info.start[t]), int(info.end[t]), round(info.seconds[t], 1), lab,
                     round(float(P.loc[t, lab]) if lab != "?" else 0.0, 3),
                     nxt, round(float(q.max()) if len(q) else 0.0, 3), how,
                     round(float(info.x_mean[t]), 1)))
    d = pd.DataFrame(rows, columns=["track_id", "start", "end", "seconds", "label", "p",
                                    "second", "p2", "how", "x_mean"])
    d["blocked"] = d.track_id.map(blocked).fillna("")
    d["bench"] = d.track_id.map(info.bench).round(2)
    if args.team:
        d["team"] = d.track_id.map(pd.read_csv(game.path("team")).set_index("track_id").team).fillna("")
    d["switch"] = ""
    if game.exists("crop_lp"):   # per-crop predictions
        d["switch"] = d.track_id.map(switches(game, d, args.switch_seconds, fps)).fillna("")
        n_sw = (d.switch != "").sum()
        log(f"{n_sw} tracks look like two players (per-crop prediction changes for "
              f">= {args.switch_seconds:g} s)")
    if args.team:   # jersey colors per box / bench passes: swaps the network may miss
        cs = color_switches(game, d, fps, goalies)
        add = {t: v for t, v in cs.items() if not d.switch[d.track_id == t].iloc[0]}
        d.loc[d.track_id.isin(list(add)), "switch"] = d.track_id.map(add)
        log(f"{len(add)} more tracks flagged by jersey color / a pass by the bench")
    d.to_csv(game.out("assign") if not dest else dest, index=False)
    w = d.seconds
    own = ~d.label.isin(["00", "rr", "?"])
    log(f"{len(d)} tracks; share of track time: "
          f"ours {w[own].sum() / w.sum():.0%}, 00 {w[d.label == '00'].sum() / w.sum():.0%}, "
          f"rr {w[d.label == 'rr'].sum() / w.sum():.0%}, ? {w[d.label == '?'].sum() / w.sum():.0%}")
    per = d[own].groupby("label").seconds.sum().div(60).round(1)
    log("minutes per number:", per.to_dict())

    return d
