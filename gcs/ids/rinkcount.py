"""Rink count after the ID check (#23c): how many of our players carry a number on the rink in
every running second, against how many should be there (6 in 5 + goalie, 4 in 4 on 4 or 3 + goalie;
one or two fewer while we serve penalties from
setup/flash.json, a 2-minute penalty ends at the opponent's goal). Too few = a player without a
label (or not detected), too many = a number twice or a bench player counted. Stretches of 3 s and
more are listed, longest first -> labels/rink_count.json; the label issues page shows them. A gap
names the unlabeled tracks in our colors on the rink then (the page selects them) and the numbers
of the line on the rink that are missing; players far below their linemates' time are flagged."""
import numpy as np
import pandas as pd

from . import labels as LB
from ..clock.model import GameClock

MIN_RUN = 3          # s: shorter mismatches are line changes / boxes at the boards


def expected(game, clock, per, gs):
    """players we should have on the rink per sample (field players + goalie of the mode of play,
    minus own penalties)"""
    from ..core.settings import play
    pl = play(game)
    exp = np.full(len(gs), pl["on_floor"], int)
    fl = game.read_json("flash") if game.exists("flash") else {}
    goals = []
    for g in clock.goals:
        p, t = clock.game_time([clock.goal_frame(g)])
        if np.isfinite(t[0]):
            goals.append((g.get("team"), int(p[0]), float(t[0])))
    for pen in fl.get("penalties", []):
        if pen.get("team") != "own" or not pen.get("minutes") or pen["minutes"] >= 10:
            continue                       # 10-minute misconducts: the team stays complete
        t0, t1 = float(pen["game_s"]), float(pen["game_s"]) + 60 * pen["minutes"]
        if pen["minutes"] == 2:            # a powerplay goal against ends a minor
            pg = [t for tm, p, t in goals if tm == "opp" and p == pen["period"] and t0 < t <= t1]
            if pg:
                t1 = min(pg)
        exp[(per == pen["period"]) & (gs >= t0) & (gs < t1)] -= 1
    return np.maximum(exp, max(2, pl["on_floor"] - 3))


def check(game, log=print):
    clock = GameClock.of(game)
    fps = clock.fps
    labels, splits = LB.load(game.path("labels"))
    tr = pd.read_csv(game.path("tracks"), usecols=["frame", "track_id", "x_m", "y_m"])
    tr = LB.apply_splits(tr, splits)
    step = max(1, round(fps))
    tr = tr[tr.frame % step == 0]
    tr["lab"] = tr.track_id.map(labels)
    from ..core.geometry import dims
    D = dims(game)
    on = (tr.y_m >= 0.3) & (tr.y_m <= D.W + 0.5) & (tr.x_m >= -0.5) & (tr.x_m <= D.L + 0.5)      # not on the bench
    own = tr[on & tr.lab.notna() & tr.lab.astype(str).str.fullmatch(r"\d+") & (tr.lab != "00")]
    us = set()
    if game.exists("team"):          # unlabeled tracks in our colors: candidates for the gaps
        tm = pd.read_csv(game.path("team")).set_index("track_id").team
        us = set(tm.index[tm == "us"])
    free = tr[on & tr.lab.isna() & tr.track_id.isin(us)]
    lines = None
    if game.exists("lineup"):
        from ..data import lineup as LU
        lines = LU.load(game.path("lineup"))
        line_of, gk = LU.line_of(lines), set(LU.goalies(lines))
    F = np.arange(0, int(max(q["end_frame"] for q in clock.periods)), step)
    per, gs = clock.game_time(F)
    run = np.isfinite(gs)
    F, per, gs = F[run], per[run], gs[run]
    seen = own.groupby("frame").lab.nunique().reindex(F).fillna(0).astype(int).to_numpy()
    exp = expected(game, clock, per, gs)
    d = seen - exp
    runs = []
    for sign, kind in ((-1, "fewer"), (1, "more")):
        m = np.sign(d) == sign
        e = np.r_[False, m, False].astype(int)
        ch = np.flatnonzero(np.diff(e))
        for a, b in zip(ch[::2], ch[1::2]):
            if b - a >= MIN_RUN:
                r = {"kind": kind, "f0": int(F[a]), "f1": int(F[b - 1]), "seconds": int(b - a),
                     "period": int(per[a]), "game_s": round(float(gs[a]), 1),
                     "expected": int(np.median(exp[a:b])), "seen": int(np.median(seen[a:b]))}
                if kind == "fewer":
                    fr = free[free.frame.between(r["f0"], r["f1"])]
                    r["tracks"] = [int(t) for t in fr.track_id.value_counts().index[:4]]
                    if lines is not None:     # the line on the rink and who of it is missing
                        here = own[own.frame.between(r["f0"], r["f1"])].lab.astype(str)
                        ln = pd.Series([line_of[n] for n in here if n in line_of and n not in gk])
                        if len(ln):
                            k = int(ln.mode()[0])
                            want = {n for n, v in line_of.items() if v == k and n not in gk}
                            r["missing"] = sorted(want - set(here), key=lambda n: int(n) if n.isdigit() else 99)
                runs.append(r)
    runs.sort(key=lambda r: -r["seconds"])
    n = len(F)
    low = []
    if lines is not None:            # far below the linemates' time on the rink
        secs = own[own.frame.isin(F)].groupby(own.lab.astype(str)).frame.nunique()
        for k in set(line_of.values()):
            mates = [m for m, v in line_of.items() if v == k and m not in gk]
            ref = np.median([secs.get(m, 0) for m in mates]) if mates else 0
            for m in mates:
                if ref > 120 and secs.get(m, 0) < 0.6 * ref:
                    low.append({"player": m, "seconds": int(secs.get(m, 0)), "line_median": int(ref)})
    out = {"seconds": n, "ok": int((d == 0).sum()), "fewer": int((d < 0).sum()), "more": int((d > 0).sum()),
           "runs": runs[:200], "low_players": low}
    game.write_json("rink_count", out)
    log(f"rink count: {out['ok'] / max(n, 1):.0%} of the running seconds with the expected number of our players; "
        f"{out['fewer']} s too few, {out['more']} s too many; {len(runs)} stretches of {MIN_RUN} s or more "
        f"(listed in Label issues)")
    for x in low:
        log(f"  #{x['player']}: {x['seconds'] // 60}:{x['seconds'] % 60:02d} on the rink, the line's median "
            f"{x['line_median'] // 60}:{x['line_median'] % 60:02d}: tracks of them likely without a label")
    return out
