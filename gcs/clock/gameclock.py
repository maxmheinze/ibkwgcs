"""Game clock from the hall scoreboard (port of gameclock.py): running stretches and stops per
period, and (digit boards) the goals from the score changes. Which method: setup/board_area.json
(board.find_area_step, or marked by a person).

  digits  clock read every 0.2 s; a gap of more than 1 s between two ticks is a stop; score
          changes become goals on the stop they happen in (or end at most 30 s before). Our side
          of the board from the game's final score (settings "score", ours:theirs), else
          settings "board_us" ("left" / "right")
  panel   per pixel spread of the clock area over 4 s; threshold fitted so each period runs
          closest to its nominal length

A checked clock (reviewed in the stops tool) is not overwritten unless force=True.
"""
import json

import numpy as np
import pandas as pd

from ..core import ffmpeg
from . import board as B


def run(game, dest=None, force=False, min_stop=None, tick_bias=0.5, threshold=None, start_seconds=0.0, log=print,
        **_):
    out = dest or game.path("clock")
    if not force and game.exists("clock") and dest is None:
        if json.loads(game.path("clock").read_text(encoding="utf-8")).get("reviewed"):
            raise B.BoardError("the clock was checked in the stops tool: run with force to overwrite it "
                               "(the checked stops would be lost)")
    st = game.settings()
    video = str(game.path("video"))
    B.set_rate(ffmpeg.fps(video))
    periods = json.loads(game.path("periods").read_text(encoding="utf-8"))["periods"]
    area = json.loads(game.path("board_area").read_text(encoding="utf-8")) if game.exists("board_area") else None
    period_s = 60.0 * st["periods"]["minutes"]
    B.LED = (area or {}).get("led", "green")
    if area is not None and area["kind"] == "none":
        res = no_board(game, periods, period_s, log)
    elif area is None or area["kind"] == "digits":
        res = digits(game, video, periods, area, st, min_stop or 2.0, period_s, log)
    else:
        res = panel(game, video, periods, area, min_stop or 5.0, tick_bias, threshold, start_seconds,
                    period_s, log)
    warn = [f"period {k}: the clock counted {q['game_seconds'] // 60:.0f}:{q['game_seconds'] % 60:02.0f} instead of "
            f"{period_s // 60:.0f}:00" for k, q in enumerate(res["periods"], 1) if abs(q["game_seconds"] - period_s) > 15]
    if warn:                                       # #8: far off the period length -> look at it
        res["warnings"] = warn + ["please check the stops in Tools > Clock stops and goals"]
        for w in res["warnings"]:
            log("WARNING: " + w)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    log(f"saved {out}")
    return res


def no_board(game, periods, period_s, log):
    """0.7.0: no scoreboard in the picture: a first clock that runs from each period's start and stops
    by itself at the period length; the person marks the real stops in the clock tool"""
    from ..core.settings import game_fps
    from .edit import build
    fps = float(game_fps(game))
    res = build({}, [{"start_frame": q["start_frame"], "end_frame": q["end_frame"],
                      "events": [{"f": q["start_frame"], "kind": "run"}]} for q in periods], fps, False, period_s)
    res.pop("edited_by", None)
    res.update({"reader": "none", "reviewed": False,
                "warnings": ["no scoreboard in the picture: the clock runs through each period until you mark "
                             "its stops in Tools > Clock stops and goals"]})
    log("no scoreboard: the clock runs through each period; mark the stops in Tools > Clock stops and goals")
    return res


def med(v, w):
    """running median over the readable values only (odd window: whole numbers)"""
    from scipy.signal import medfilt
    out = np.full(len(v), np.nan)
    ok = np.isfinite(v)
    if ok.sum() >= w:
        out[ok] = medfilt(v[ok], w)
    return out


def digits(game, video, periods, area, st, min_stop, period_s, log):
    FPS = B.FPS
    cache = str(game.path("board"))
    r = B.read_board(video, FPS, cache=cache, box=tuple(area["box"]) if area else None,
                     probe_frames=[(q["start_frame"] + q["end_frame"]) // 2 for q in periods], log=log)
    F = r["frame"]
    C = B.counter(med(r["clock"], 3), F)
    end = F <= periods[-1]["end_frame"]
    final = [pd.Series(med(r[k], 11)[end]).dropna().iloc[-1] for k in ("score_l", "score_r")]
    us = st.get("board_us")
    if not us:
        a, b = (int(v) for v in str(st.get("score") or "").split(":")) if st.get("score") else (None, None)
        if a is None or a == b or sorted([a, b]) != sorted(final):
            raise B.BoardError(f"the final score ({st.get('score')}) does not tell our side of the board "
                               f"({final[0]:.0f}-{final[1]:.0f}): set board_us left / right in the game settings")
        us = "left" if final[0] == a else "right"
    ours = med(r["score_r"] if us == "right" else r["score_l"], 11)
    theirs = med(r["score_l"] if us == "right" else r["score_r"], 11)
    out_periods = []
    for k, q in enumerate(periods, 1):
        m = (F >= q["start_frame"]) & (F < q["end_frame"]) & np.isfinite(C)
        stops, start_s, jumps = B.clock_stops(F[m], C[m], q, min_stop, period_s)
        out_periods.append(B.rebuild({"start_frame": q["start_frame"], "end_frame": q["end_frame"],
                                      "start_seconds": round(start_s, 2), "stops": stops}, FPS))
        qq = out_periods[-1]
        log(f"period {k}: counted {qq['game_seconds'] // 60:.0f}:{qq['game_seconds'] % 60:04.1f}, "
            f"{len(qq['stops'])} stops")
        qq["types"] = [None] * len(qq["stops"])
    goals = []
    game_ = (F >= periods[0]["start_frame"]) & end
    for team, sc in (("own", ours), ("opp", theirs)):
        ok = np.flatnonzero(np.isfinite(sc) & game_)
        for i, j in zip(ok[:-1], ok[1:]):
            if sc[j] == sc[i] or sc[j] < sc[i]:
                continue
            f = F[j]
            cand = [(k, n, s_) for k, q in enumerate(out_periods) for n, s_ in enumerate(q["stops"])
                    if s_[0] <= f <= s_[1] + 30 * FPS]
            if not cand:
                k = max([i for i, q in enumerate(out_periods) if q["start_frame"] <= f] or [0])
                goals.append({"frame": int(f), "team": team, "period": k + 1, "no_stop": True})
                continue
            k, n, s_ = max(cand, key=lambda c: c[2][0])
            for _ in range(int(sc[j] - sc[i])):
                goals.append({"frame": int(s_[0]), "team": team, "period": k + 1})
            out_periods[k]["types"][n] = "our goal" if team == "own" else "their goal"
    goals.sort(key=lambda g: g["frame"])
    log(f"goals: {sum(g['team'] == 'own' for g in goals)} : {sum(g['team'] == 'opp' for g in goals)}")
    return {"fps": FPS, "reader": "digits", "board": [int(v) for v in r["box"]], "us": us, "min_stop": min_stop,
            "periods": out_periods, "goals": goals, "reviewed": False}


def panel(game, video, periods, area, min_stop, tick_bias, threshold, start_seconds, period_s, log):
    FPS, GOP = B.FPS, B.GOP
    box = tuple(area["box"])
    cache = game.path("panel")
    try:
        a = np.load(cache)
        log(f"scoreboard from {cache}")
    except OSError:
        log(f"scoreboard panel: x {box[0]} y {box[1]} w {box[2]} h {box[3]}; reading it from the video")
        a = B.read_panel(video, box)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, a)
    Gm = B.gop_means(a, tuple(area.get("clock_frac") or B.CLOCK))      # #8: a small LED board: its whole box
    sd = B.spread(Gm)
    starts = [start_seconds] + [0.0] * (len(periods) - 1)

    def score(thr):
        return max(abs(r + s0 - period_s) for (_, r), s0 in
                   zip(B.detect(Gm, sd, thr, periods, min_stop, tick_bias), starts))
    if threshold:
        thr = threshold
    else:
        gf = np.arange(len(sd)) * GOP
        inplay = np.zeros(len(sd), bool)
        for q in periods:
            inplay |= (gf >= q["start_frame"]) & (gf < q["end_frame"])
        cand = np.percentile(sd[inplay & np.isfinite(sd)], np.linspace(2, 50, 97))
        thr = float(min(cand, key=score))
    res = B.detect(Gm, sd, thr, periods, min_stop, tick_bias)
    log(f"threshold {thr:.2f}")
    for f in (0.95, 1.05):
        alt = B.detect(Gm, sd, thr * f, periods, min_stop, tick_bias)
        log(f"  check: threshold {thr * f:.2f} would give " + ", ".join(
            f"{(r + s0) // 60:.0f}:{(r + s0) % 60:04.1f}" for (_, r), s0 in zip(alt, starts)))
    out_periods = []
    for q, (stops, run_s), s0 in zip(periods, res, starts):
        out_periods.append(B.rebuild({"start_frame": q["start_frame"], "end_frame": q["end_frame"],
                                      "start_seconds": s0, "stops": stops}, FPS))
        t = out_periods[-1]["game_seconds"]
        log(f"period {len(out_periods)}: {t // 60:.0f}:{t % 60:04.1f} at the end, {len(stops)} stops")
    return {"fps": FPS, "reader": "panel", "panel": [int(v) for v in box], "threshold": thr, "min_stop": min_stop,
            "periods": out_periods}
