"""Full shot table: one row per tagged shot with everything that can be derived from the
tracking, the shifts, the game clock and the Floorballflash data (port of shot_table.py; same
columns). Geometry: each shot seen from the shooter towards the goal it attacks, positions
first turned so that we defend the right goal in every period (settings.normalise_xy); the
x_m / y_m columns stay as tagged.

  dist_m, angle_deg (0 = straight in front, negative = left), goal_view_deg, across_m /
  from_end_m (half-rink coordinates of the cards), slot, score / strength / situation before the
  shot, rebounds and sequences, defenders / teammates around (tracking: approximate), our
  players on the rink and the shooter's shift so far.

Output shots/table.csv.
"""
import json
import math

import numpy as np
import pandas as pd
from matplotlib.path import Path

from ..clock.model import GameClock
from ..core.geometry import LARGE, dims
from ..core.settings import normalise_xy, play
from ..data import lineup as LU

GOAL_LINE, GOAL_W = 3.5, 1.6
SLOT = [(7.5, 2.85), (12.5, 2.85), (15.0, 11.0), (5.0, 11.0)]   # as in shot_cards.py
REBOUND_S = 3.0      # same team shot this soon before = rebound
SEQUENCE_S = 8.0     # same team shots with gaps up to this = one attack
LANE_M = 1.0         # opposing player this close to the shooter-goal line blocks the lane
PRESSURE_M = (2.0, 4.0)
PEN_S = 120


def half(team, x, y, D=LARGE):
    """(across, from the attacked end) as in shot_cards.to_half."""
    return (D.W - y, x) if team == "own" else (y, D.L - x)


def slot(D=LARGE):
    """the slot polygon in half coordinates, scaled from the large field's"""
    return [(D.GY + (u - 10.0) * D.W / 20.0, D.goal_line + (v - 3.5) * D.L / 40.0) for u, v in SLOT]


def mmss(s):
    if s is None or not np.isfinite(s):
        return ""
    return f"{int(s // 60):02d}:{int(s % 60):02d}"


def seg_dist(p, a, b):
    """Distance of points p (n, 2) to the segment a-b."""
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
    return np.hypot(*(p - (a + t[:, None] * ab)).T)


class Tracks:
    def __init__(self, players, D=LARGE):
        self.D = D
        p = players[["frame", "player", "x_m", "y_m"]].copy()
        self.p = p.sort_values(["frame", "player"]).reset_index(drop=True)
        self.f = self.p.frame.to_numpy()
        self.by = {k: d[["frame", "x_m", "y_m"]].to_numpy() for k, d in self.p.groupby("player")}

    def at(self, frame):
        i0, i1 = np.searchsorted(self.f, [frame, frame + 1])
        d = self.p.iloc[i0:i1]
        return d[(d.y_m > 0.2) & (d.y_m < self.D.W + 0.5) & (d.x_m > -0.5) & (d.x_m < self.D.L + 0.5)]

    def path(self, player, f0, f1):
        a = self.by.get(player)
        if a is None:
            return np.zeros((0, 3))
        return a[(a[:, 0] >= f0) & (a[:, 0] <= f1)]

    def motion(self, player, frame, n, goal, fps):
        """speed (m/s) over +-n frames and the speed component towards the goal."""
        a = self.path(player, frame - n, frame + n)
        if len(a) < 3 or a[-1, 0] == a[0, 0]:
            return np.nan, np.nan
        v = (a[-1, 1:] - a[0, 1:]) / (a[-1, 0] - a[0, 0]) * fps
        g = goal - a[len(a) // 2, 1:]
        return float(np.hypot(*v)), float(v @ g / max(np.hypot(*g), 1e-9))

    def distance(self, player, f0, f1, fps):
        a = self.path(player, f0, f1)
        if len(a) < 3:
            return np.nan
        xy = pd.DataFrame(a[:, 1:]).rolling(int(fps // 2) | 1, center=True, min_periods=1).mean()
        return float(np.hypot(*np.diff(xy.to_numpy(), axis=0).T).sum())


def shot_frame(s, T, fps, window=12.0):
    """Frame of the shot. Goal records sit at the clock stop; their position came from a
    tag on the shooter's box, so the frame where a tracked player (ours: the scorer)
    stood exactly there in the seconds before is the shot frame."""
    if s.get("shot_frame") is not None:
        return int(s["shot_frame"]), "stored shot frame"
    if s.get("source") != "goal" or s.get("x_m") is None:
        return s["frame"], "tag"
    f1 = s["frame"]
    f0 = f1 - int(window * fps)
    i0, i1 = np.searchsorted(T.f, [f0, f1 + 1])
    d = T.p.iloc[i0:i1]
    if s["team"] == "own":
        d = d[d.player == s.get("shooter")] if s.get("shooter") else d.iloc[:0]
    else:
        d = d[d.player.str.startswith("o")]
    if len(d):
        e = np.hypot(d.x_m - s["x_m"], d.y_m - s["y_m"]).to_numpy()
        k = int(np.argmin(e))
        if e[k] < 0.05:
            fk = int(d.frame.iloc[k])
            return fk, ("clock stop (position taken there)" if fk >= f1 - 1 else "track match")
    return f1 - int(round(2 * fps)), "clock stop - 2 s"



def game_table(game_id, shots, players, clock, st, lines=None, shifts=None, scorers=(), pens=()):
    """shots: list of tagged shot dicts; players: players table; clock: GameClock; st: settings"""
    fps = clock.fps
    sh = [dict(s) for s in shots if s.get("outcome")]
    D, PL = dims(st), play(st)
    SL = slot(D)
    T = Tracks(players, D)
    if len(T.p):        # tracks turned like the shots
        per_f = clock.display(T.p.frame.to_numpy())[1]
        T.p["x_m"], T.p["y_m"] = normalise_xy(st, T.p.x_m, T.p.y_m, per_f)
        T.by = {k: d[["frame", "x_m", "y_m"]].to_numpy() for k, d in T.p.groupby("player")}
    raw = Tracks(players, D)          # shot_frame matches the tag position in raw coordinates
    for s in sh:
        s["_f"], s["_src"] = shot_frame(s, raw, fps)
    sh.sort(key=lambda s: s["_f"])
    _, gsec = clock.game_time([s["_f"] for s in sh])
    for s, t in zip(sh, gsec):
        s["_gs"] = round(float(t), 1) if np.isfinite(t) else s.get("game_s")
    lines = lines or []
    goalies = set(LU.goalies(lines)) if lines else set()
    lname = LU.line_name(lines) if lines else {}
    lslot = LU.slot_of(lines) if lines else {}
    scorers = list(scorers)
    pens = [dict(p) for p in pens]
    goals = [s for s in sh if s["outcome"] == "goal"]
    for pe in pens:
        pe["end"] = pe["game_s"] + 60 * pe.get("minutes", 2)
        if pe.get("minutes", 2) == 2:
            for gl in goals:
                if (gl["period"] == pe["period"] and gl["team"] != pe["team"]
                        and pe["game_s"] < gl["game_s"] < pe["end"]):
                    pe["end"] = gl["game_s"]
                    break

    rows = []
    n_team, n_shooter = {}, {}
    for i, s in enumerate(sh):
        team, per = s["team"], s["period"]
        f, fsrc = s["_f"], s["_src"]
        opp = "opp" if team == "own" else "own"
        gs = s["_gs"]
        x, y = s.get("x_m"), s.get("y_m")
        r = {"game": game_id, "shot_id": i + 1, "period": per, "clock": mmss(gs), "game_s": gs,
             "time_left_s": round(clock.period_length - gs, 1) if gs is not None else None,
             "video_s": round(f / fps, 2), "frame": s["frame"], "shot_frame": f,
             "shot_frame_from": fsrc, "team": team,
             "shooter": s.get("shooter") if team == "own" else "",
             "line": lname.get(s.get("shooter"), "") if team == "own" else "",
             "position": lslot.get(s.get("shooter"), "") if team == "own" else "",
             "outcome": s["outcome"], "on_goal": s["outcome"] in ("saved", "goal"),
             "goal": s["outcome"] == "goal", "source": s.get("source", ""),
             "x_m": x, "y_m": y}
        if x is not None and y is not None:        # geometry as if we defended the right goal
            x, y = (float(v[0]) for v in normalise_xy(st, [x], [y], [per]))
        n_team[team] = n_team.get(team, 0) + 1
        r["team_shot_no"] = n_team[team]
        if team == "own" and r["shooter"]:
            n_shooter[r["shooter"]] = n_shooter.get(r["shooter"], 0) + 1
            r["shooter_shot_no"] = n_shooter[r["shooter"]]
        # assist (and scorer check) from the official goal list
        if r["goal"]:
            m = [c for c in scorers if c["team"] == team and c["period"] == per
                 and gs is not None and abs(c["game_s"] - gs) <= 15]
            if m:
                c = min(m, key=lambda c: abs(c["game_s"] - gs))
                r["assist"] = c.get("assist") or ""
                r["official_scorer"] = c.get("scorer") or ""

        # geometry
        goal = np.array([D.GX[0], D.GY]) if team == "own" else np.array([D.GX[1], D.GY])
        if x is not None and y is not None:
            u, v = half(team, x, y, D)
            dv, du = v - D.goal_line, u - D.GY
            r.update(across_m=round(u, 2), from_end_m=round(v, 2),
                     from_goal_line_m=round(dv, 2), off_centre_m=round(-du, 2),
                     dist_m=round(math.hypot(du, dv), 2),
                     angle_deg=round(math.degrees(math.atan2(-du, dv)), 1))
            r["abs_angle_deg"] = abs(r["angle_deg"])
            r["side"] = ("behind" if dv < 0 else "center" if abs(r["angle_deg"]) <= 15
                         else "left" if r["angle_deg"] < 0 else "right")
            a1 = math.atan2(D.GY - D.goal_w / 2 - u, dv)
            a2 = math.atan2(D.GY + D.goal_w / 2 - u, dv)
            r["goal_view_deg"] = round(math.degrees(abs(a2 - a1)), 1) if dv > 0 else 0.0
            r["in_slot"] = bool(Path(SL).contains_point((u, v)))
            r["dist_band"] = ("<5 m" if r["dist_m"] < 5 else "5-10 m" if r["dist_m"] < 10
                              else "10-15 m" if r["dist_m"] < 15 else "15+ m")
            r["own_half"] = (x > D.L / 2) if team == "own" else (x < D.L / 2)

        # score and game state before the shot
        before = [gl for gl in goals if gl["_f"] < f]
        gf = sum(gl["team"] == team for gl in before)
        ga = len(before) - gf
        own_s, opp_s = (gf, ga) if team == "own" else (ga, gf)
        r.update(score_before=f"{own_s}:{opp_s}", shooting_team_diff=gf - ga,
                 state=("leading" if gf > ga else "trailing" if gf < ga else "tied"))
        act = [pe for pe in pens if pe["period"] == per and gs is not None
               and pe["game_s"] <= gs < pe["end"]]
        k_own = PL["field"] - min(2, sum(pe["team"] == "own" for pe in act))
        k_opp = PL["field"] - min(2, sum(pe["team"] == "opp" for pe in act))
        mine, theirs = (k_own, k_opp) if team == "own" else (k_opp, k_own)
        r.update(strength=f"{mine}v{theirs}",
                 situation="even" if mine == theirs else "powerplay" if mine > theirs else "shorthanded")

        # clock: time since the last restart (face-off) of this period
        q = clock.periods[per - 1]
        starts = [a for a, b, t in q["running"] if a <= f]
        r["since_faceoff_s"] = round((f - max(starts)) / fps, 1) if starts else None

        # shot context
        prev = [p for p in sh[:i] if p["period"] == per]
        prev_same = [p for p in prev if p["team"] == team]
        prev_opp = [p for p in prev if p["team"] == opp]
        r["since_prev_shot_s"] = round((f - prev[-1]["_f"]) / fps, 1) if prev else None
        r["since_prev_team_shot_s"] = round((f - prev_same[-1]["_f"]) / fps, 1) if prev_same else None
        r["since_prev_opp_shot_s"] = round((f - prev_opp[-1]["_f"]) / fps, 1) if prev_opp else None
        r["rebound"] = bool(prev_same and (f - prev_same[-1]["_f"]) / fps <= REBOUND_S
                            and not (prev_opp and prev_opp[-1]["_f"] > prev_same[-1]["_f"]))
        k = 0
        last = f
        for p in reversed(prev):
            if p["team"] != team or (last - p["_f"]) / fps > SEQUENCE_S:
                break
            k, last = k + 1, p["_f"]
        r["shot_in_sequence"] = k + 1
        nxt = [p for p in sh[i + 1:] if p["period"] == per]
        if nxt:
            n0 = nxt[0]
            r["next_shot_in_s"] = round((n0["_f"] - f) / fps, 1)
            r["next_shot_team"] = "same" if n0["team"] == team else "other"
        # goal within 10 s after this shot by either team
        fut = [gl for gl in goals if 0 < gl["frame"] - s["frame"] <= 10 * fps and gl is not s]
        if fut:
            r["goal_within_10s"] = ("for" if fut[0]["team"] == team else "against")

        # tracking at the shot frame
        here = T.at(f)
        mine_p = here[here.player.str.startswith("o") == (team == "opp")]
        them_p = here[here.player.str.startswith("o") == (team == "own")]
        r["tracked_players_shooting_team"] = len(mine_p)    # goalies included
        r["tracked_players_defending_team"] = len(them_p)
        if x is not None and len(here):
            sp = np.array([x, y])
            # shooter in the tracks: our number, or the opponent box at the tag position
            if team == "own":
                sid = r["shooter"]
            else:
                d = np.hypot(mine_p.x_m - x, mine_p.y_m - y)
                sid = mine_p.player.iloc[int(np.argmin(d))] if len(d) and d.min() < 0.5 else None
            if sid:
                spd, tow = T.motion(sid, f, int(round(fps / 2)), goal, fps)
                r["shooter_speed_kmh"] = round(spd * 3.6, 1) if np.isfinite(spd) else None
                r["shooter_speed_to_goal_kmh"] = round(tow * 3.6, 1) if np.isfinite(tow) else None
            # defenders: goalie = the defending player nearest the goal (if within 3 m)
            if len(them_p):
                dp = them_p[["x_m", "y_m"]].to_numpy()
                dg = np.hypot(*(dp - goal).T)
                gi = int(np.argmin(dg))
                if team == "opp" and goalies & set(them_p.player):
                    gi = int(np.flatnonzero(them_p.player.isin(goalies).to_numpy())[0])
                if PL["goalie"] and dg[gi] < 3.0:
                    r["goalie_dist_from_goal_m"] = round(float(dg[gi]), 2)
                    gu, gv = half(team, *dp[gi], D)
                    r["goalie_off_centre_m"] = round(D.GY - gu, 2)
                    r["goalie_shooter_dist_m"] = round(float(np.hypot(*(dp[gi] - sp))), 2)
                    sk = np.delete(dp, gi, axis=0)
                else:
                    sk = dp
                if len(sk):
                    ds = np.hypot(*(sk - sp).T)
                    r["nearest_defender_m"] = round(float(ds.min()), 2)
                    r[f"defenders_within_{PRESSURE_M[0]:g}m"] = int((ds < PRESSURE_M[0]).sum())
                    r[f"defenders_within_{PRESSURE_M[1]:g}m"] = int((ds < PRESSURE_M[1]).sum())
                    lane = seg_dist(sk, sp, goal)
                    between = np.hypot(*(sk - goal).T) < np.hypot(*(sp - goal))
                    r["defenders_in_lane"] = int(((lane < LANE_M) & between).sum())
                    r["defenders_closer_to_goal"] = int(between.sum())
            if len(mine_p) > 1:
                op = mine_p[mine_p.player != (sid or "")][["x_m", "y_m"]].to_numpy()
                r["teammates_closer_to_goal"] = int((np.hypot(*(op - goal).T) < np.hypot(*(sp - goal))).sum())
                r["teammates_in_slot"] = int(sum(Path(SL).contains_point(half(team, *q, D)) for q in op))

        # our players on the rink (shifts)
        if shifts is not None:
            on = shifts[(shifts.start_frame <= f) & (shifts.end_frame > f)]
            on = on[~on.player.isin(goalies)]
            r["own_on_rink"] = " ".join(sorted(on.player, key=lambda n: int(n) if n.isdigit() else 999))
            r["own_on_rink_n"] = len(on)
            ln = [lname.get(n, "") for n in on.player]
            if ln:
                # deterministic on a tie (3 + 3): the shooter's line if it is one of them, else mixed
                # (max over a set picked a run-dependent line before)
                best = max(ln.count(x) for x in set(ln))
                tied = sorted(x for x in set(ln) if ln.count(x) == best)
                mine = lname.get(str(r.get("shooter")), None) if r.get("team") == "own" else None
                top = tied[0] if len(tied) == 1 else (mine if mine in tied else None)
                r["own_line_on_rink"] = top if top and best >= 3 else "mixed"
            if len(on):
                into = (f - on.start_frame) / fps
                r["own_mean_shift_time_s"] = round(float(into.mean()), 1)
                r["own_max_shift_time_s"] = round(float(into.max()), 1)
            if team == "own" and r["shooter"]:
                me = on[on.player == r["shooter"]]
                if len(me):
                    m = me.iloc[0]
                    r.update(shooter_shift_no=int(m["shift"]),
                             shooter_shift_time_s=round((f - m.start_frame) / fps, 1),
                             shooter_shift_length_s=m.length_s,
                             shooter_shift_share=round((f - m.start_frame) / max(m.end_frame - m.start_frame, 1), 2),
                             shooter_rest_before_s=m.rest_before_s,
                             shooter_shift_dist_so_far_m=round(T.distance(r["shooter"], m.start_frame, f, fps), 1),
                             shooter_shift_dist_m=m.distance_m)
                    earlier = shifts[(shifts.player == r["shooter"]) & (shifts.end_frame <= f)]
                    r["shooter_time_played_before_s"] = round(float(earlier.length_s.sum()), 1)
                    r["shooter_dist_before_m"] = round(float(earlier.distance_m.sum()), 1)
        rows.append(r)
    return pd.DataFrame(rows)


def run(game, log=print, **_):
    st = game.settings()
    from .load import load as load_shots
    shots = load_shots(game, log)
    flash = {}
    if game.exists("flash"):
        with open(game.path("flash"), encoding="utf-8") as fh:
            flash = json.load(fh)
    players = pd.read_csv(game.path("players"), dtype={"player": str}, usecols=["frame", "player", "x_m", "y_m"])
    lines = LU.load(game.path("lineup")) if game.exists("lineup") else None
    shifts = pd.read_csv(game.path("shifts"), dtype={"player": str}) if game.exists("shifts") else None
    df = game_table(game.id, shots, players, GameClock.of(game), st, lines, shifts,
                    flash.get("goals", []), flash.get("penalties", []))
    df.to_csv(game.out("shot_table"), index=False)
    log(f"{len(df)} shots, {df.shape[1]} columns")
    return df
