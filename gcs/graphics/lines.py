"""Line cards (port of share_cards.py + ball_cards.line_pass_cards): one card per line (a further
card for a second player in a slot; the Rotation row too), players placed by position on our
half of the rink:

  running   distance, m per minute played, sprints, top speed + speed histogram (clock running)
  shifts    average and longest shift, shifts, time played + shift-length histogram
  heatmaps  a small heatmap per player (clock running)
  passes    passes completed / played, rate, balls won, balls lost, passes received (no goalie)
"""
import numpy as np

from ..ball import stats as BS
from ..data import lineup as LU
from ..data.shifts import on_rink, running_stats
from . import card as C
from .card import (HEAT_H, SLOT_HEAT, SLOT_TILE, TILE_H, TILE_W, centred, draw_half_rink, mini_heat,  # noqa: F401
                   mmss, num, number, stat_tile, text)

SETS = ["running", "shifts", "heatmaps", "passes"]
TEXT = {
    "en": {"line": "LINE", "extras": "ROTATION", "running": "Running", "shifts": "Shifts", "heatmaps": "Heatmaps",
           "passes": "Passes", "attacks": "{team} attacks", "distance": "distance", "mpm": "per minute played",
           "sprints": "sprints", "top": "top speed", "avg": "average shift", "n": "shifts",
           "max": "longest shift", "toi": "time played", "t_comp": "passes completed", "t_rate": "pass completion",
           "t_lost": "balls lost", "t_won": "balls won", "t_recv": "passes received", "dec": "."},
    "de": {"line": "LINIE", "extras": "ROTATION", "running": "Laufleistung", "shifts": "Shifts",
           "heatmaps": "Heatmaps", "passes": "Pässe", "attacks": "Angriff {team}", "distance": "Distanz",
           "mpm": "pro Spielminute", "sprints": "Sprints", "top": "Höchsttempo", "avg": "Shift im Schnitt",
           "n": "Shifts", "max": "längster Shift", "toi": "Spielzeit", "t_comp": "angekommene Pässe",
           "t_rate": "Passquote", "t_lost": "Ballverluste", "t_won": "Ballgewinne", "t_recv": "erhaltene Pässe",
           "dec": ","},
}


def pct(x, T):
    return f"{100 * x:.0f}" + (" %" if T["dec"] == "," else "%")


def pass_tile(ax, x, top, num_, items):
    from matplotlib.colors import to_rgba
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x + 2, top - TILE_H - 16), TILE_W + 8, TILE_H + 22,
                                boxstyle="round,pad=0,rounding_size=22", fc=to_rgba(C.TILE_BG, 0.96),
                                ec=to_rgba(C.LIGHT, 0.18), lw=1.2, zorder=4))
    number(ax, x + 46, top - 62, num_)
    sx = x + 108
    for k, (val, lab) in enumerate(items):
        cx, cy = sx + (k % 2) * 124, top - 30 - (k // 2) * 58
        text(ax, cx, cy, val, 30, "Bold", "white", zorder=8)
        text(ax, cx, cy - 18, lab, 13, "Regular", C.LIGHT, zorder=8)


def line_list(lines):
    """[(tag, (extra, number text), {slot: player})]"""
    out = []
    for k, ln in enumerate(lines, 1):
        rows = ln.rows()
        for i, r in enumerate(rows):
            sfx = "abcdefgh"[i] if len(rows) > 1 else ""
            no = sum(not x.extra for x in lines[:k])
            out.append((("rotation" if ln.extra else f"line{no}") + sfx, (ln.extra, f"{no}{sfx}"), r))
    return out


def cards(D, sets, lang, only=None):
    """yields (name, head, kind, arrow, draw(ax)); only = tags to make (None = all lines)"""
    if not D.lines or D.shifts is None:
        return
    T = TEXT[lang]
    own = D.players[D.players.team == "own"]
    own = own[on_rink(own, D.shifts)]
    gks = set(LU.goalies(D.lines))
    run = running_stats(own, D.fps) if "running" in sets else {}
    pt = None
    if "passes" in sets and D.has_ball():
        pt = BS.player_table(D.events("controls"), D.events("touches"), D.events("passes"), D.fps).set_index("player")
    sh = D.shifts
    for tag, (extra, no), r in line_list(D.lines):
        if only and tag not in only:
            continue
        head = T["extras"] if extra else f"{T['line']} {no}"
        arrow = T["attacks"].format(team=D.us_short)
        slots = [(s, n) for s, n in r.items() if n in set(own.player)]
        if not slots:
            continue
        tile_at = centred(slots, SLOT_TILE, TILE_H + 16)
        heat_at = centred(slots, SLOT_HEAT, HEAT_H)

        def draw_running(ax, slots=slots, tile_at=tile_at):
            draw_half_rink(ax)
            for s, n in slots:
                st = run[n]
                stat_tile(ax, *tile_at[s], n,
                          [(num(st["km"], 2, T), "km", T["distance"]), (num(st["mpm"], 0, T), "m/min", T["mpm"]),
                           (f"{st['sprints']}", "", T["sprints"]), (num(st["top"], 1, T), "km/h", T["top"])],
                          (st["speeds"], np.arange(0, 30.1, 1.5), (0, 10, 20, 30), "km/h"))

        def draw_shifts(ax, slots=slots, tile_at=tile_at):
            draw_half_rink(ax)
            for s, n in slots:
                v = sh[(sh.player == n) & (sh.game_length_s > 0)].game_length_s.to_numpy()
                stat_tile(ax, *tile_at[s], n,
                          [(mmss(v.mean()), "", T["avg"]), (f"{len(v)}", "", T["n"]),
                           (mmss(v.max()), "", T["max"]), (mmss(v.sum()), "", T["toi"])],
                          None if n in gks else (v / 60, np.arange(0, 3.01, 1 / 6), (0, 1, 2, 3), "min"))

        def draw_heat(ax, slots=slots, heat_at=heat_at):
            draw_half_rink(ax, markings=False)
            for s, n in slots:
                x0, top = heat_at[s]
                mini_heat(ax, x0, top - HEAT_H, own[(own.player == n) & own.game_s.notna()])
                number(ax, x0 - 2, top - 2, n, r=36)

        for name, fn in (("running", draw_running), ("shifts", draw_shifts), ("heatmaps", draw_heat)):
            if name in sets:
                yield f"{name}_{tag}", head, T[name], arrow, fn
        if pt is not None:
            ps = [(s, n) for s, n in r.items() if n in pt.index and s != "G"]
            if ps:
                at = centred(ps, SLOT_TILE, TILE_H + 16)

                def draw_passes(ax, ps=ps, at=at):
                    draw_half_rink(ax)
                    for s, n in ps:
                        q = pt.loc[n]
                        att, comp = int(q.pass_attempts), int(q.completed)
                        pass_tile(ax, *at[s], n, [
                            (f"{comp}/{att}", T["t_comp"]), (pct(comp / att, T) if att else "–", T["t_rate"]),
                            (str(int(q.balls_won)), T["t_won"]),
                            (str(int(q.failed_to_opp + q.lost_in_possession)), T["t_lost"]),
                            (str(int(q.passes_received)), T["t_recv"])])
                yield f"ball_passes_{tag}", head, T["passes"], arrow, draw_passes
