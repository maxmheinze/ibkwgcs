"""Ball cards (port of ball_cards.py): possession (share, where each team had the ball, per half
of the rink), passes per team (possession per half, completed / attempted, failed, won / lost,
length, completion per half, connections, longest pass), pass map (each team attacking upwards,
forward >= 3 m towards the goal). Positions turned so that we attack x = 0 (GameData).
"""
import matplotlib
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

from . import card as C
from .card import S, text, width

C.MODULES.append(__import__(__name__, fromlist=["_"]))
MIN_GAIN = 3.0

TEXT = {
    "en": {"head": "BALL", "heatmap": "where the ball was", "territory": "territory",
           "lines": "territory by line", "flights": "flights & speed",
           "known": "ball position known in {p} of running play",
           "attack": "{team} attacks", "half_att": "in {team}'s attacking half",
           "half_def": "in {team}'s defending half", "third_att": "attacking third",
           "third_mid": "middle third", "third_def": "defending third",
           "period": "Period {n}", "game": "Game", "of_known": "share of the time the ball's position is known",
           "line": "Line {n}", "on": "{t} on the rink", "att_share": "ball in the attacking half",
           "air": "balls in the air", "air_sub": "higher than 25 cm", "highest": "highest ball",
           "fastest": "fastest balls", "fastest_sub": "average over the first 0.4 s", "dist": "distance the ball covered",
           "at": "{p}. period, {t}", "km": "km", "m": "m", "kmh": "km/h", "dec": "."},
    "de": {"head": "BALL", "heatmap": "Wo der Ball war", "territory": "Feldanteile",
           "lines": "Feldanteile pro Linie", "flights": "Flug & Tempo",
           "known": "Ballposition bekannt in {p} der laufenden Spielzeit",
           "attack": "Angriff {team}", "half_att": "in der Angriffshälfte {team}",
           "half_def": "in der Abwehrhälfte {team}", "third_att": "Angriffsdrittel",
           "third_mid": "Mitteldrittel", "third_def": "Abwehrdrittel",
           "period": "{n}. Drittel", "game": "Spiel", "of_known": "Anteil der Zeit mit bekannter Ballposition",
           "line": "Linie {n}", "on": "{t} am Feld", "att_share": "Ball in der Angriffshälfte",
           "air": "Bälle in der Luft", "air_sub": "höher als 25 cm", "highest": "höchster Ball",
           "fastest": "schnellste Bälle", "fastest_sub": "Schnitt über die ersten 0,4 s", "dist": "Weg des Balls",
           "at": "{p}. Halbzeit, {t}", "km": "km", "m": "m", "kmh": "km/h", "dec": ","},
}
TEXT["en"].update({
    "possession": "overview", "passes_teams": "teams", "passes_players": "players",
    "head_pos": "POSSESSION", "head_pass": "PASSES", "head_ball": "BALL",
    "had": "{team} in possession", "half_game": "Half {n}", "poss_half": "possession, half {n}", "poss_game": "possession, game", "att_half": "in {team}'s attacking half",
    "def_half": "in {team}'s defending half", "poss_note": "share of the time a player controls the ball; "
    "ball position known in {p} of running play",
    "completed": "passes completed", "rate": "pass completion", "one_touch": "one-touch passes",
    "failed": "failed passes (to opponent / out)", "lost_poss": "balls lost in possession",
    "won": "balls won", "length": "average pass length", "rate_att": "completion in the attacking half",
    "rate_def": "completion in the defending half", "connections": "most frequent connections {team}",
    "longest": "longest pass {team}: {m} m, {a} to {b}", "to": "to",
    "pass_note": "a pass attempt = the ball played away; one-touch passes count as passes",
    "cols": ["passes", "completed", "rate", "lost", "won", "received"],
    "players_note": "balls lost = failed passes to the opponent + balls taken off the player",
    "goalie": "Goalie", "rotation": "Rotation", "lost_total": "balls lost (total)",
    "t_comp": "passes completed", "t_rate": "pass completion", "t_lost": "balls lost", "t_won": "balls won",
    "t_recv": "passes received", "passes_line": "passes",
    "passes_map": "pass map", "map_count": "{n} passes completed", "map_pf": "{p} forward", "map_s_n": "passes", "map_s_f": "fwd", "map_pb": "{p} sideways / backwards",
    "map_fwd": "forward", "map_back": "sideways or backwards",
    "map_att": "attacks"})
TEXT["de"].update({
    "possession": "Überblick", "passes_teams": "Teams", "passes_players": "Spieler:innen",
    "head_pos": "BALLBESITZ", "head_pass": "PÄSSE", "head_ball": "BALL",
    "had": "{team} in Ballbesitz", "half_game": "{n}. Halbzeit", "poss_half": "Ballbesitz {n}. Halbzeit", "poss_game": "Ballbesitz gesamt", "att_half": "in der Angriffshälfte {team}",
    "def_half": "in der Abwehrhälfte {team}", "poss_note": "Anteil der Zeit, in der Spieler:innen den Ball "
    "kontrollieren; Ballposition bekannt in {p} der laufenden Spielzeit",
    "completed": "angekommene Pässe", "rate": "Passquote", "one_touch": "Direktpässe",
    "failed": "Fehlpässe (zum Gegner / ins Aus)", "lost_poss": "Ballverluste am Ball",
    "won": "Ballgewinne", "length": "durchschnittliche Passlänge", "rate_att": "Passquote in der Angriffshälfte",
    "rate_def": "Passquote in der Abwehrhälfte", "connections": "häufigste Verbindungen {team}",
    "longest": "längster Pass {team}: {m} m, {a} an {b}", "to": "an",
    "pass_note": "Passversuch = Ball weggespielt; Direktpässe zählen als Pässe",
    "cols": ["Pässe", "angekommen", "Quote", "verloren", "gewonnen", "erhalten"],
    "players_note": "Ballverluste = Fehlpässe zum Gegner + Ballverluste am Ball",
    "goalie": "Goalie", "rotation": "Rotation", "lost_total": "Ballverluste (gesamt)",
    "t_comp": "angekommene Pässe", "t_rate": "Passquote", "t_lost": "Ballverluste", "t_won": "Ballgewinne",
    "t_recv": "erhaltene Pässe", "passes_line": "Pässe",
    "passes_map": "Passkarte", "map_count": "{n} angekommene Pässe", "map_pf": "{p} nach vorne", "map_s_n": "Pässe", "map_s_f": "vor", "map_pb": "{p} quer / nach hinten",
    "map_fwd": "nach vorne", "map_back": "quer oder nach hinten",
    "map_att": "Angriff"})
# periods are halves (2 x 20 min): "Halbzeit" / "half"
TEXT["en"]["period"] = "Half {n}"
TEXT["en"]["at"] = "half {p}, {t}"
TEXT["de"]["period"] = "{n}. Halbzeit"


TEXT["en"]["lines_name"] = "Line {n}"
TEXT["de"]["lines_name"] = "Linie {n}"


def pct(x, T, digits=0):
    return f"{100 * x:.{digits}f}".replace(".", T["dec"]) + (" %" if T["dec"] == "," else "%")


def numf(x, digits, T):
    return f"{x:.{digits}f}".replace(".", T["dec"])


def full_rink(ax, x0, y0, w, alpha=0.35):
    """40 x 20 m as the camera sees it: x to the right, the back boards at the top"""
    m = w / 40.0
    P = lambda u, v: (x0 + u * m, y0 + v * m)   # noqa: E731
    st = dict(color=LIGHT, lw=1.6, alpha=alpha, zorder=6)
    ax.add_patch(FancyBboxPatch((x0, y0), w, 20 * m, boxstyle=f"round,pad=0,rounding_size={1.0 * m}",
                                fill=False, ec=LIGHT, lw=1.8, alpha=alpha + 0.15, zorder=6))
    ax.plot([x0 + 20 * m] * 2, [y0, y0 + 20 * m], ls=(0, (6, 6)), **st)
    from .card import marks
    mk = marks()
    a0, ay0, a1, ay1 = mk["area"]
    g0, gy0, g1, gy1 = mk["goal"]
    for end in (0, 1):
        def E(u, v):   # u from the end boards
            return P(u if end == 0 else 40 - u, v)
        xs = [E(a0, ay0)[0], E(a1, ay0)[0]]
        ax.plot([xs[0], xs[1], xs[1], xs[0]], [P(0, ay0)[1], P(0, ay0)[1], P(0, ay1)[1], P(0, ay1)[1]], **st)
        gx = [E(g0, 0)[0], E(g1, 0)[0]]
        ax.add_patch(Rectangle((min(gx), P(0, gy0)[1]), abs(gx[1] - gx[0]), (gy1 - gy0) * m, fc=LIGHT, ec="none",
                               alpha=alpha, zorder=6))
    return P, m


def heat(ax, x0, y0, w, d):
    from scipy.ndimage import gaussian_filter
    m = w / 40.0
    ax.add_patch(FancyBboxPatch((x0, y0), w, 20 * m, boxstyle=f"round,pad=0,rounding_size={m}",
                                fc=RINK_BG, ec="none", zorder=4))
    from .card import lg
    xs, ys = lg(d.x_m.to_numpy(), d.y_m.to_numpy())
    H, _, _ = np.histogram2d(np.clip(ys, 0, 20), np.clip(xs, 0, 40), bins=(40, 80), range=((0, 20), (0, 40)))
    H = gaussian_filter(H, 1.6)
    if H.max() > 0:
        H = np.clip(H / np.percentile(H[H > 0], 99.5), 0, 1) ** 0.8
    ax.imshow(H, extent=(x0, x0 + w, y0, y0 + 20 * m), origin="lower", cmap=HEAT, vmin=0, vmax=1,
              interpolation="bilinear", zorder=5)


def attack_arrow(ax, x, y, T, team):
    """an arrow pointing left (our attack direction) with the label"""
    ax.add_patch(Polygon([(x, y), (x + 22, y + 12), (x + 22, y - 12)], closed=True, fc=LIGHT, ec="none", zorder=7))
    ax.plot([x + 18, x + 70], [y, y], color=LIGHT, lw=5, solid_capstyle="round", zorder=7)
    text(ax, x + 84, y, T["attack"].format(team=team), 20, "SemiBold", LIGHT, va="center_baseline")


def two_bar(ax, x0, y, w, h, share, T, left_lab, right_lab, big_=False):
    """our share (light, left) vs theirs (gray, right) with the percentages"""
    ax.add_patch(FancyBboxPatch((x0, y), w * share, h, boxstyle="round,pad=0,rounding_size=8", fc=LIGHT, ec="none", zorder=5))
    ax.add_patch(FancyBboxPatch((x0 + w * share + 6, y), max(w * (1 - share) - 6, 1), h,
                                boxstyle="round,pad=0,rounding_size=8", fc=THEM, ec="none", zorder=5))
    size = 44 if big_ else 30
    text(ax, x0, y + h + 16, pct(share, T), size, "Bold", "white")
    if left_lab:
        text(ax, x0 + width(pct(share, T), size, "Bold") + 12, y + h + 16, left_lab, 20, "SemiBold", LIGHT)
    s2 = pct(1 - share, T)
    text(ax, x0 + w, y + h + 16, s2, size, "Bold", PALE, ha="right")
    if right_lab:
        text(ax, x0 + w - width(s2, size, "Bold") - 12, y + h + 16, right_lab, 20, "SemiBold", LIGHT, ha="right")


def small_rink(ax, x0, y0, w, d, title):
    heat(ax, x0, y0, w, d)
    full_rink(ax, x0, y0, w, alpha=0.3)
    text(ax, x0, y0 + w / 2 + 16, title, 20, "SemiBold", PALE)


def draw_possession(ax, D, T, team, them):
    m = possession_frames(D)
    c = m[m.team.notna()]
    own = (c.team == "own").mean()
    x0, w = 60, 960
    two_bar(ax, x0, 795, w, 44, own, T, team, them, big_=True)
    # where each team had the ball
    rw = 470
    small_rink(ax, x0, 430, rw, c[c.team == "own"], T["had"].format(team=team))
    small_rink(ax, x0 + w - rw, 430, rw, c[c.team == "opp"], T["had"].format(team=them))
    attack_arrow(ax, x0 + 4, 392, T, team)
    # the two halves of the rink (we attack x < 20)
    from .card import lg
    half = lg(c.x_m.to_numpy(), c.y_m.to_numpy())[0] < 20
    att = c[half]
    dfd = c[~half]
    two_bar(ax, x0, 250, w, 36, (att.team == "own").mean(), T, T["att_half"].format(team=team), "")
    two_bar(ax, x0, 95, w, 36, (dfd.team == "own").mean(), T, T["def_half"].format(team=team), "")


def pass_numbers(D, team):
    """per team: attempts, completed, one-touch, failed to opp / out, lost in possession, won,
    lengths, completion per half, connections, longest"""
    pas = D.events("passes")
    b = D.flight.set_index("frame")
    x_at = lambda f: b.x_m.get(f, np.nan)   # noqa: E731
    y_at = lambda f: b.y_m.get(f, np.nan)   # noqa: E731
    p = pas[pas.from_team == team].copy()
    att = p[p.launched & p.kind.isin(["pass", "one_touch_pass", "lost", "out"])].copy()
    comp = att[att.kind.isin(["pass", "one_touch_pass"])].copy()
    comp["len"] = [np.hypot(x_at(r.f_to) - x_at(r.f_from), y_at(r.f_to) - y_at(r.f_from)) for r in comp.itertuples()]
    att["x0"] = [x_at(r.f_from) for r in att.itertuples()]
    mid = D.D.L / 2
    attack = (att.x0 < mid) if team == "own" else (att.x0 >= mid)
    ok = att.kind.isin(["pass", "one_touch_pass"])
    con = comp.groupby(["from", "to"]).size().sort_values(ascending=False)
    longest = comp.loc[comp.len.idxmax()] if comp.len.notna().any() else None
    return {"att": len(att), "comp": len(comp), "one": int((comp.kind == "one_touch_pass").sum()),
            "fail_opp": int((att.kind == "lost").sum()), "fail_out": int((att.kind == "out").sum()),
            "lost_poss": int(((p.kind == "lost") & ~p.launched).sum()),
            "won": int(((pas.to_team == team) & (pas.kind == "lost")).sum()),
            "len": float(comp.len.median()) if comp.len.notna().any() else np.nan,
            "rate_att": ok[attack].mean() if attack.any() else np.nan,
            "rate_def": ok[~attack].mean() if (~attack).any() else np.nan,
            "con": con.head(3), "longest": longest}


def draw_passes_teams(ax, D, T, team, them):
    o, t = pass_numbers(D, "own"), pass_numbers(D, "opp")
    c = possession_frames(D)
    c = c[c.team.notna()]
    poss = [(p_, (c[c.period == p_].team == "own").mean()) for p_ in sorted(c.period.unique())]
    x0, w = 60, 960
    cx = x0 + w / 2
    text(ax, x0, 880, team, 30, "Bold", "white")
    text(ax, x0 + w, 880, them, 30, "Bold", PALE, ha="right")
    tot = (c.team == "own").mean()
    rows = [(T["poss_game"], pct(tot, T), pct(1 - tot, T), tot, 1 - tot)]
    rows += [(T["poss_half"].format(n=int(p_)), pct(sh_, T), pct(1 - sh_, T), sh_, 1 - sh_) for p_, sh_ in poss]
    rows += [
        (T["completed"], f"{o['comp']} / {o['att']}", f"{t['comp']} / {t['att']}", o["comp"], t["comp"]),
        (T["rate"], pct(o["comp"] / max(1, o["att"]), T), pct(t["comp"] / max(1, t["att"]), T),
         o["comp"] / max(1, o["att"]), t["comp"] / max(1, t["att"])),
        (T["failed"], f"{o['fail_opp']} / {o['fail_out']}", f"{t['fail_opp']} / {t['fail_out']}",
         o["fail_opp"] + o["fail_out"], t["fail_opp"] + t["fail_out"]),
        (T["won"], str(o["won"]), str(t["won"]), o["won"], t["won"]),
        (T["lost_total"], str(o["fail_opp"] + o["lost_poss"]), str(t["fail_opp"] + t["lost_poss"]),
         o["fail_opp"] + o["lost_poss"], t["fail_opp"] + t["lost_poss"]),
        (T["length"], f"{numf(o['len'], 1, T)} m", f"{numf(t['len'], 1, T)} m", o["len"], t["len"]),
        (T["rate_att"], pct(o["rate_att"], T), pct(t["rate_att"], T), o["rate_att"], t["rate_att"]),
        (T["rate_def"], pct(o["rate_def"], T), pct(t["rate_def"], T), o["rate_def"], t["rate_def"]),
    ]
    y = 820
    for lab, vo, vt, a_, b_ in rows:
        text(ax, cx, y, lab, 19, "SemiBold", LIGHT, ha="center")
        text(ax, x0, y - 6, vo, 30, "Bold", "white")
        text(ax, x0 + w, y - 6, vt, 30, "Bold", PALE, ha="right")
        tot = (a_ or 0) + (b_ or 0)
        if tot > 0 and np.isfinite(tot):
            sh = a_ / tot
            bw = 300
            ax.add_patch(FancyBboxPatch((cx - bw, y - 30), bw * sh * 2 * 0.999, 8, boxstyle="round,pad=0,rounding_size=3",
                                        fc=LIGHT, ec="none", alpha=0.9, zorder=5))
            ax.add_patch(FancyBboxPatch((cx - bw + bw * sh * 2 + 3, y - 30), max(bw * (1 - sh) * 2 - 3, 1), 8,
                                        boxstyle="round,pad=0,rounding_size=3", fc=THEM, ec="none", alpha=0.9, zorder=5))
        y -= 57
    # connections and longest pass (ours), with room around them
    y -= 26
    text(ax, x0, y, T["connections"].format(team=team), 19, "SemiBold", LIGHT)
    cons = "     ".join(f"#{a_} {T['to']} #{b_} ({n})" for (a_, b_), n in o["con"].items())
    text(ax, x0, y - 40, cons, 24, "Bold", "white")
    if o["longest"] is not None:
        L = o["longest"]
        text(ax, x0, y - 92, T["longest"].format(team=team, m=numf(L.len, 0, T), a=f"#{L['from']}", b=f"#{L.to}"),
             19, "Regular", LIGHT)


def vertical_rink(ax, x0, y0, w, alpha=0.3, flip=False):
    """40 x 20 m upright, w wide: the opponent's goal (x = 0) at the top, ours (x = 40) at the
    bottom, the front boards (y = 0) on the left; flip: turned by 180 degrees (our goal at the
    top); returns P(x_m, y_m) -> drawing units"""
    m = w / 20.0
    if flip:
        P = lambda u, v: (x0 + (20 - v) * m, y0 + u * m)   # noqa: E731
    else:
        P = lambda u, v: (x0 + v * m, y0 + (40 - u) * m)   # noqa: E731
    st = dict(color=LIGHT, lw=1.6, alpha=alpha, zorder=6)
    ax.add_patch(FancyBboxPatch((x0, y0), w, 40 * m, boxstyle=f"round,pad=0,rounding_size={m}",
                                fc=RINK_BG, ec="none", zorder=4))
    ax.add_patch(FancyBboxPatch((x0, y0), w, 40 * m, boxstyle=f"round,pad=0,rounding_size={m}",
                                fill=False, ec=LIGHT, lw=1.8, alpha=alpha + 0.15, zorder=6))
    ax.plot([x0, x0 + w], [y0 + 20 * m] * 2, ls=(0, (6, 6)), **st)
    from .card import marks
    mk = marks()
    a0, ya, a1, yb = mk["area"]
    q0, ga, q1, gb = mk["goal"]
    for u0, u1, g0, g1 in ((a0, a1, q0, q1), (40 - a0, 40 - a1, 40 - q0, 40 - q1)):
        (ax_, ay0), (bx_, ay1) = P(u0, ya), P(u1, yb)
        ax.plot([ax_, ax_, bx_, bx_], [ay0, ay1, ay1, ay0], **st)
        (gx, gy0), (gx1, gy1) = P(g0, ga), P(g1, gb)
        ax.add_patch(Rectangle((min(gx, gx1), min(gy0, gy1)), abs(gx1 - gx), abs(gy1 - gy0), fc=LIGHT, ec="none",
                               alpha=alpha, zorder=6))
    return P


def map_arrow(ax, p0, p1, col, lw=0.9, alpha=0.6):
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>,head_length=2.6,head_width=1.1", mutation_scale=1,
                                 shrinkA=0, shrinkB=0, lw=lw, color=col, alpha=alpha, zorder=7))


def draw_pass_map(ax, D, T, team, them):
    w, gap, top = 350, 120, 810
    x0s = ((S - 2 * w - gap) / 2, (S + gap) / 2)
    y0 = top - 2 * w
    for (who, name), x0 in zip((("own", team), ("opp", them)), x0s):
        Ps = pass_lines(D, who)
        P = vertical_rink(ax, x0, y0, w, flip=who == "opp")   # each team attacks upwards
        # forward = >= 3 m closer to the opponent's goal (we attack x = 0, they attack x = 40);
        # less (sideways) and backwards passes are one category
        gain = (Ps[:, 0] - Ps[:, 2]) if who == "own" else (Ps[:, 2] - Ps[:, 0])
        fwd = gain >= MIN_GAIN
        from .card import lg
        Pd = np.column_stack(lg(Ps[:, 0], Ps[:, 1]) + lg(Ps[:, 2], Ps[:, 3])) if len(Ps) else Ps  # drawing units
        for k in np.argsort(fwd):                      # forward passes drawn on top
            a_, b_, c_, d_ = Pd[k]
            map_arrow(ax, P(np.clip(a_, 0, 40), np.clip(b_, 0, 20)), P(np.clip(c_, 0, 40), np.clip(d_, 0, 20)),
                      FWD if fwd[k] else BACK, alpha=0.7 if fwd[k] else 0.5)
        # per half of the rink, by where the pass started: passes and forward share, outside
        # the rink (ours left of our rink, theirs right of theirs)
        sx = x0 - 66 if who == "own" else x0 + w + 66
        att = Pd[:, 0] < 20 if who == "own" else Pd[:, 0] >= 20    # started in the attacking half
        for top_half in (True, False):              # top = the attacking half
            k = att if top_half else ~att
            cy = y0 + (1.5 if top_half else 0.5) * w
            for dy, val, lab in ((52, str(int(k.sum())), T["map_s_n"]),
                                 (-38, pct(fwd[k].mean(), T) if k.any() else "–", T["map_s_f"])):
                text(ax, sx, cy + dy, val, 30, "Bold", FWD if dy < 0 else "white", ha="center")
                text(ax, sx, cy + dy - 22, lab, 13, "SemiBold", LIGHT, ha="center")
        text(ax, x0, top + 74, name, 28, "Bold", "white")
        text(ax, x0, top + 44, T["map_count"].format(n=len(Ps)), 18, "SemiBold", LIGHT)
        sf = fwd.mean() if len(Ps) else np.nan     # share forward / backwards, in the arrow colors
        a_ = T["map_pf"].format(p=pct(sf, T))
        text(ax, x0, top + 16, a_, 18, "Bold", FWD)
        text(ax, x0 + width(a_, 18, "Bold") + 22, top + 16, T["map_pb"].format(p=pct(1 - sf, T)), 18, "Bold", BACK)
    # under each rink, centered: the attack direction (upwards) with the team; below, centered:
    # the two pass colors
    ay = y0 - 40
    for name, x0 in zip((team, them), x0s):
        lab = T["attack"].format(team=name)
        tw = 30 + width(lab, 19, "Bold")
        ax0 = x0 + w / 2 - tw / 2 + 8
        ax.add_patch(Polygon([(ax0, ay + 24), (ax0 - 8, ay + 11), (ax0 + 8, ay + 11)], closed=True, fc=LIGHT,
                             ec="none", zorder=7))
        ax.plot([ax0, ax0], [ay - 4, ay + 13], color=LIGHT, lw=2.4, solid_capstyle="round", zorder=7)
        text(ax, ax0 + 22, ay, lab, 19, "Bold", LIGHT)
    items = ((FWD, T["map_fwd"]), (BACK, T["map_back"]))   # centered on the card
    lw_ = sum(60 + width(lab, 19, "Bold") for _, lab in items) + 20
    ly, lx = y0 - 78, S / 2 - lw_ / 2
    for col, lab in items:
        map_arrow(ax, (lx, ly + 7), (lx + 46, ly + 7), col, lw=2.4, alpha=1)
        text(ax, lx + 60, ly, lab, 19, "Bold", "white" if col == FWD else PALE)
        lx += 80 + width(lab, 19, "Bold")


def possession_frames(D):
    """running frames with the team in control and the ball position"""
    pos = D.events("possession")
    return D.running[["frame", "period", "x_m", "y_m"]].merge(pos[["frame", "team"]], on="frame", how="left")


def pass_lines(D, team):
    from ..publish.gamecenter import pass_lines as pl_
    L, _ = pl_(D.events("passes"), D.players[["frame", "player", "x_m", "y_m"]], D.flight, team)
    return L


def cards(D, lang):
    """yields (name, head, kind, arrow, draw(ax))"""
    if not D.has_ball():
        return
    T = TEXT[lang]
    team, them = D.us_name, D.them_name     # both full names (#31)
    yield "ball_possession", T["head_pos"], T["possession"], None, lambda ax: draw_possession(ax, D, T, team, them)
    yield "ball_passes_teams", T["head_pass"], T["passes_teams"], None, lambda ax: draw_passes_teams(ax, D, T, team, them)
    yield "ball_passes_map", T["head_pass"], T["passes_map"], None, lambda ax: draw_pass_map(ax, D, T, team, them)
