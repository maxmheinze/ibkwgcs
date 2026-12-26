"""Share graphics export: every category in square and / or Instagram 4:5, English and / or German.

    run(game, dest, sets=None, formats=("square", "insta"), languages=("en", "de"),
        lines=None, subtitle=None, footer="", head=None, highlight=(), look=None)

sets       categories: running, shifts, heatmaps, passes (per line), ball (possession, passes per
           team, pass map), shots (teams, map, shooters, goalie), game (the game card); None = all
           that the game's data allows
lines      line cards to make, e.g. ["line1", "rotation"] (None = all)
subtitle   the game line under the head (default "<us> – <them> <score>")
footer     a line at the bottom (e.g. a hashtag); head: replaces the big word on every card
highlight  player numbers drawn with a white ring
look       "team" / "neutral" (default: the game's export look); the logo follows the look

Files: <dest>/<category>_<what>_<lang>_<format>.png (2160 x 2160 / 2160 x 2700 px).
"""
from pathlib import Path

from . import ball, card as C, game as GC, heat as HT, lines as L, shots
from .data import GameData

ALL = ["running", "shifts", "heatmaps", "passes", "ball", "shots", "heat", "heat_players", "game"]


def run(game, dest, sets=None, formats=("square", "insta"), languages=("en", "de"), lines=None,
        subtitle=None, footer="", head=None, highlight=(), look=None, log=print, **_):
    D = GameData(game)
    sets = list(sets or ALL)
    formats = list(formats or ("square", "insta"))         # nothing ticked = all
    languages = list(languages or ("en", "de"))
    palette = look or game.settings()["output"].get("palette", "team")
    C.apply_theme("neutral" if palette == "neutral" else "team", D.style.get("logo"), highlight)
    dest = Path(dest)
    sub = subtitle or D.title()
    written = []
    summary = None
    for lang in languages:
        date = C.fmt_date(D.st.get("date") or "", C.TEXT_FRAME[lang]) if D.st.get("date") else ""
        gen = []
        gen += list(L.cards(D, sets, lang, lines))
        if "ball" in sets:
            gen += list(ball.cards(D, lang))
        if "shots" in sets:
            gen += list(shots.cards(D, shots.CARDS, lang))
        if "heat" in sets or "heat_players" in sets:
            gen += list(HT.cards(D, lang, players="heat_players" in sets))
        for name, h, kind, arrow, draw in gen:
            for fmt in formats:
                c = C.Card(fmt, head or h, kind, sub, date, footer, arrow)
                draw(c.ax)
                written.append(c.save(dest / f"{name}_{lang}_{fmt}.png"))
        if "game" in sets and game.exists("shots"):
            if summary is None:
                from ..publish.gamecenter import build
                summary = build(game, ball=False)["summary"]
            for fmt in formats:
                c = C.Card(fmt, footer=footer, full=True)
                GC.draw(c, D, summary, GC.TEXT[lang], date, subtitle)
                written.append(c.save(dest / f"game_{lang}_{fmt}.png"))
    log(f"{len(written)} cards -> {dest}")
    return written
