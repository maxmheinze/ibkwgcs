"""Game Center site (0.7.0): a static Game Center for any web space, without a server, login or
edit mode. Export a game into a site folder: the page (index.html, app.js; neutral design, our
team's name and color from the data) and data/<id>.json, data/<id>_summary.json, data/games.json,
data/competitions.json. Exporting more games into the same folder adds them; exporting a game
again replaces it (same Game Center id). Upload the whole folder to any web space (GitHub Pages,
Netlify, a club website); open index.html through a web server, not as a file.
"""
import json
import re
import shutil
import time
from pathlib import Path

from .gamecenter import build, gc_id, youtube_id

PAGE = Path(__file__).with_name("site")
ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def season_of(date):
    """'2026-12-19' -> '2026/27' (seasons start in August)"""
    try:
        y, m = int(date[:4]), int(date[5:7])
    except (TypeError, ValueError):
        return ""
    a = y if m >= 8 else y - 1
    return f"{a}/{str(a + 1)[2:]}"


def comp_of(data):
    """the game's competition-season from its match record: (id, name, season) or None"""
    name = (data.get("flash") or {}).get("competition")
    if not name:
        return None
    season = season_of(data.get("date") or "")
    cid = re.sub(r"[^a-z0-9]+", "_", f"{name} {season}".lower()).strip("_")[:64] or "comp"
    return cid, name, season


def _read(p, default):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write(p, obj, compact=False):
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":") if compact else None,
                              indent=None if compact else 1), encoding="utf-8")
    tmp.replace(p)


def add_game(site, up):
    """put one Game Center upload (dict with data + summary) into the site folder"""
    site = Path(site)
    dd = site / "data"
    dd.mkdir(parents=True, exist_ok=True)
    d, s = dict(up["data"]), dict(up["summary"])
    gid = d["game"]
    if not ID_RE.match(gid):
        raise ValueError(f"Game Center id {gid!r}: lowercase letters, digits, _ and - only (game settings)")
    comps = _read(dd / "competitions.json", [])
    c = comp_of(d)
    if c and not d.get("comp"):
        d["comp"] = s["comp"] = c[0]
        if not any(x["id"] == c[0] for x in comps):
            comps.append({"id": c[0], "name": c[1], "season": c[2]})
            _write(dd / "competitions.json", comps)
    elif not (dd / "competitions.json").exists():
        _write(dd / "competitions.json", comps)
    _write(dd / f"{gid}.json", d, compact=True)
    _write(dd / f"{gid}_summary.json", s, compact=True)
    games = [q for q in _read(dd / "games.json", []) if q.get("game") != gid]
    games.append({"game": gid, "title": d["title"], "date": d.get("date"), "score": d["score"],
                  "us": d.get("us"), "us_color": d.get("us_color"),
                  "them": d["them"], "them_color": d["them_color"], "youtube": d.get("youtube"),
                  "comp": d.get("comp"), "competition": (d.get("flash") or {}).get("competition"),
                  "file": f"{gid}.json", "summary": f"{gid}_summary.json",
                  "shots": [sum(e.get("type") == "shot" and e.get("team") == t for e in d.get("events", []))
                            for t in ("own", "opp")],
                  "updated": time.strftime("%Y-%m-%d %H:%M")})
    games.sort(key=lambda q: (q.get("date") or "", q["game"]))
    _write(dd / "games.json", games)
    for f in ("index.html", "app.js"):          # the page: always the one of this app version
        shutil.copyfile(PAGE / f, site / f)
    return gid, len(games)


def export(game, dest, log=print, **opts):
    yt = youtube_id(opts.get("youtube"))
    if opts.get("youtube") and not yt:
        raise ValueError(f"not a YouTube link or id: {opts['youtube']}")
    if yt and yt != game.settings().get("youtube"):
        game.update_settings({"youtube": yt})
    up = build(game, **{k: v for k, v in opts.items() if k in ("step_s", "names", "ball", "youtube")})
    if not up["data"].get("youtube"):
        log("WARNING: no YouTube video for this game: the page shows the stats, but no video "
            "(Game settings > YouTube, then export again)")
    gid, n = add_game(dest, up)
    log(f"{dest}: game {gid} added ({n} game(s) in the site). Upload the whole folder to your web space; "
        f"to look at it here: python3 -m http.server -d \"{dest}\" 8000, then http://localhost:8000")
    return Path(dest)


__all__ = ["export", "add_game", "gc_id"]
