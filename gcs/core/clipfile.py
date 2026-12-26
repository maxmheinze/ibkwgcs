"""Low data mode (0.4.0): clips set up without the videos travel as data files.

Someone without the videos (only the game folder: a few hundred MB) sets up a highlight reel, a
single clip or a tactics clip on the full-game video streamed from YouTube, and saves it as one
small JSON file. Someone who has the videos of the same game opens that file in "Render from
files" and gets the video, exactly as if the clip had been set up on their computer.

    d = make(game, "clip", {"scoreboard": True}, index=2)   -> the file's content
    write(d, "~/Desktop/clip.json")
    d = read("clip.json"); g = find_game(cfg, d); render(g, d, "out.mp4")

0.5.0 (version 2): the clips are clips of the one clip list (core.clipset: framing per format,
slow motion, freeze frames, tactics overlays); the export options hold the format (16:9, 9:16, 1:1,
4:5). Files of 0.4.0 (version 1, kinds highlights / clip / tactics) still render.

File (JSON, one clip or one reel):
    {"format": "ibkw-gcs-render", "version": 2, "kind": "highlights" | "clip" (| "tactics": 0.4.0),
     "name": "...", "studio": "0.4.0", "made_at": "...",
     "game": {"uid", "title", "date", "opponent", "flash_game_id"},
     "spec": {"clips": [...]} (highlights) | {"clip": {...}} (clip, tactics),
     "options": {export options, as in Media export}}
Clip times are game-video seconds (the same on every copy of the game).
"""
import datetime as dt
import json
import re
from pathlib import Path

from .. import __version__

FORMAT = "ibkw-gcs-render"
KINDS = {"highlights": "Highlight reel", "clip": "Single clip", "tactics": "Tactics clip"}
EXPORT_OF = {"highlights": "highlights", "clip": "clip", "tactics": "clip"}
VERSION = 2
SKIP_OPTS = {"index", "clip"}         # which clip: in the spec, not an option


class ClipFileError(ValueError):
    pass


def make(game, kind, options=None, index=0):
    from ..render import reel
    from . import clipset
    if kind not in ("highlights", "clip"):
        raise ClipFileError(f"unknown kind {kind!r}")
    st = game.settings()
    clips = clipset.load(game)[0]
    if kind == "highlights":
        clips = [c for c in clips if c.get("reel", True)]
        if not clips:
            raise ClipFileError("no clip is in the highlight reel yet (Edit: switch on 'In the reel')")
        spec, name = {"clips": clips}, "highlight reel"
    else:
        if not 0 <= int(index) < len(clips):
            raise ClipFileError(f"there is no clip {int(index) + 1}")
        c = clips[int(index)]
        spec, name = {"clip": c}, reel.clip_name(c, int(index))
    fmt = clipset.fmt_of((options or {}).get("format"))
    if fmt != "16:9":
        name += f" {fmt}"
    return {"format": FORMAT, "version": VERSION, "kind": kind, "name": name, "studio": __version__,
            "made_at": dt.datetime.now().isoformat(timespec="seconds"),
            "game": {"uid": game.uid, "title": st.get("title"), "date": st.get("date"),
                     "opponent": (st.get("opponent") or {}).get("short"), "flash_game_id": st.get("flash_game_id")},
            "spec": spec, "options": {k: v for k, v in (options or {}).items() if k not in SKIP_OPTS}}


def write(d, path):
    p = Path(path).expanduser()
    if p.suffix.lower() != ".json":
        p = p.with_name(p.name + ".json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
    return p


def read(path):
    p = Path(path).expanduser()
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ClipFileError(f"{p.name}: not readable ({e})") from None
    if not isinstance(d, dict) or d.get("format") != FORMAT:
        raise ClipFileError(f"{p.name}: not a clip data file of the Studio")
    if d.get("kind") not in KINDS:
        raise ClipFileError(f"{p.name}: unknown kind {d.get('kind')!r} (made with a newer Studio?)")
    if int(d.get("version", 1)) > VERSION:
        raise ClipFileError(f"{p.name}: made with a newer Studio ({d.get('studio')}): update this one")
    return d


def find_game(cfg, d):
    """the game of a data file on this computer: the same uid, else the same Floorballflash game,
    else the same date and opponent"""
    gi = d.get("game") or {}
    games = cfg.games()
    for test in (lambda g, s: g.uid == gi.get("uid"),
                 lambda g, s: gi.get("flash_game_id") and s.get("flash_game_id") == gi.get("flash_game_id"),
                 lambda g, s: gi.get("date") and s.get("date") == gi.get("date")
                 and (s.get("opponent") or {}).get("short") == gi.get("opponent")):
        for g in games:
            try:
                if test(g, g.settings()):
                    return g
            except Exception:      # noqa: BLE001 (a broken game folder in the list)
                continue
    return None


def missing(game, d):
    """what this computer lacks to render it (videos, data)"""
    from .exporter import EXPORT_BY_ID
    x = EXPORT_BY_ID[EXPORT_OF[d["kind"]]]
    return [k for k in x.needs if not game.exists(k)]


def summary(d):
    """a line for the list: what it holds"""
    sp = d.get("spec") or {}
    fmt = (d.get("options") or {}).get("format") or "16:9"
    fmt = {"horizontal": "16:9", "vertical": "9:16"}.get(fmt, fmt)
    if d["kind"] == "highlights":
        cl = sp.get("clips") or []
        sec = sum(c["end"] - c["start"] for c in cl)
        return f"{fmt}, {len(cl)} clips, {sec:.0f} s real time" + (f", {sum(1 for c in cl if c.get('replay'))} replays" if cl else "")
    c = sp.get("clip") or {}
    if d["kind"] == "tactics":
        return f"{float(c.get('length', 10)):.0f} s from {_hms(c.get('start', 0))}"
    return f"{fmt}, {c.get('end', 0) - c.get('start', 0):.0f} s from {_hms(c.get('start', 0))}" + (", with replay" if c.get("replay") else "") \
        + (", tactics overlays" if c.get("overlays") else "")


def _hms(s):
    s = float(s)
    return f"{int(s // 3600)}:{int(s % 3600 // 60):02d}:{s % 60:04.1f}"


def out_name(d):
    gi = d.get("game") or {}
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", str(d.get("name") or d["kind"])).strip("-")[:40] or d["kind"]
    return f"{gi.get('date') or ''}_{gi.get('opponent') or 'game'}_{d['kind']}_{slug}.mp4".lstrip("_")


def render(game, d, dest, log=print):
    from ..render import reel, tactics
    miss = missing(game, d)
    if miss:
        raise ClipFileError(f"{game.id}: missing {', '.join(miss)} on this computer")
    dest = Path(dest).expanduser()
    if dest.suffix.lower() != ".mp4":
        dest = dest / out_name(d)
    dest.parent.mkdir(parents=True, exist_ok=True)
    opts = {k: v for k, v in (d.get("options") or {}).items() if k not in SKIP_OPTS}
    sp = d["spec"]
    if d["kind"] == "highlights":
        reel.highlights(game, dest, clips=sp["clips"], log=log, **opts)
    elif d["kind"] == "clip":
        reel.single_clip(game, dest, clip=sp["clip"], log=log, **opts)
    else:
        tactics.export(game, dest, clip_spec=sp["clip"], log=log, **opts)
    return dest
