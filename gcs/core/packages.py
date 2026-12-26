"""Sharing a game's data: export the whole game folder (videos are never in it), and import only
what is new from someone else's copy.

    export(game, "~/Desktop")             -> ~/Desktop/<game>_<time>.zip (with a manifest)
    plan = delta(game, "their.zip")       -> what an import would do, per file
    import_delta(game, "their.zip")       -> copies new and newer files in (yours go to backup/)
    open_new(src, folder)                 -> a game this machine does not have yet, from a zip

The source can be a zip made by export() or another copy of the game folder (a folder on a
shared drive). Per file:
  new      not here yet                       -> imported
  newer    differs, theirs is newer           -> imported, yours backed up
  same     identical                          -> nothing
  older    differs, yours is newer            -> kept (import it anyway with force=[...])
  conflict differs, same time                 -> kept (force to take theirs)
Only the same game is imported (same uid in game.json), unless allowed.
"""
import datetime as dt
import getpass
import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path

from .. import __version__
from .layout import GAME_SETTINGS, Game, write_json

FORMAT = "ibkwgcs-game/1"
TOL = 2.0          # s; zip stores times to 2 s
STORED = {".gz", ".npz", ".npy", ".jpg", ".png", ".zip", ".mp4", ".avif"}


def _hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ImportRefused(RuntimeError):
    pass


def export(game, dest, who=None):
    """the whole game folder (data only; no backups) as one zip; returns its path"""
    for k in ("original", "video", "view"):     # 0.4.0: their size / fps travel along (low data mode)
        try:
            if game.exists(k):
                game.probe(k)
        except Exception:      # noqa: BLE001
            pass
    files = game.data_files()
    dest = Path(dest).expanduser()
    if dest.suffix.lower() != ".zip":
        dest.mkdir(parents=True, exist_ok=True)
        dest = dest / f"{game.id}_{dt.datetime.now():%Y%m%d-%H%M}.zip"
    manifest = {"format": FORMAT, "studio": __version__, "uid": game.uid, "folder": game.id,
                "title": game.settings().get("title"), "made_by": who or getpass.getuser(),
                "made_at": dt.datetime.now().isoformat(timespec="seconds"),
                "files": {rel: {"size": p.stat().st_size, "mtime": p.stat().st_mtime, "sha256": _hash(p)}
                          for rel, p in files}}
    tmp = dest.with_name(dest.name + ".part")
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as z:
        z.writestr("manifest.json", json.dumps(manifest, indent=1, ensure_ascii=False))
        for rel, p in files:
            z.write(p, "game/" + rel, zipfile.ZIP_STORED if p.suffix in STORED else zipfile.ZIP_DEFLATED)
    os.replace(tmp, dest)
    return dest


class Source:
    """a zip from export() or a game folder, read the same way"""

    def __init__(self, path):
        self.path = Path(path).expanduser()
        if self.path.is_dir():
            if not (self.path / GAME_SETTINGS).exists():
                raise ImportRefused(f"{self.path} is not a game folder (no game.json)")
            g = Game(self.path, config=_NoConfig())
            self.files = {rel: {"size": p.stat().st_size, "mtime": p.stat().st_mtime, "abs": p}
                          for rel, p in g.data_files()}
            self.meta = json.loads((self.path / GAME_SETTINGS).read_text(encoding="utf-8"))
            self.zip = None
        else:
            self.zip = zipfile.ZipFile(self.path)
            try:
                m = json.loads(self.zip.read("manifest.json"))
            except KeyError:
                raise ImportRefused("not a Studio export (no manifest)") from None
            if m.get("format") != FORMAT:
                raise ImportRefused(f"unknown export format {m.get('format')}")
            self.files = m["files"]
            self.meta = json.loads(self.zip.read("game/" + GAME_SETTINGS))
        for rel in self.files:
            if rel.startswith("/") or ".." in Path(rel).parts:
                raise ImportRefused(f"unsafe path: {rel}")

    @property
    def uid(self):
        return self.meta.get("uid")

    def sha(self, rel):
        f = self.files[rel]
        return f.get("sha256") or _hash(f["abs"])

    def copy_to(self, rel, dst):
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".part")
        if self.zip:
            with self.zip.open("game/" + rel) as src, open(tmp, "wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
        else:
            shutil.copyfile(self.files[rel]["abs"], tmp)
        t = self.files[rel]["mtime"]
        os.utime(tmp, (t, t))
        os.replace(tmp, dst)

    def close(self):
        if self.zip:
            self.zip.close()


class _NoConfig:
    """reading another copy of a game folder needs no machine settings"""
    def link(self, uid, key):
        return None


def delta(game, src, allow_other_game=False):
    """{rel: (status, theirs_mtime, yours_mtime)} without changing anything"""
    s = src if isinstance(src, Source) else Source(src)
    if s.uid != game.uid and not allow_other_game:
        raise ImportRefused(f"this is another game ({s.meta.get('title') or s.uid}), "
                            f"not {game.settings().get('title') or game.id}")
    out = {}
    for rel, f in s.files.items():
        local = game.dir / rel
        if not local.exists():
            out[rel] = ("new", f["mtime"], None)
            continue
        lt = local.stat().st_mtime
        if local.stat().st_size == f["size"] and abs(lt - f["mtime"]) <= TOL:
            out[rel] = ("same", f["mtime"], lt)
        elif local.stat().st_size == f["size"] and _hash(local) == s.sha(rel):
            out[rel] = ("same", f["mtime"], lt)
        elif f["mtime"] > lt + TOL:
            out[rel] = ("newer", f["mtime"], lt)
        elif lt > f["mtime"] + TOL:
            out[rel] = ("older", f["mtime"], lt)
        else:
            out[rel] = ("conflict", f["mtime"], lt)
    if s is not src:
        s.close()
    return out


def import_delta(game, src, force=(), allow_other_game=False, dry_run=False):
    """import new and newer files (+ those in `force`); returns {status: [rel...], "backup": dir}"""
    s = Source(src)
    try:
        plan = delta(game, s, allow_other_game)
        rep = {k: [] for k in ("new", "newer", "same", "older", "conflict", "forced")}
        rep["backup"] = None
        bdir = game.dir / "backup" / f"{dt.datetime.now():%Y%m%d-%H%M%S}_import"
        for rel, (st, _, _) in sorted(plan.items()):
            take = st in ("new", "newer") or (rel in force and st in ("older", "conflict"))
            rep["forced" if take and st in ("older", "conflict") else st].append(rel)
            if not take or dry_run:
                continue
            local = game.dir / rel
            if local.exists():
                b = bdir / rel
                b.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(local, b)
                rep["backup"] = str(bdir)
            if rel == GAME_SETTINGS:
                theirs = dict(s.meta)
                theirs["uid"] = game.uid         # the game keeps its identity
                write_json(local, theirs)
                t = s.files[rel]["mtime"]
                os.utime(local, (t, t))
            else:
                s.copy_to(rel, local)
        return rep
    finally:
        s.close()


def open_new(src, folder, config=None):
    """a game this machine does not have yet: unpack it into `folder` and add it to the menu"""
    folder = Path(folder).expanduser().resolve()
    if (folder / GAME_SETTINGS).exists():
        raise ImportRefused(f"{folder} is already a game folder: import into it instead")
    s = Source(src)
    try:
        for rel in s.files:
            s.copy_to(rel, folder / rel)
    finally:
        s.close()
    g = Game(folder, config)
    g.config.add_game(folder)
    return g
