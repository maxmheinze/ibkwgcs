"""`gcs`: the Studio without the GUI. <game> = a game folder, or the name of a game folder in
this machine's game list.

    gcs doctor                              what this machine can do
    gcs games                               games on this machine
    gcs new <folder> --date ... --opponent "FBC Dragons Hobby" --short DRH --color "#1f2a5a"
    gcs add <folder>                        add an existing game folder to the list
    gcs files <game> <file> [<file> ...]    the camera's files of the game (merged in this order)
    gcs set <game> [key=value ...]          game settings (no key: show them), e.g. score=5:3
    gcs status <game>                       every step: done / stale / ready / waiting / manual
    gcs run <game> <step> [...]             run steps (--overwrite to replace checked work)
    gcs tool <game> <tool>                  run everything a tool does that can run now (e.g. overnight)
    gcs export <game> <dest>                the game folder as one zip (no videos)
    gcs export-media <game> <export> <dest> [key=value ...]
                                            a media export (gcs export-media --list: exports and options)
    gcs render-files <file> [<file> ...] --out <folder>
                                            videos from clip data files (low data mode)
    gcs import <game> <zip or folder>       only new and newer files [--dry-run] [--force <file> ...]
    gcs open <zip> <folder>                 a game this machine does not have yet
    gcs link <game> <key> [<path>]          a video / cache of the game is somewhere else
    gcs lenses [text]                       camera profiles (search)
    gcs lens-import <file>                  a Gyroflow lens profile or our own format
    gcs legacy-import <old folder> <g> <new folder>
    gcs legacy-relink <old folder> <g> <game>  link old caches an earlier import missed
    gcs model [detector|ids|ball] [<file> | --default]
                                            the networks this machine uses
    gcs train-ids <game> [<game> ...]       a new identification network from checked games
    gcs train-ball <game> [<game> ...] [--minutes M] [--fresh]
                                            a new ball detector from the games' ball labels
    gcs install-compute                     install the processing module (PyTorch, detectors)
"""
import argparse
import json
import sys
from pathlib import Path

from .core import hw, packages, runner, settings
from .core.catalog import TOOL_BY_ID
from .core.config import Config
from .core.layout import Game, create_game
from .core.steps import BY_ID, STAGES, STEPS

SYMBOL = {"done": "✓", "stale": "~", "ready": "›", "waiting": "·", "manual": "✎", "off": "-", "running": "▶"}


def find_game(cfg, name):
    p = Path(name).expanduser()
    if (p / "game.json").exists():
        return Game(p, cfg)
    hits = [g for g in cfg.games() if g.id == name]
    if len(hits) != 1:
        sys.exit(f"no game folder {name!r} ({'several' if hits else 'not in the list'}); gcs games")
    return hits[0]


def cmd_status(g):
    st = {s.step: s for s in runner.status(g)}
    for stage, title in STAGES:
        print(f"\n{title}")
        for s in STEPS:
            if s.stage != stage:
                continue
            x = st[s.id]
            extra = (f"  missing: {', '.join(x.missing)}" if x.missing else
                     f"  newer input: {', '.join(x.stale_by)}" if x.stale_by else
                     f"  {x.reason}" if x.reason else "")
            print(f"  {SYMBOL[x.status]} {s.title:<36} {x.status:<8} {s.kind:<8}{extra}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gcs", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor")
    sub.add_parser("games")
    p = sub.add_parser("new")
    p.add_argument("folder")
    p.add_argument("--date")
    p.add_argument("--opponent", default="")
    p.add_argument("--short", default="OPP")
    p.add_argument("--color", default="#8a8a8a")
    p.add_argument("--flash-id", type=int)
    p.add_argument("--camera", help="camera profile id (gcs lenses)")
    p.add_argument("--files", nargs="+", help="the camera's files, in recording order")
    p = sub.add_parser("add")
    p.add_argument("folder")
    p = sub.add_parser("files", help="the camera's files of the game (merged in this order)")
    p.add_argument("game")
    p.add_argument("files", nargs="+")
    p = sub.add_parser("set", help="game settings: key=value (dotted keys, JSON values); none: show them")
    p.add_argument("game")
    p.add_argument("pairs", nargs="*")
    for c in ("status", "tool", "run"):
        p = sub.add_parser(c)
        p.add_argument("game")
        if c == "tool":
            p.add_argument("tool", choices=[t for t, x in TOOL_BY_ID.items() if x.kind == "run"])
        if c == "run":
            p.add_argument("steps", nargs="+")
            p.add_argument("--chain", action="store_true", help="keep the machine awake, log each step (GUI)")
            p.add_argument("--replan", help="with --chain: comma list of steps to re-check after each step (GUI)")
        if c != "status":
            p.add_argument("--overwrite", action="store_true")
            p.add_argument("--camera", help="extra camera for the Extra cameras steps (alt, alt2, ...; "
                                            "default: the one chosen in the game)")
    p = sub.add_parser("export")
    p.add_argument("game")
    p.add_argument("dest")
    p = sub.add_parser("export-media")
    p.add_argument("game", nargs="?")
    p.add_argument("export", nargs="?")
    p.add_argument("dest", nargs="?")
    p.add_argument("options", nargs="*", help="key=value (JSON values: true, 0.5, [\"en\"], ...)")
    p.add_argument("--list", action="store_true")
    p = sub.add_parser("render-files", help="videos from clip data files of the low data mode")
    p.add_argument("files", nargs="+")
    p.add_argument("--out", required=True, help="folder (or one .mp4 for a single file)")
    p = sub.add_parser("import")
    p.add_argument("game")
    p.add_argument("source")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", nargs="*", default=[])
    p = sub.add_parser("open")
    p.add_argument("source")
    p.add_argument("folder")
    p = sub.add_parser("link")
    p.add_argument("game")
    p.add_argument("key")
    p.add_argument("path", nargs="?")
    p = sub.add_parser("second-camera", help="link an extra camera (the first one) for the full-game video")
    p.add_argument("game")
    p.add_argument("--video", help="its merged recording (linked, stays where it is)")
    p.add_argument("--sync", help="time mapping per piece (alt_<g>.json), copied into the game folder")
    p.add_argument("--pose", help="lens + pose per piece (altcam_<g>.json), copied into the game folder")
    p.add_argument("--use", choices=("yes", "no"), help="use it for the full-game video by default")
    p.add_argument("--grade", help="color grade: black point, gamma, saturation (e.g. 0.10,1.15,1.2)")
    p.add_argument("--files", nargs="+", help="its clips in recording order (then run the Extra cameras steps)")
    p.add_argument("--view", help="a straightened view made by the old altview.py (<date>_<g>_alt4k.mp4), linked")
    p.add_argument("--shots", choices=("yes", "no"), help="tag shots on the straightened view")
    p = sub.add_parser("report", help="quality report: where to look first")
    p.add_argument("game")
    p = sub.add_parser("lenses")
    p.add_argument("text", nargs="*")
    p = sub.add_parser("lens-import")
    p.add_argument("file")
    p = sub.add_parser("legacy-import")
    p.add_argument("old")
    p.add_argument("g")
    p.add_argument("folder")
    p = sub.add_parser("legacy-relink", help="link old caches an earlier import missed (CRO crops)")
    p.add_argument("old")
    p.add_argument("g")
    p.add_argument("game")
    p = sub.add_parser("model", help="the networks this machine uses")
    p.add_argument("name", nargs="?", choices=("detector", "ids", "ball"))
    p.add_argument("file", nargs="?")
    p.add_argument("--default", action="store_true", help="back to the file in the models folder")
    p = sub.add_parser("train-ids", help="a new identification network from checked games")
    p.add_argument("games", nargs="+")
    p.add_argument("--iters", type=int, default=3000)
    p.add_argument("--fresh", action="store_true", help="start from OSNet, not from the current team network")
    p.add_argument("--dest", help="where to save it (default: models folder, ids_<date>.pt)")
    p = sub.add_parser("train-ball", help="a new ball detector from the games' ball labels")
    p.add_argument("games", nargs="+")
    p.add_argument("--minutes", type=float, help="training time (default 20, from scratch 40)")
    p.add_argument("--fresh", action="store_true", help="from scratch, not from the current ball detector")
    p.add_argument("--dest", help="where to save it (default: models folder, ball_<date>.pt)")
    sub.add_parser("install-compute", help="install the processing module (PyTorch, Ultralytics, EasyOCR)")
    a = ap.parse_args(argv)
    cfg = Config()

    if a.cmd == "doctor":
        print(json.dumps(hw.summary(), indent=1))
    elif a.cmd == "games":
        for g in cfg.games():
            s = g.settings()
            print(f"{s['date'] or '':<11} {g.id:<24} {s['title'] or ''}  [{g.dir}]")
    elif a.cmd == "new":
        st = {"date": a.date, "flash_game_id": a.flash_id,
              "opponent": {"name": a.opponent, "short": a.short, "color": a.color}}
        if a.camera:
            st["camera"] = a.camera
        if a.files:
            st["sources"] = [str(Path(f).expanduser().resolve()) for f in a.files]
        g = create_game(a.folder, st, cfg)
        print(g.dir)
    elif a.cmd == "files":
        g = find_game(cfg, a.game)
        fs = [Path(f).expanduser().resolve() for f in a.files]
        miss = [str(f) for f in fs if not f.is_file()]
        if miss:
            sys.exit("no such file: " + ", ".join(miss))
        g.update_settings({"sources": [str(f) for f in fs]})
        print(f"{len(fs)} camera file(s); next: gcs tool {g.id} prepare_video")
    elif a.cmd == "set":
        g = find_game(cfg, a.game)
        if not a.pairs:
            print(json.dumps(g.settings(), indent=1, ensure_ascii=False, default=str))
        for kv in a.pairs:
            k, sep, v = kv.partition("=")
            if not sep:
                sys.exit(f"{kv}: use key=value")
            try:
                v = json.loads(v)
            except ValueError:
                pass                      # plain text
            ch = node = {}
            parts = k.split(".")
            for p_ in parts[:-1]:
                node[p_] = {}
                node = node[p_]
            node[parts[-1]] = v
            g.update_settings(ch)
            print(f"{k} = {json.dumps(v, ensure_ascii=False)}")
    elif a.cmd == "add":
        cfg.add_game(Game(a.folder, cfg).dir)
    elif a.cmd == "status":
        cmd_status(find_game(cfg, a.game))
    elif a.cmd == "run":
        g = find_game(cfg, a.game)
        g._alt_pin = a.camera or g.alt_active()       # #40: the job keeps its extra camera
        for sid in a.steps:
            if sid not in BY_ID:
                sys.exit(f"unknown step {sid}; steps: {', '.join(BY_ID)}")
        if a.chain:
            allowed = [s for s in (a.replan or "").split(",") if s in BY_ID]
            queue, ran = list(a.steps), []
            with hw.keep_awake():
                while queue:
                    sid = queue.pop(0)
                    print(f"== {sid}", flush=True)
                    runner.run(g, sid, overwrite=a.overwrite, log=lambda *x: print(*x, flush=True))
                    ran.append(sid)
                    if allowed:      # #24: steps that became stale / ready during the run
                        order = [s.id for s in STEPS]
                        more = [s for s in runner.plan(g, steps=allowed) if s not in queue and ran.count(s) < 2
                                and s != sid and (a.overwrite or not runner.protected(g, BY_ID[s]))]
                        if more:
                            queue = sorted(set(queue) | set(more), key=order.index)
                            print(f"-- also: {' '.join(m for m in more)}", flush=True)
            from .core import report
            print("== report\n" + report.text(report.quality(g)), flush=True)
        else:
            for sid in a.steps:
                runner.run(g, sid, overwrite=a.overwrite)
    elif a.cmd == "tool":
        g = find_game(cfg, a.game)
        g._alt_pin = a.camera or g.alt_active()
        todo = runner.plan(g, steps=TOOL_BY_ID[a.tool].steps)
        print("plan:", " ".join(todo) or "nothing to do")
        for sid, m in (("identify", "ids"), ("ball_detect", "ball")):
            if sid in todo and not cfg.model(m).exists():
                print(f"warning: no {m} network ({cfg.model(m)}): the run stops at {sid}; gcs model {m} <file>")
        done, failed = runner.run_chain(g, todo, replan=list(TOOL_BY_ID[a.tool].steps))
        print(f"done {len(done)}, failed {len(failed)}")
    elif a.cmd == "export":
        print(packages.export(find_game(cfg, a.game), a.dest))
    elif a.cmd == "export-media":
        from .core import exporter
        from .core.catalog import EXPORTS
        if a.list or not (a.game and a.export and a.dest):
            for x in EXPORTS:
                print(f"{x.id:<18} {x.title:<28} needs {', '.join(x.needs)}"
                      + (f"; first: {x.prepare}" if x.prepare else "") + f"\n{'':<18} options: {', '.join(x.options)}")
            return
        opts = {}
        for kv in a.options:
            k, _, v = kv.partition("=")
            try:
                opts[k] = json.loads(v)
            except ValueError:
                opts[k] = v
        exporter.run(find_game(cfg, a.game), a.export, a.dest, **opts)
    elif a.cmd == "render-files":
        from .core import clipfile
        bad = 0
        for i, f in enumerate(a.files):
            print(f"== file{i + 1} ({i + 1} of {len(a.files)}): {Path(f).name}")
            try:
                d = clipfile.read(f)
                g = clipfile.find_game(cfg, d)
                if g is None:
                    raise clipfile.ClipFileError(f"the game of {Path(f).name} ({(d.get('game') or {}).get('title')}) "
                                                 "is not on this computer: open its game folder first")
                out = a.out if len(a.files) == 1 and a.out.lower().endswith(".mp4") else Path(a.out) / clipfile.out_name(d)
                print(f"{clipfile.KINDS[d['kind']]} '{d.get('name')}' of {g.id}")
                out = clipfile.render(g, d, out)
                print(f"saved {out}")
            except Exception as e:      # noqa: BLE001 (one bad file must not stop the rest)
                bad += 1
                print(f"failed: {e}")
        print(f"{len(a.files) - bad} of {len(a.files)} rendered")
        if bad:
            sys.exit(1)
    elif a.cmd == "import":
        rep = packages.import_delta(find_game(cfg, a.game), a.source, force=a.force, dry_run=a.dry_run)
        for k in ("new", "newer", "forced", "same", "older", "conflict"):
            if rep[k]:
                print(f"{k:<9}{len(rep[k]):>4}  " + (", ".join(rep[k][:8]) if k != "same" else ""))
        if rep["backup"]:
            print("backup:", rep["backup"])
    elif a.cmd == "open":
        print(packages.open_new(a.source, a.folder, cfg).dir)
    elif a.cmd == "link":
        find_game(cfg, a.game).link(a.key, a.path)
    elif a.cmd == "second-camera":
        from .core import altcam
        g = find_game(cfg, a.game)
        if a.video:
            g.link("alt_video", a.video)
        if a.sync:
            altcam.put(g, "alt_sync", a.sync)
        if a.pose:
            altcam.put(g, "alt_pose", a.pose)
        if a.view:
            from .render import altview
            altview.adopt(g, a.view)
        ch = {}
        if a.files:
            ch["sources"] = [str(Path(f).resolve()) for f in a.files]
        if a.shots:
            ch["use_for_shots"] = a.shots == "yes"
        if a.use:
            ch["use"] = a.use == "yes"
        if a.grade:
            ch["grade"] = [float(v) for v in a.grade.split(",")]
        if ch:
            g.update_settings({"alt": ch})
        miss, bad = altcam.check(g)
        print("extra camera: " + ("missing " + ", ".join(miss) if miss else bad or "complete")
              + f"; used by default: {bool((g.settings().get('alt') or {}).get('use'))}")
    elif a.cmd == "model":
        from .core.config import MODEL_FILES
        if a.name and (a.file or a.default):
            if a.default:
                cfg.data.setdefault("models", {}).pop(a.name, None)
                cfg.save()
            else:
                if not Path(a.file).expanduser().is_file():
                    raise SystemExit(f"{a.file}: no such file")
                cfg.set_model(a.name, a.file)
        for n in ([a.name] if a.name else MODEL_FILES):
            p_ = cfg.model(n)
            print(f"{n:<9} {p_}  {'' if p_.exists() else '(missing' + (': downloaded on first use)' if n in ('detector', 'ball') else ')')}")
    elif a.cmd == "train-ids":
        from .ids import identify
        identify.train_games([find_game(cfg, x) for x in a.games], cfg, dest=a.dest, iters=a.iters, fresh=a.fresh)
    elif a.cmd == "train-ball":
        from .ball import train as BT
        r = BT.train(cfg, [find_game(cfg, x) for x in a.games], minutes=a.minutes, fresh=a.fresh, dest=a.dest)
        print("better than the current one on the held-out frames" if r["better"] else
              "NOT better than the current one on the held-out frames")
        print(f"to use it: gcs model ball {r['network']}")
    elif a.cmd == "install-compute":
        from .core import install
        install.compute()
    elif a.cmd == "report":
        from .core import report
        print(report.text(report.quality(find_game(cfg, a.game))))
    elif a.cmd == "lenses":
        from .video import lens
        t = " ".join(a.text).lower()
        for p in lens.profiles(cfg):
            if t in lens.label(p).lower():
                print(f"{p['source']:<9} {lens.label(p)}   [{p['id']}]")
    elif a.cmd == "lens-import":
        from .video import lens
        p = lens.import_profile(a.file, cfg)
        print("imported:", lens.label(p), f"[{p['id']}]")
    elif a.cmd == "legacy-import":
        from .core import legacy
        legacy.import_game(a.old, a.g, a.folder, cfg)
    elif a.cmd == "legacy-relink":
        from .core import legacy
        legacy.relink(a.old, a.g, find_game(cfg, a.game))


if __name__ == "__main__":
    main()
