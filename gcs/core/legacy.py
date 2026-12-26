"""Bring a game from the old flat folder (the scripts in the parent folder) into a workspace.

    gcs legacy-import ~/old/floorball ibk_drh ~/IBKW/games/2026-12-06_drh

Data files are copied into the new game folder; videos and caches (crops, thumbnails, review
clips, the scoreboard cache) stay where they are and this machine links to them, so nothing
big is duplicated and the old folder is only read. The four Floorballflash files (flash_, penalties_, scorers_, roster_)
become one setup/flash.json.
"""
import glob
import json
import os
import shutil
from pathlib import Path

from .layout import FILES, create_game, write_json, zone
from .settings import load_game, save_game


def _short(g):
    """poc_work folder name: ibk_drh -> drh, ibk_bun_1 -> bun_1"""
    return g.split("_", 1)[1] if g.startswith("ibk_") else g


def legacy_sources(old, g):
    """file key -> old path (only those that exist)"""
    o = Path(old)
    s = _short(g)
    vids = sorted(glob.glob(str(o / f"*_{g}_undistorted.mp4")))
    orig = [v for v in sorted(glob.glob(str(o / f"*_{g}.mp4"))) if "_undistorted" not in v]
    m = {
        "original": orig[0] if orig else None,
        "video": vids[0] if vids else None,
        "crop": vids[0][:-4] + "_crop.json" if vids else None,
        "rink": o / f"rink_{g}.json", "rink_precise": o / f"rink_{g}_precise.json",
        "periods": o / f"periods_{g}.json", "lineup": o / f"lineup_{g}.json",
        "detections": o / f"detections_{g}.csv.gz", "colors": o / f"colors_{g}.csv.gz",
        "tracks": o / f"tracks_{g}.csv.gz", "tracks_audit": o / f"tracks_{g}_audit.csv.gz",
        "team": o / f"team_{g}.csv", "team_groups": o / f"team_{g}_clusters.json",
        "pseudo": o / f"pseudo_{g}.csv",
        "reads": o / "poc_work" / s / "reads.csv", "crops": o / "poc_work" / s / "crops.npy",
        "crops_index": o / "poc_work" / s / "crops.csv", "thumbs": o / "poc_work" / s / "thumbs",
        "review_clips": o / "poc_work" / s / "clips", "pred": o / "poc_work" / s / "pred.csv",
        "pred_probs": o / "poc_work" / s / "pred_probs.npz",
        "assign": o / "poc_work" / s / "assign.csv",
        "review": o / f"review_{g}.json", "labels": o / f"labels_{g}.json",
        "labels_rows": o / f"labels_{g}_rows.npz", "issues": o / f"issues_{g}.csv",
        "issues_reviewed": o / f"issues_{g}_reviewed.csv",
        "labels_auto": o / f"labels_{g}_auto.json", "labels_review": o / f"labels_{g}_review.json",
        "board": o / f"board_{g}.npz", "clock": o / f"gameclock_{g}.json",
        "players": o / f"players_{g}.csv.gz", "shifts": o / "outputs" / f"shifts_{g}.csv",
        "ball_det": o / "ball_work" / f"det_{g}.csv.gz", "ball_path": o / "ball_work" / f"path_{g}.csv",
        "ball_flight": o / "ball_work" / f"flight_{g}.csv",
        "shots": o / f"shots_{g}.json", "xg": o / f"xg_{g}.csv", "momentum": o / f"momentum_{g}.csv",
        "portrait": o / f"portrait_{g}.json",
        "alt_video": next(iter(sorted(glob.glob(str(o / f"*_{g}_alt.mp4")))), None),
        "alt_sync": o / f"alt_{g}.json", "alt_pose": o / f"altcam_{g}.json",
    }
    # #13: the October CRO crops were made before the per-game poc_work folders
    for key, alt in (("crops", o / "poc_work" / f"crops_{g}.npy"), ("crops_index", o / "poc_work" / f"crops_{g}.csv")):
        if not Path(m[key]).exists():
            m[key] = alt
    return {k: Path(v) for k, v in m.items() if v and Path(v).exists()}


def relink(old, g, game, log=print):
    """link the old caches an earlier import missed (#13: CRO crops) into an imported game"""
    n = []
    for key, p in legacy_sources(old, g).items():
        if zone(key) != "data" and not game.exists(key):
            game.link(key, p)
            n.append(key)
    log(f"{game.id}: linked {', '.join(n) if n else 'nothing new'}")
    return n


def merge_flash(old, g):
    """the four Floorballflash files -> one dict (None if there is none)"""
    o = Path(old)
    rd = lambda n: json.loads((o / n).read_text(encoding="utf-8")) if (o / n).exists() else None  # noqa: E731
    flash, pen, sc, ros = (rd(f"flash_{g}.json"), rd(f"penalties_{g}.json"), rd(f"scorers_{g}.json"),
                           rd(f"roster_{g}.json"))
    if not any((flash, pen, sc, ros)):
        return None
    out = {"source": "legacy import"}
    if flash:
        out.update({k: v for k, v in flash.items() if k not in ("note", "penalties")})
        out["penalties"] = flash.get("penalties", [])
    elif pen:
        out["penalties"] = pen["penalties"]
    out["goals"] = sc["goals"] if sc else []
    out["roster"] = ros["players"] if ros else []
    if ros and "team" in ros:
        out["team"] = ros["team"]
    return out


def import_game(old, g, folder, config=None, log=print):
    """returns the new Game"""
    game = create_game(folder, config=config)
    src = legacy_sources(old, g)
    linked = []
    for key, p in src.items():
        if zone(key) != "data":
            game.link(key, p)
            linked.append(key)
            continue
        dst = game.dir / FILES[key][1].rstrip("/")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if p.is_dir():
            shutil.copytree(p, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(p, dst)
    # ball events: several files -> ball/events/<name>.csv
    evs = sorted(glob.glob(str(Path(old) / "ball_work" / f"events_{g}_*.csv")))
    if evs:
        d = game.dir / FILES["ball_events"][1]
        d.mkdir(parents=True, exist_ok=True)
        for e in evs:
            shutil.copy2(e, d / (Path(e).name[len(f"events_{g}_"):]))
    fl = merge_flash(old, g)
    if fl:
        write_json(game.path("flash"), fl)
        t = min(f.stat().st_mtime for f in (Path(old) / f"{n}_{g}.json" for n in
                                             ("flash", "penalties", "scorers", "roster")) if f.exists())
        os.utime(game.path("flash"), (t, t))     # as old as its sources: no false "stale"
    # settings from what the old Game Center export knew
    st = load_game(game.settings_file)
    web = Path(old) / "outputs" / "web" / "data" / f"{g}.json"
    if web.exists():
        w = json.loads(web.read_text(encoding="utf-8"))
        st.update({"date": w.get("date"), "title": w.get("title"), "score": w.get("score"),
                   "competition": w.get("comp"), "fps": w.get("fps"),
                   "youtube": None if w.get("youtube") in (None, "PLACEHOLDER") else w.get("youtube")})
        st["opponent"] = {"name": (w.get("flash") or {}).get("away") or w.get("them"),
                          "short": w.get("them"), "color": w.get("them_color") or "#8a8a8a"}
        st["ball"] = bool(w.get("ball"))
        if w.get("segments"):       # the time map of the full-game video on YouTube
            write_json(game.path("fullgame"), {"segments": w["segments"], "source": "legacy import"})
    if fl and fl.get("game_id"):
        st["flash_game_id"] = fl["game_id"]
    meta = Path(old) / "ball_work" / f"det_{g}_meta.json"     # October games: ball found on the second camera
    if meta.exists() and json.loads(meta.read_text(encoding="utf-8")).get("alt"):
        st["ball_camera"] = "alt"
    if src.get("clock"):
        st["fps"] = st.get("fps") or json.loads(src["clock"].read_text()).get("fps")
    if not st.get("fps") and src.get("video"):      # games without an old Game Center export
        try:
            st["fps"] = game.probe("video")["fps"]
        except Exception:                           # noqa: BLE001 (no ffprobe: leave it empty)
            pass
    from ..video.lens import VERIFIED
    st["camera"] = VERIFIED[0]["id"] if st.get("fps") == 25 else VERIFIED[1]["id"]
    if st.get("fps") == 25:
        st["bench_edge"] = 0.75     # what shifts.py ran with for the Nov 2026 games (CONTEXT.md)
    ck = game.path("clock")
    if ck.exists():                     # old clock files may lack the fps
        c = json.loads(ck.read_text(encoding="utf-8"))
        if not c.get("fps") and st.get("fps"):
            c["fps"] = st["fps"]
            t = ck.stat().st_mtime
            write_json(ck, c)
            os.utime(ck, (t, t))
    save_game(game.settings_file, st)
    from ..video.lens import get
    lens = get(st["camera"])
    write_json(game.path("lens"), {k: v for k, v in lens.items() if k != "source"})
    if src.get("video"):                # the lens profile is as old as the video made with it
        t = src["video"].stat().st_mtime - 60
        os.utime(game.path("lens"), (t, t))
    crop = game.path("crop")
    log(f"{g} -> {game.dir}: {len(src) - len(linked)} copied, linked here: {', '.join(linked)}; "
        f"{len(evs)} ball event files, flash {'yes' if fl else 'no'}")
    return game
