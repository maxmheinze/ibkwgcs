"""Everything the page shows, as one JSON (the dummy's data.js, now live)."""
from pathlib import Path
from .. import APP_NAME, __version__
from ..core import hw, runner
from ..core.catalog import EXPORT_GROUPS, EXPORTS, TOOL_GROUPS, TOOLS
from ..core.layout import FILES
from ..core.settings import PALETTES, TEAM
from ..core.steps import STEPS
from ..video import lens
from . import jobs

_lens_cache = {}


def lenses(cfg):
    key = str(cfg.lens_dir)
    if key not in _lens_cache:
        _lens_cache[key] = [{"id": p["id"], "label": lens.label(p), "brand": p["brand"], "source": p["source"],
                             "rms": p.get("rms")} for p in lens.profiles(cfg)]
    return _lens_cache[key]


def _dims(s):
    from ..core.geometry import dims
    return dims(s).as_dict()


def game_info(g):
    s = g.settings()
    st = {x.step: {"status": x.status, "missing": x.missing, "stale_by": x.stale_by, "reason": x.reason}
          for x in runner.status(g)}
    have = {k: g.exists(k) for k in FILES}
    extra = {}
    if have.get("team_groups"):
        try:
            extra["team_check"] = bool(g.read_json("team_groups").get("needs_check"))
        except (ValueError, OSError):
            pass
    if have.get("lineup"):                    # #12: lineup numbers the ID network does not know
        try:
            from ..ids.identify import missing_numbers, model_classes
            extra["ids_missing"] = missing_numbers(g)
            m = g.config.model("ids")
            extra["ids_none"] = not (m and Path(m).exists())      # 0.7.0: proposals from number readings only
            if have.get("pred") and m and Path(m).exists():
                extra["ids_outdated"] = Path(m).stat().st_mtime > g.path("pred").stat().st_mtime
        except Exception:      # noqa: BLE001
            pass
    try:                                      # 0.5.0: the one clip list (export dropdowns, framed formats)
        from ..core import clipset
        from ..render.reel import clip_name
        cl = clipset.load(g)[0]
        extra["single_clips"] = [clip_name(c, i) for i, c in enumerate(cl)]
        extra["reel_count"] = sum(1 for c in cl if c.get("reel", True))
        extra["clip_formats"] = {f: sum(1 for c in cl if clipset.framing(c, f)["mode"] != "auto") for f in clipset.FORMATS}
    except Exception:      # noqa: BLE001
        pass
    if have.get("lowcopy"):
        try:
            extra["lowcopy_mb"] = round(g.path("lowcopy").stat().st_size / 1e6)
        except OSError:
            pass
    try:                                      # #40: extra cameras, the active one
        from ..core.layout import CamView, extra_cameras
        cams = extra_cameras(g)
        for c in cams:
            cg = CamView(g, c["id"])
            c["ready"] = all(cg.exists(k) for k in ("alt_video", "alt_sync", "alt_pose"))
            c["sources"] = len((cg.settings().get("alt") or {}).get("sources") or [])
        extra["cameras"], extra["alt_active"] = cams, g.alt_active()
    except Exception:      # noqa: BLE001
        pass
    try:                                      # 0.7.0: the id an upload gets when the field is empty
        from ..publish.gamecenter import gc_id
        extra["gamecenter_default"] = gc_id(g) if not s.get("gamecenter_id") else None
    except Exception:      # noqa: BLE001
        pass
    if have.get("color_groups"):
        try:
            extra["color_named"] = bool(g.read_json("color_groups").get("named"))
        except (ValueError, OSError):
            pass
    return {"id": g.id, "uid": g.uid, "folder": str(g.dir), "date": s["date"], "title": s["title"],
            "score": s["score"], "opponent": s["opponent"], "camera": s["camera"], "fps": s["fps"],
            "flash_game_id": s["flash_game_id"], "youtube": s["youtube"], "ball": s["ball"], "ball_camera": s.get("ball_camera") or "main", "gamecenter_id": s.get("gamecenter_id"),
            "periods": s["periods"], "us": s["us"], "output": s["output"], "undistort": s.get("undistort"),
            "sources": s.get("sources") or [], "alt": s.get("alt"), "status": st, "have": have,
            "rink": s.get("rink"), "rink_dims": _dims(s), "mode": s.get("mode") or "5+1",
            "main_camera": s.get("main_camera") or {"place": "side", "bench": "right"}, "flash_us": s.get("flash_us"),
            "media": {k: str(g.path(k)) for k, (z, _) in FILES.items() if z != "data"},
            "size_mb": round(sum(p.stat().st_size for _, p in g.data_files()) / 1e6), **extra}


def models(cfg):
    from ..core.config import MODEL_FILES
    out = {}
    for n in MODEL_FILES:
        p = cfg.model(n)
        out[n] = {"path": str(p), "exists": p.exists(), "custom": n in (cfg.data.get("models") or {})}
    return out


def build(cfg, light=False):
    from ..core.geometry import RINK_PRESETS
    from ..core.settings import MODES
    data = {"app": APP_NAME, "version": __version__, "team": TEAM, "palettes": PALETTES,
            "rink_presets": RINK_PRESETS, "modes": {k: v["label"] for k, v in MODES.items()},
            "us": cfg.data.get("us") or {}, "media_dir": str(cfg.media_dir),
            "jobs": [j.info(lines=8) for j in sorted(jobs.JOBS.values(), key=lambda j: -j.id)][:20]}
    if not light:
        data.update({
            "tool_groups": TOOL_GROUPS, "tools": [t.__dict__ for t in TOOLS],
            "exports": [e.__dict__ for e in EXPORTS], "export_groups": EXPORT_GROUPS,
            "steps": {s.id: {"title": s.title, "kind": s.kind, "inputs": s.inputs, "outputs": s.writes,
                             "needs": s.needs, "when": s.when, "tool": s.tool} for s in STEPS},
            "files": {k: {"zone": z, "path": p} for k, (z, p) in FILES.items()},
            "lenses": lenses(cfg), "system": hw.summary(), "models": models(cfg),
            "can_install": bool(__import__("gcs.core.install", fromlist=["uv"]).uv()) or hw.compute_installed(),
            "games": [game_info(g) for g in cfg.games()], "ball_train": ball_train(cfg)})
    return data


def ball_train(cfg):
    """0.7.0, This computer > Networks: ball labels per game and the trainings so far"""
    from ..ball import train as BT
    out = {"labels": {}, "reports": [], "scratch": BT.RECOMMEND_SCRATCH, "tune": BT.RECOMMEND_TUNE}
    try:
        for g in cfg.games():
            if g.exists("ball_labels"):
                out["labels"][g.id] = BT.counts(g)
        cur = str(cfg.model("ball"))
        out["reports"] = [{k: r.get(k) for k in ("network", "made", "minutes", "fresh", "labeled_frames", "games",
                                                 "compare", "better", "exists")} | {"in_use": r.get("network") == cur}
                          for r in BT.reports(cfg)[:8]]
    except Exception:      # noqa: BLE001
        pass
    return out
