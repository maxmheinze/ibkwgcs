"""Where everything lives. Every file of a game has a key ("tracks", "players", ...) and a zone:

  data   inside the game folder. Small to medium files: the game folder is what people share
         (export it as a whole, or import only what is new), so it never holds videos.
  media  big video files, per machine: in the machine's media folder (config.media_dir/<uid>/)
         unless linked to a file elsewhere (a downloaded video on an external drive).
  cache  big files that can be made again from the video (crops, thumbnails, review clips,
         the scoreboard cache): per machine, like media.

Media exports (videos, graphics, tables, the Game Center file) have no place here: they are
always written to a path the person chooses.
"""
import json
import os
import re
import uuid
from pathlib import Path

GAME_SETTINGS = "game.json"

# key -> (zone, path). A trailing "/" marks a folder.
FILES = {
    # media (per machine)
    "original": ("media", "original.mp4"),          # merged camera files (high resolution / frame rate)
    "video": ("media", "game.mp4"),                 # straightened and cropped: the game video
    "view": ("media", "view.mp4"),                  # 1080p viewing copy for the checking tools
    "snippets": ("media", "snippets/"),             # originals around each goal (slow motion)
    "alt_video": ("media", "alt.mp4"),              # second camera: its merged recording (fisheye)
    "alt4k": ("media", "alt4k.mp4"),
    "fullgame_video": ("media", "fullgame.mp4"),    # the rendered full-game video (linked to where it was exported)                # second camera straightened, on the game timeline
    # setup
    "lens": ("data", "setup/lens.json"),            # camera lens profile used for this game
    "crop": ("data", "setup/crop.json"),
    "media_info": ("data", "setup/media_info.json"),  # 0.4.0: size / fps of the videos, for machines without them            # black-free 16:9 window of the game video
    "rink": ("data", "setup/rink.json"),
    "rink_precise": ("data", "setup/rink_precise.json"),
    "periods": ("data", "setup/periods.json"),
    "lineup": ("data", "setup/lineup.json"),
    "flash": ("data", "setup/flash.json"),          # roster, goals + scorers, penalties, meta
    "flash_sides": ("data", "setup/flash_sides.json"),   # both team names when neither is ours (the Studio asks)
    "board_area": ("data", "setup/board_area.json"),  # scoreboard area, marked by a person if needed
    "alt_sync": ("data", "setup/alt_sync.json"),    # second camera: time mapping per recording piece
    "alt_pose": ("data", "setup/alt_pose.json"),    # second camera: lens + pose per piece
    "alt_samples": ("data", "tracking/alt_samples.csv"),  # second camera: people detected on sample frames
    "alt_check": ("data", "reports/alt_fit/"),      # second camera: fit check pictures per piece
    "altview": ("data", "setup/altview.json"),      # second camera: the straightened view (shot tagging)
    # tracking
    "detections": ("data", "tracking/detections.csv.gz"),
    "colors": ("data", "tracking/colors.csv.gz"),
    "tracks": ("data", "tracking/tracks.csv.gz"),
    "tracks_audit": ("data", "tracking/tracks_audit.csv.gz"),
    "team_groups": ("data", "tracking/team_groups.json"),
    "color_groups": ("data", "setup/color_groups.json"),     # #5: named before the overnight run
    "team": ("data", "tracking/team.csv"),
    # identification
    "reads": ("data", "ids/reads.csv"),
    "crops": ("cache", "crops.npy"),
    "crops_index": ("cache", "crops.csv"),
    "thumbs": ("cache", "thumbs/"),
    "crop_lp": ("cache", "crop_lp.npy"),            # the network's view of every crop (+ crop_lp.json: classes)
    "parts": ("cache", "parts/"),                   # resumable steps' finished pieces
    "review_clips": ("cache", "review_clips/"),
    "portrait_previews": ("cache", "portrait_previews/"),
    "clip_previews": ("cache", "clip_previews/"),   # 0.5.0: the clip editor's extra-camera pictures
    "lowcopy_play": ("cache", "low_play.mp4"),      # 0.5.0: the low copy's strip as H.264 (browsers)
    "lowcopy_still_jpg": ("cache", "low_still.jpg"),   # the vertical framing editor's goal clips
    "pseudo": ("data", "ids/pseudo.csv"),
    "pred": ("data", "ids/pred.csv"),
    "pred_probs": ("data", "ids/pred_probs.npz"),
    "assign": ("data", "ids/assign.csv"),
    "review": ("data", "ids/review.json"),
    "labels": ("data", "labels/labels.json"),
    "labels_rows": ("data", "labels/labels_rows.npz"),
    "labels_auto": ("data", "labels/labels_auto.json"),       # proposals taken without a person's check
    "labels_review": ("data", "labels/labels_review.json"),   # splits / ids made from the ID check
    "issues": ("data", "labels/issues.csv"),
    "issues_reviewed": ("data", "labels/issues_reviewed.csv"),
    "rink_count": ("data", "labels/rink_count.json"),   # own players on the rink vs expected (#23c)
    # clock
    "board": ("cache", "board.npz"),
    "panel": ("cache", "panel.npy"),                # the small-board method's panel images
    "clock": ("data", "clock/gameclock.json"),
    # game data
    "players": ("data", "data/players.csv.gz"),
    "shifts": ("data", "data/shifts.csv"),
    "shift_players": ("data", "data/shift_players.csv"),
    # ball
    "ball_det": ("data", "ball/det.csv.gz"),
    "ball_labels": ("data", "ball/labels.json"),     # 0.7.0: ball labels for training the detector
    "ball_path": ("data", "ball/path.csv"),
    "ball_flight": ("data", "ball/flight.csv"),
    "ball_flight_events": ("data", "ball/flight_events.csv"),
    "ball_events": ("data", "ball/events/"),
    "ball_players": ("data", "ball/players.csv"),
    "ball_lines": ("data", "ball/lines.csv"),
    "ball_teams": ("data", "ball/teams.csv"),
    # shots
    "shots": ("data", "shots/shots.json"),
    "xg": ("data", "shots/xg.csv"),
    "shot_players": ("data", "shots/players.csv"),
    "shot_table": ("data", "shots/table.csv"),
    "momentum": ("data", "shots/momentum.csv"),
    # what people set up for media exports (the exports themselves go elsewhere)
    "reel": ("data", "edit/reel.json"),             # horizontal highlight reel: clips, starts, slow motion
    "portrait": ("data", "edit/portrait.json"),     # vertical highlight video: clips + framing
    "clip_list": ("data", "edit/clips.json"),
    "grade": ("data", "edit/grade.json"),
    "tactics": ("data", "edit/tactics.json"),
    "sync": ("data", "edit/sync.json"),             # original vs game video offsets (#39)       # tactics clips people set up (#38)           # color correction of the camera picture in video exports (#26)
    "fullgame": ("data", "edit/fullgame.json"),     # what the full-game video holds: segments (video s -> game video s)       # single clips people set up
    # reports: quality report, log, check markers
    "reports": ("data", "reports/"),
    # 0.5.0: the low copy (low data mode; travels with the game folder) and the one clip list
    "lowcopy": ("data", "low/strip.mp4"),
    "lowcopy_geom": ("data", "low/lowcopy.json"),
    "clipset": ("data", "edit/clipset.json"),
}
ZONES = ("data", "media", "cache")
NOT_SHARED = ("backup",)     # folders in a game folder that never leave the machine

GAME_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


# #40: several extra cameras. The first keeps these files; camera "alt2", "alt3", ... has its own
# (alt2.mp4, setup/alt2_sync.json, ...). Plain keys follow the game's active extra camera (setting
# "alt_active", chosen in the Second camera group), so the setup steps and tools work on any of them;
# a key "alt_sync@alt2" (or CamView(game, "alt2")) always means that camera.
ALT_KEYS = ("alt_video", "alt4k", "alt_sync", "alt_pose", "alt_samples", "alt_check", "altview")


def cam_rel(rel, cam):
    """the file of extra camera `cam` for the first camera's relative path"""
    if cam in (None, "alt"):
        return rel
    d, _, name = rel.rpartition("/")
    rest = name[3:]                      # alt.mp4 -> alt2.mp4, alt_sync -> alt2_sync, alt4k -> alt2_4k
    name = cam + (rest if rest[:1] in "._" else "_" + rest)
    return f"{d}/{name}" if d else name


def base_key(key):
    return key.split("@", 1)[0]


def zone(key):
    return FILES[base_key(key)][0]


def is_dir(key):
    return FILES[base_key(key)][1].endswith("/")


class Game:
    """One game folder. g.path("tracks") -> absolute path of that file on this machine."""

    def __init__(self, folder, config=None):
        from .config import Config
        self.dir = Path(folder).expanduser().resolve()
        self.config = config if config is not None else Config()

    # -- identity
    @property
    def settings_file(self):
        return self.dir / GAME_SETTINGS

    def _raw(self):
        f = self.settings_file
        t = f.stat().st_mtime if f.exists() else None
        if getattr(self, "_rcache", (None, None))[0] != t:
            try:
                raw = json.loads(f.read_text(encoding="utf-8")) if t else {}
            except (ValueError, OSError):
                raw = {}
            self._rcache = (t, raw)
        return self._rcache[1]

    @property
    def uid(self):
        """stable id of the game (in game.json): the same game on every machine, whatever its
        folder is called there"""
        u = self._raw().get("uid")
        if not u:
            raise ValueError(f"{self.settings_file} has no uid: not a game folder")
        return u

    @property
    def id(self):
        return self.dir.name

    # -- files
    def alt_active(self):
        """the extra camera the Second camera steps and tools work on ("alt" = the first)"""
        return getattr(self, "_alt_pin", None) or self._raw().get("alt_active") or "alt"

    def pin_alt(self):
        """a job keeps the extra camera it started with, whatever is chosen meanwhile"""
        self._alt_pin = self.alt_active()

    def path(self, key):
        key, _, cam = key.partition("@")
        if key not in FILES:
            raise KeyError(f"unknown file key {key!r}")
        z, rel = FILES[key]
        rel = rel.rstrip("/")
        if key in ALT_KEYS:
            cam = cam or self.alt_active()
            rel = cam_rel(rel, cam)
            key = key if cam == "alt" else f"{key}@{cam}"
        if z == "data":
            return self.dir / rel
        link = self.config.link(self.uid, key)
        if link:
            return Path(link)
        return self.config.media_dir / self.uid / ("cache/" + rel if z == "cache" else rel)

    def exists(self, key):
        p = self.path(key)
        if is_dir(key):
            return p.is_dir() and any(p.iterdir())
        return p.is_file()

    def mtime(self, key):
        """newest modification time of the file (a folder: of anything in it), None if missing"""
        if not self.exists(key):
            return None
        p = self.path(key)
        if p.is_dir():
            return max((f.stat().st_mtime for f in p.rglob("*") if f.is_file()), default=None)
        return p.stat().st_mtime

    def out(self, key, *parts):
        """a path for writing: parent folders created"""
        p = self.path(key).joinpath(*parts) if parts else self.path(key)
        (p if is_dir(key) and not parts else p.parent).mkdir(parents=True, exist_ok=True)
        return p

    def cache(self, *parts):
        """a folder of this game's cache that is never linked elsewhere (created)"""
        p = self.config.media_dir / self.uid / "cache" / Path(*parts) if parts else self.config.media_dir / self.uid / "cache"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def link(self, key, path):
        """this machine: the media / cache file `key` of this game is at `path` (None: back to
        the media folder)"""
        if zone(key) == "data":
            raise ValueError(f"{key} belongs in the game folder; import it instead of linking")
        k, _, cam = key.partition("@")
        if k in ALT_KEYS:                # #40: the link of that extra camera
            cam = cam or self.alt_active()
            key = k if cam == "alt" else f"{k}@{cam}"
        self.config.set_link(self.uid, key, path)

    def data_files(self):
        """(relative path, absolute path) of every shared file in the game folder"""
        out = []
        for f in sorted(self.dir.rglob("*")):
            rel = f.relative_to(self.dir)
            if f.is_file() and rel.parts[0] not in NOT_SHARED and not f.name.startswith("._") \
                    and not f.name.endswith((".tmp", ".part")):
                out.append((rel.as_posix(), f))
        return out

    # -- settings
    def settings(self):
        from .settings import load_game
        st = load_game(self.settings_file)
        cam = self.alt_active()
        if cam != "alt":                 # #40: "alt" = the active extra camera's settings
            st["alt"] = dict((st.get("alt_cameras") or {}).get(cam) or {})
        return st

    def update_settings(self, changes):
        """merge changes (nested dicts merged) into game.json ("alt": the active extra camera)"""
        from .settings import save_game
        cam = self.alt_active()
        if cam != "alt" and "alt" in changes:
            changes = dict(changes)
            changes["alt_cameras"] = {cam: changes.pop("alt")}

        def merge(a, b):
            for k, v in b.items():
                a[k] = merge(dict(a.get(k) or {}), v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
            return a
        raw = json.loads(self.settings_file.read_text(encoding="utf-8")) if self.settings_file.exists() else {}
        save_game(self.settings_file, merge(raw, changes))
        self._rcache = (None, None)
        self.sync_lens()

    def sync_lens(self):
        """setup/lens.json follows the game's camera setting: written when missing or when the
        camera changed (#1: new games never got one -> 'Straighten and crop' waited forever)"""
        cam = self.settings().get("camera")
        if not cam:
            return
        p = self.path("lens")
        try:
            cur = json.loads(p.read_text(encoding="utf-8")).get("id") if p.exists() else None
        except (OSError, ValueError):
            cur = None
        if cur == cam:
            return
        from ..video.lens import LensError, get
        try:
            prof = get(cam, self.config)
        except LensError:
            return
        write_json(p, {k: v for k, v in prof.items() if k != "source"})

    def probe(self, key):
        """ffmpeg.probe of a media file of this game; remembered in setup/media_info.json, so a
        machine without the videos (low data mode) still knows their size and frame rate"""
        from . import ffmpeg
        p = self.path(key)
        mi = self.dir / FILES["media_info"][1]
        try:
            known = json.loads(mi.read_text(encoding="utf-8")) if mi.exists() else {}
        except (OSError, ValueError):
            known = {}
        if p.is_file():
            d = ffmpeg.probe(p)
            row = {k: d[k] for k in ("width", "height", "fps", "frames", "duration", "codec", "audio")}
            if known.get(key) != row:
                known[key] = row
                try:
                    write_json(mi, known)
                except OSError:
                    pass
            return d
        if key in known:
            from fractions import Fraction
            return dict(known[key], rate=Fraction(known[key]["fps"]).limit_denominator(1001))
        raise FileNotFoundError(f"{key}: {p} is not on this computer")

    def read_json(self, key):
        with open(self.path(key), encoding="utf-8") as fh:
            return json.load(fh)

    def write_json(self, key, data):
        write_json(self.out(key), data)


class CamView:
    """a game seen with one extra camera fixed (renders mixing cameras; "main" = the first extra
    camera's files are not touched)"""

    def __init__(self, game, cam):
        self._g, self.cam = game, cam or "alt"

    def __getattr__(self, k):
        return getattr(self._g, k)

    def _k(self, key):
        return f"{key}@{self.cam}" if base_key(key) in ALT_KEYS and "@" not in key else key

    def alt_active(self):
        return self.cam

    def path(self, key):
        return self._g.path(self._k(key))

    def exists(self, key):
        return self._g.exists(self._k(key))

    def mtime(self, key):
        return self._g.mtime(self._k(key))

    def out(self, key, *parts):
        return self._g.out(self._k(key), *parts)

    def link(self, key, path):
        return self._g.link(self._k(key), path)

    def read_json(self, key):
        return self._g.read_json(self._k(key))

    def probe(self, key):
        return self._g.probe(self._k(key))

    def write_json(self, key, data):
        return self._g.write_json(self._k(key), data)

    def settings(self):
        st = self._g.settings()
        raw = self._g._raw()
        st["alt"] = dict(raw.get("alt") or {}) if self.cam == "alt" else dict((raw.get("alt_cameras") or {}).get(self.cam) or {})
        return st


def extra_cameras(game):
    """[{id, name, role}] of the game's extra cameras (set up or being set up), first one first"""
    raw = game._raw() if hasattr(game, "_raw") else game._g._raw()
    out = []
    a = raw.get("alt") or {}
    g = game if isinstance(game, Game) else game._g
    if a or any(g.exists(f"{k}@alt") for k in ("alt_video", "alt_sync")):
        out.append({"id": "alt", "name": a.get("name") or "Camera 2", "role": a.get("role")})
    for cid, c in sorted((raw.get("alt_cameras") or {}).items(), key=lambda kv: int(kv[0][3:] or 0)):
        out.append({"id": cid, "name": (c or {}).get("name") or f"Camera {int(cid[3:] or 1) + 1}", "role": (c or {}).get("role")})
    return out


def create_game(folder, settings=None, config=None):
    """a new game folder with game.json (new uid); added to this machine's game menu"""
    from .settings import save_game
    folder = Path(folder).expanduser().resolve()
    if (folder / GAME_SETTINGS).exists():
        raise FileExistsError(f"{folder} is already a game folder")
    folder.mkdir(parents=True, exist_ok=True)
    st = dict(settings or {})
    st["uid"] = st.get("uid") or uuid.uuid4().hex[:12]
    save_game(folder / GAME_SETTINGS, st)
    g = Game(folder, config)
    g.config.add_game(folder)
    g.sync_lens()
    return g


def write_json(path, data, indent=1):
    """atomic: a crash never leaves half a file (people's checked work lives in JSON)"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=indent, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, path)
