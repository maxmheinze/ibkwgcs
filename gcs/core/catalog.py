"""What the Studio offers, as the GUI shows it: tools (everything that makes or checks a game's
data) and media exports (everything that makes something for people to watch or read).

Tool kinds:
  run     runs steps (gcs.core.steps) on this machine
  check   a person works in a browser window (it saves into the game folder)
  data    moves the game folder's data (export / import / system)
Media exports always write to a path the person picks, never into the game folder. Some have
a preparation a person does first (framing, marking scenes); that work is saved in the game
folder (edit/), so it can be shared and rendered on another machine.

Icons: Bootstrap Icons names (https://icons.getbootstrap.com, MIT).
"""
from dataclasses import dataclass, field

from .steps import BY_ID


@dataclass(frozen=True)
class Tool:
    id: str
    title: str
    group: str
    kind: str                 # run | check | data
    icon: str
    steps: tuple = ()         # run: steps it runs, in order; check: the step it completes
    after: tuple = ()         # steps run automatically when the person finishes (check)


@dataclass(frozen=True)
class Export:
    id: str
    title: str
    icon: str
    needs: tuple              # data files that must be there
    optional: tuple = ()      # used when present
    prepare: str = None       # person tool first (framing, scenes); saves the file below
    prepare_file: str = None
    output: str = "folder"    # "file:.mp4" / "file:.json" / "folder"
    func: str = None
    options: tuple = field(default_factory=tuple)   # names of the export's choices (GUI)
    group: str = "video"      # video | data (0.4.0: the export list's two groups)


EXPORT_GROUPS = [("video", "Videos"), ("data", "Data and graphics")]
TOOL_GROUPS = [("video", "Video"), ("setup", "Setup"), ("night", "Processing"), ("check", "Checks"),
               ("data", "Data")]

TOOLS = [
    Tool("prepare_video", "Prepare video", "video", "run", "camera-video", ("merge", "undistort", "viewcopy", "lowcopy", "crop", "sync_check")),
    Tool("flash", "Match record", "setup", "run", "cloud-download", ("flash",)),
    Tool("lineup", "Lineup", "setup", "check", "people", ("lineup",)),
    Tool("rink", "Rink corners", "setup", "check", "bounding-box-circles", ("rink",)),
    Tool("periods", "Play periods", "setup", "check", "stopwatch", ("periods",)),
    Tool("calibrate", "Precise rink", "setup", "check", "rulers", ("calibrate",)),
    Tool("color_groups", "Color groups", "setup", "run", "palette", ("color_groups",)),
    Tool("overnight", "Overnight run", "night", "run", "moon-stars",
         ("detect", "colors", "track", "board_area", "clock", "team_groups", "pseudo", "crops", "identify", "assign",
          "review_clips", "ball_detect")),
    Tool("tracking", "Detection and tracking", "night", "run", "person-bounding-box", ("detect", "colors", "track")),
    Tool("scoreboard", "Scoreboard reading", "night", "run", "123", ("board_area", "clock")),
    Tool("identify", "Player identification", "night", "run", "person-vcard",
         ("team_groups", "pseudo", "crops", "identify", "assign", "review_clips")),
    Tool("ball", "Ball detection", "night", "run", "record-circle", ("ball_detect",)),
    Tool("review_ids", "Check player IDs", "check", "check", "person-check", ("review_ids",), after=("apply_review",)),
    Tool("stops", "Clock stops and goals", "check", "check", "pause-circle", ("stops",)),
    Tool("label_issues", "Label issues", "check", "check", "exclamation-triangle", ("label_check",)),
    Tool("shots", "Shot tagging", "check", "check", "bullseye", ("shot_tag",)),
    Tool("altcam", "Extra cameras", "video", "run", "camera2",
         ("alt_merge", "alt_sync", "alt_detect", "alt_fit", "altview")),
    Tool("altcam_calibrate", "Extra cameras: rink markings", "video", "check", "rulers", ("alt_calibrate",)),
    Tool("stats", "Game data", "data", "run", "bar-chart", ("players", "shifts", "ball_finish", "shot_stats", "xg", "momentum")),
    Tool("import", "Import new data", "data", "data", "box-arrow-in-down"),
    Tool("export_data", "Export game folder", "data", "data", "box-arrow-up"),
    Tool("system", "This computer", "data", "data", "cpu"),
]
TOOL_BY_ID = {t.id: t for t in TOOLS}

EXPORTS = [
    Export("fullgame", "Full game video", "film", ("video", "players", "clock", "crop"),
           ("ball_path", "flash", "lineup"), output="file:.mp4", func="gcs.render.reel:full_game",
           options=("follow", "scoreboard", "quality", "camera")),
    Export("highlights", "Highlight reel", "collection-play", ("video", "clock", "crop"),
           ("players", "shots", "flash", "lineup", "original", "snippets"),
           prepare="clips_edit", prepare_file="clipset", output="file:.mp4", func="gcs.render.reel:highlights",
           options=("format", "slowmo", "transition")),
    Export("fullgame_replays", "Full game with replays", "film", ("video", "players", "clock", "crop"),
           ("ball_path", "flash", "lineup", "original", "snippets"),
           prepare="clips_edit", prepare_file="clipset", output="file:.mp4", func="gcs.render.reel:full_game_replays",
           options=("follow", "scoreboard", "replay_layout", "quality", "camera")),
    Export("clip", "Single clip", "scissors", ("video", "clock", "crop"), ("original", "flash", "lineup", "players"),
           prepare="clips_edit", prepare_file="clipset", output="file:.mp4", func="gcs.render.reel:single_clip",
           options=("index", "format")),
    Export("graphics", "Share graphics", "images", ("players", "shifts", "lineup"), ("shots", "xg", "ball_events", "flash"),
           output="folder", func="gcs.graphics.cards:run",
           options=("sets", "formats", "languages", "lines", "subtitle", "footer", "highlight", "look"), group="data"),
    Export("tables", "Tables", "table", ("shifts",), ("players", "shots", "xg", "ball_events"),
           output="folder", func="gcs.publish.tables:run", options=("sets",), group="data"),
    Export("timeline", "Shifts timeline", "list-columns", ("shifts", "shift_players", "clock"), ("lineup",),
           output="file:.html", func="gcs.publish.timeline:run", group="data"),
    Export("gamecenter", "Game Center file", "globe", ("players", "shifts", "clock", "lineup"),
           ("shot_table", "shot_players", "shift_players", "xg", "momentum", "ball_events", "ball_path",
            "ball_flight", "flash", "fullgame"), output="file:.json",
           func="gcs.publish.gamecenter:export", options=("youtube",), group="data"),
    Export("gc_site", "Game Center site", "window-stack", ("players", "shifts", "clock", "lineup"),
           ("shot_table", "shot_players", "shift_players", "xg", "momentum", "ball_events", "ball_path",
            "ball_flight", "flash", "fullgame"), output="folder",
           func="gcs.publish.site:export", options=("youtube",), group="data"),
    Export("preview", "Tracking preview", "eye", ("video", "tracks"), ("labels", "clock", "crop"),
           output="file:.mp4", func="gcs.render.preview:run", options=("range", "ids")),
]
_ORDER = ("fullgame", "fullgame_replays", "highlights", "clip", "preview",
          "gamecenter", "gc_site", "graphics", "tables", "timeline")
EXPORTS.sort(key=lambda e: _ORDER.index(e.id) if e.id in _ORDER else 99)
EXPORT_BY_ID = {e.id: e for e in EXPORTS}


def check_catalog():
    from .layout import FILES
    errs = []
    in_tools = {s for t in TOOLS for s in t.steps + t.after}
    for t in TOOLS:
        for s in t.steps + t.after:
            if s not in BY_ID:
                errs.append(f"tool {t.id}: unknown step {s}")
    for s in BY_ID:
        if s not in in_tools:
            errs.append(f"step {s} is in no tool")
    for e in EXPORTS:
        for k in e.needs + e.optional + ((e.prepare_file,) if e.prepare_file else ()):
            if k not in FILES:
                errs.append(f"export {e.id}: unknown file {k}")
    return errs
