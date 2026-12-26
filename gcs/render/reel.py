"""Video exports from the fisheye original through the virtual camera (camera.py), with the
animated scoreboard (overlay.py) and the game sound. One timeline engine for all of them:

  full_game          the whole game, the camera following the players, resting view between
                     periods (white dip), scoreboard from 20 s before to 10 s after each period
  horizontal         highlight reel (edit/reel.json, default: every goal), each clip in real time,
                     then its replay in slow motion; white flash (or a cut) between clips
  vertical           9:16 highlight video: hand-set framing (edit/portrait.json keyframes), else the
                     automatic camera (experimental)
  single             one clip (edit/clips.json), like a one-clip reel
  full_game_replays  the whole game in real time with its sound; at each replay (reel clips with a
                     replay, default: goals) the slow motion runs in front of the live game, marked
                     REPLAY, while the game goes on behind it

A reel looks like one piece of whole-game footage: the scoreboard stays on screen across the
flash between clips, its values (clock, score) just change; a goal inside a clip retracts the
score box and brings it back with the new number. During a replay the scoreboard runs on from the
end of the real-time part as in the full game video (0.5.7: the clock stops and a goal counts at
its clock stop, also when that falls into the replay), or fades out (replay_scoreboard="hide").

Replay sound (replay_sound): "continue" (the sound after the real-time part runs on under the
replay), "slowed" (the replayed stretch, slowed down), "off".

Clip spec (edit/reel.json {"clips": [...]}, edit/clips.json the same; times in game-video seconds):
    {"start": s, "end": s, "replay": [a, b] | null, "speed": 0.5, "goal": index | null,
     "scorer": "99" | null, "lower": true, "keys": [{"t", "cx", "cy", "h"}] (hand-set framing)}

Games without a fisheye original (or without a lens profile) use the game video, zoomed past the
black borders (crop.json), with a fixed camera.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..core import ffmpeg, settings
from . import overlay as O
from .camera import ALT_PARAMS, AltRig, Camera, Params
from .state import CLIP_GOAL_DELAY, FULL_GOAL_DELAY, GameState

PAD_S = 20.0          # s of camera path around each clip (cut out of one continuous run)
GOAL_BEFORE, GOAL_AFTER = 10.0, 3.0
REPLAY = (-4.0, 0.5)  # s around the goal: default replay window
FADE = 0.3            # s of the white dip between clips
SB_BEFORE, SB_AFTER, EXTRA = 20.0, 10.0, 10.0


@dataclass
class Seg:
    clip: int
    kind: str                 # live | replay
    a: float                  # game-video seconds
    b: float
    speed: float = 1.0
    keys: list = None
    stop: float = None        # keyframe track: the goal's clock stop (s)
    n: int = 0                # output frames
    state_t: float = None     # replay: the scoreboard runs on from this game-video second (0.5.7)
    lower: tuple = None       # (number, name) shown during this seg (lower third)
    lower_at: tuple = None    # (from, to) game-video seconds within a live seg
    extra: dict = field(default_factory=dict)
    hold: float = 0.0         # 0.5.0: a freeze frame of this many seconds (a == b, speed 0)


# ---------------------------------------------------------------------------- clips

def goal_clips(gs, before=GOAL_BEFORE, after=GOAL_AFTER, replay=REPLAY, speed=0.5):
    dfps = gs.fps
    out = []
    for i, (f, fs) in enumerate(zip(gs.goal_frames(), gs.shot_frames())):
        t, ts = f / dfps, fs / dfps            # clock stop, shot moment (tagged; else the stop)
        out.append({"start": ts - before, "end": t + after, "replay": [ts + replay[0], ts + replay[1]],
                    "speed": speed, "goal": i})
    return out


def load_clips(game, key, gs):
    if game.exists(key):
        d = json.loads(game.path(key).read_text(encoding="utf-8"))
        if key == "portrait":       # the vertical editor's format (portrait_edit.py)
            return [{"start": g["start"], "end": g["end"], "replay": g.get("slomo"),
                     "speed": g.get("slomo_speed") or 0.5, "keys": g.get("keys"), "stop": g.get("stop"),
                     "scorer": g.get("scorer"), "lower": g.get("lower", True),
                     "scoreboard": g.get("scoreboard", True),
                     **{k: g[k] for k in ("camera", "replay_camera") if g.get(k) == "main" or is_extra(g.get(k))}}
                    for g in d.get("goals", []) if g.get("include", True)]
        return d.get("clips", [])
    return goal_clips(gs)


def all_clips(game, gs=None, legacy=False):
    """the clips in the 0.4.0 shape (full game with replays, export lists). 0.5.0: from the one
    clip list (edit/clipset.json) once it is saved. legacy=True / before: edit/reel.json for the
    highlight reel and the single clips; a clip with "reel": false is not in the reel. The single
    clips of earlier versions (edit/clips.json) join the list once, as not in the reel. Without a
    file: one clip per goal (gs needed only then)."""
    if not legacy and game.exists("clipset"):
        from ..core import clipset
        return [clipset.legacy(c) for c in clipset.load(game, gs)[0]]
    if game.exists("reel"):
        d = game.read_json("reel")
        clips = [dict(c) for c in d.get("clips", [])]
        merged = d.get("merged_single")
    else:
        clips = [dict(c) for c in goal_clips(gs if gs is not None else GameState(game))]
        merged = False
    if not merged and game.exists("clip_list"):
        have = {(round(c["start"], 1), round(c["end"], 1)) for c in clips}
        for c in game.read_json("clip_list").get("clips") or []:
            if (round(c["start"], 1), round(c["end"], 1)) not in have:
                clips.append(dict(c, reel=False))
    return clips


def in_reel(clips):
    return [c for c in clips if c.get("reel", True)]


def clip_name(c, i):
    if c.get("name"):
        return c["name"]
    return f"goal {c['goal'] + 1}" if c.get("goal") is not None else f"clip {i + 1}"


def clip_goal(c, gs):
    """index of the goal inside the clip's real-time part (or c["goal"])"""
    if c.get("goal") is not None:
        return c["goal"]
    for i, f in enumerate(gs.goal_frames()):
        if c["start"] <= f / gs.fps <= c["end"]:
            return i
    return None


# ---------------------------------------------------------------------------- sources

def level_angle(game, min_deg=0.2, max_deg=5.0):
    """#25: camera roll in the game video (degrees, + = picture turned clockwise) from the precise
    rink: the center line should be vertical and the long lines horizontal near the middle; 0 when
    small, unknown or implausible"""
    if not game.exists("rink_precise"):
        return 0.0
    try:
        rk = json.loads(game.path("rink_precise").read_text(encoding="utf-8"))
        H = np.array(rk["H_m_to_px"], float)
    except (OSError, ValueError, KeyError):
        return 0.0
    Lr, Wr = rk.get("rink_size_m") or (40.0, 20.0)

    def px(x, y):
        q = H @ np.array([x, y, 1.0])
        return q[:2] / q[2]
    angs = []
    from ..core.settings import near_goal
    if near_goal(game.settings()) is not None:  # camera behind a goal: lines across the rink are horizontal
        for x in (Lr / 2, Lr * 0.3, Lr * 0.7):
            a, b = px(x, Wr * 0.25), px(x, Wr * 0.75)
            if a[0] > b[0]:
                a, b = b, a
            angs.append(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0])))
        r = float(np.mean(angs))
        return r if min_deg <= abs(r) <= max_deg else 0.0
    for y in (0.0, Wr):                        # long lines, around the middle
        a, b = px(Lr / 2 - Lr / 8, y), px(Lr / 2 + Lr / 8, y)
        angs.append(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0])))
    a, b = px(Lr / 2, 0), px(Lr / 2, Wr)       # center line (front -> back: upwards)
    angs.append(np.degrees(np.arctan2(-(a[0] - b[0]), a[1] - b[1])))
    r = float(np.mean(angs))
    return r if min_deg <= abs(r) <= max_deg else 0.0


def level(img, deg):
    """turn the picture by -deg about its center and zoom just enough to hide the corners"""
    h, w = img.shape[:2]
    t = np.radians(abs(deg))
    z = np.cos(t) + max(w / h, h / w) * np.sin(t)
    R = cv2.getRotationMatrix2D((w / 2, h / 2), deg, z)
    return cv2.warpAffine(img, R, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def is_extra(cam):
    """an extra camera id: "alt" (the first), "alt2", "alt3", ..."""
    return isinstance(cam, str) and cam.startswith("alt") and (cam == "alt" or cam[3:].isdigit())


def extra_ready(game, cam):
    """the extra camera's video, time mapping and lens + pose are there"""
    from ..core.layout import CamView
    g = CamView(game, cam)
    return all(g.exists(k) for k in ("alt_video", "alt_sync", "alt_pose"))


def cam_ok(game, cam):
    """a camera a clip may ask for: "main", or a set-up extra camera"""
    return cam == "main" or (is_extra(cam) and extra_ready(game, cam))


class Source:
    """frames of the fisheye original (virtual camera) or, without one, the game video (fixed)"""

    def __init__(self, game, size, alt=False):
        self.game, self.size = game, size
        self.cam = self.alt = None
        from .grade import of as grade_of
        cid = ("alt" if alt is True else alt) if alt else "main"
        self.grade = grade_of(game, cid)   # #26: color correction per camera
        self.sync = lambda t: 0.0
        if alt:                         # an extra camera: piece-wise lens / pose / time mapping
            from ..core.layout import CamView
            g = CamView(game, cid)
            self.alt = AltRig(g)
            self.path, self.fps = g.path("alt_video"), self.alt.fps
            return
        try:
            if game.exists("original"):
                self.cam = Camera.of(game)
        except Exception as e:      # no lens profile, unreadable original: fixed camera
            print(f"virtual camera off ({e}); using the game video")
        self.sync = lambda t: 0.0
        if self.cam is not None:
            self.path, self.fps = game.path("original"), self.cam.src_fps
            from ..video.sync import offset_fn
            self.sync = offset_fn(game)          # #39: original vs game video offset
        else:
            self.path = game.path("video")
            self.fps = ffmpeg.fps(self.path)
            self.crop = None
            if game.exists("crop"):
                c = json.loads(game.path("crop").read_text(encoding="utf-8"))
                self.crop = c.get("crop") or c.get("window")
            self.roll = level_angle(game)     # #25: level the fixed picture (never game.mp4 itself)

    def cam_at(self, t):
        """the camera for game-video second t (the second camera: that recording piece's)"""
        return self.alt.cam_at(t) if self.alt else self.cam

    def frames(self, a, n, speed, ofps):
        """n output frames from game-video second a at this speed: yields source images"""
        step = self.fps * speed / ofps
        sel = max(1, int(round(step)))
        n_src = int(np.ceil(n * step / sel)) + 2
        img, have = None, -1
        start = a + self.sync(a)
        if self.alt:
            _, start = self.alt.piece(a)
            if start is None:
                raise ValueError(f"the extra camera did not record game-video second {a:.1f}")
        with ffmpeg.Reader(self.path, start=int(round(start * self.fps)), count=n_src * sel, step=sel) as rd:
            it = iter(rd)
            for k in range(n):
                want = int(k * step / sel)
                while have < want:
                    nxt = next(it, None)
                    if nxt is None:
                        break
                    img = nxt[1]
                    have += 1
                yield img

    def view(self, img, pan, tilt, fov, size, at=None):
        return self.grade(self._view(img, pan, tilt, fov, size, at))

    def _view(self, img, pan, tilt, fov, size, at=None):
        if self.alt:
            return self.alt.graded(self.alt.cam_at(at).render(img, pan, tilt, fov, size))
        if self.cam is not None:
            return self.cam.render(img, pan, tilt, fov, size)
        if getattr(self, "roll", 0.0):
            img = level(img, self.roll)
        if self.crop:
            x, y, w, h = (int(v) for v in self.crop)
            img = img[y:y + h, x:x + w]
        W, H = size
        h_, w_ = img.shape[:2]
        if W / H < w_ / h_:          # narrower output (vertical): the middle
            cw = int(h_ * W / H)
            img = img[:, (w_ - cw) // 2:(w_ + cw) // 2]
        return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------- camera per clip

def ball_rays(cam, ball, fr):
    """{frame: (ray, floor xy)} of the ball path (game-video frames) for the camera path: the
    camera keeps the ball in the picture when the play is spread too wide for everybody"""
    if ball is None:
        return None
    b = ball[(ball.frame >= fr[0]) & (ball.frame <= fr[-1])]
    if b.empty:
        return None
    P = np.c_[b.x_m.to_numpy(), b.y_m.to_numpy(), np.zeros(len(b))]
    R = cam.world_rays(P)
    return {int(f): (R[i], P[i, :2]) for i, f in enumerate(b.frame.to_numpy())}


def camera_for(src, segs, params, dfps, focus=None, ball=None):
    """pan / tilt / fov function of game-video seconds for one clip's segments: the automatic
    path over the clip +-PAD_S, or the keyframe track; ball: the ball path (frame, x_m, y_m) to
    keep in the picture (full game, "players and ball")"""
    cam = src.cam_at(min(s.a for s in segs))
    if cam is None:
        return lambda t: (np.zeros(len(t)),) * 3
    s0 = segs[0]
    if s0.keys:
        stop = s0.stop if s0.stop is not None else s0.b
        return lambda t: cam.keyframe_path(s0.keys, t, stop, params.size)
    a = min(s.a for s in segs) - PAD_S
    b = max(s.b for s in segs) + PAD_S
    fr = np.arange(max(0, int(a * dfps)), int(b * dfps) + 1)
    pan, tilt, fov = cam.path(fr, params, dfps, focus=focus, ball=ball_rays(cam, ball, fr))
    td = fr / dfps
    extra = segs[0].extra.get("rest")
    if extra is not None:               # full game: glide to / from the resting view
        w = extra(fr)
        pn, tn, fn = cam.neutral_view(params)
        pan, tilt = w * pan + (1 - w) * pn, w * tilt + (1 - w) * tn
        fov = np.exp(w * np.log(fov) + (1 - w) * np.log(fn))
    return lambda t: (np.interp(t, td, pan), np.interp(t, td, tilt), np.interp(t, td, fov))


# ---------------------------------------------------------------------------- overlay

def replay_tag(ov, W, y, label="REPLAY", center=False):
    h = int(56 * ov.k)
    w = O.font(int(h * 0.5)).getbbox(label)[2] + int(h * 0.9)
    x = (W - w) // 2 if center else W - int(24 * ov.k) - w
    return [[O.Box(x, y, w, h, ov.primary, [O.Text(label, int(h * 0.5), ov.on_primary)],
                   edge="top" if center else "right")]]


def centered_layout(ov, gs, W, H):
    """0.5.3: every format but 16:9 has the scoreboard centered at the top (9:16: above the
    middle square, as the old vertical video), the tags (REPLAY, ZEITLUPE ...) centered below it
    (below the powerplay bar's room); tag_top: where the tags go when the scoreboard is off"""
    us, (them, col) = (ov.st["short"], 0), gs.them
    L = (ov.vertical_layout if H / W > 1.5 else ov.centered_layout)(us, (them, 0, col), W, H)
    L["tag_y"] = L["y0"] + int(L["h"] * ov.k) + 2 * ov.gap + ov.pp_bar_height(L["h"])
    L["tag_top"] = L["y0"]
    return L


class Board:
    """the scoreboard (+ powerplay) over the output timeline: values per output frame"""

    def __init__(self, ov, gs, gf, fps, vertical, W, H):
        self.ov, self.gs, self.gf, self.fps = ov, gs, gf, fps
        self.vertical = vertical            # 0.5.3: centered at the top (every format but 16:9)
        us = gs.score(gf[0])
        self.us_short = ov.st["short"]
        if vertical:
            L = centered_layout(ov, gs, W, H)
            self.x0, self.y0, self.h, self.logo_sq = L["x0"], L["y0"], L["h"], False
            self.lower_bottom = L["lower_bottom"]
        else:
            self.x0, self.y0, self.h, self.logo_sq = 24, 24, 112, True
            self.lower_bottom = H - 70
        self.vals = [None] * len(gf)
        for k, f in enumerate(gf):
            if f is None:
                continue
            c, p = gs.clock_text(f)
            self.vals[k] = (c, p, gs.score(f), gs.powerplay(f))
        del us

    def at(self, t):
        k = int(np.clip(round(t * self.fps), 0, len(self.vals) - 1))
        v = self.vals[k]
        if v is None:   # outside: nearest known
            for d in range(1, len(self.vals)):
                for kk in (k - d, k + d):
                    if 0 <= kk < len(self.vals) and self.vals[kk] is not None:
                        return self.vals[kk]
        return v

    def changes(self, live):
        """output times at which a score changes inside contiguous footage (a clip and its replay)"""
        ch = ([], [])
        for k in range(1, len(self.vals)):
            a, b = self.vals[k - 1], self.vals[k]
            if a is None or b is None or not (live[k] and live[k - 1]):
                continue
            for i in (0, 1):
                if b[2][i] != a[2][i]:
                    ch[i].append(k / self.fps)
        return ch

    def add(self, t_in, t_out, live, anim_in=True, anim_out=True):
        ov, gs = self.ov, self.gs
        them, col = gs.them
        sc = self.changes(live)

        def groups(t):
            c, p, (u, o), _ = self.at(t)
            g, right = ov.scoreboard_boxes((self.us_short, u), (them, o, col), c, p, self.x0, self.y0, self.h,
                                           logo_square=self.logo_sq, score_changes=sc)
            self.right = right
            return g
        groups(t_in)
        ov.add(groups, t_in, t_out, anim_in, anim_out)
        # powerplay: one element per stretch it shows
        k0, k1 = int(round(t_in * self.fps)), int(round(t_out * self.fps)) if t_out is not None else len(self.vals)
        run = None
        for k in range(k0, min(k1, len(self.vals)) + 1):
            v = self.vals[k] if k < len(self.vals) else None
            team = v[3][0] if v is not None and v[3] else None
            if k >= min(k1, len(self.vals)):        # the end of the run: closed below
                break
            if run and team != run[1]:
                self._pp(run[0] / self.fps, k / self.fps, run[1], anim_in or run[0] != k0)
                run = None
            if team and not run:
                run = (k, team)
        if run:                       # still on at the end of the run
            self._pp(run[0] / self.fps, t_out, run[1], anim_in and run[0] == k0, anim_out)

    def _pp(self, t0, t1, team, anim_in=True, anim_out=True):
        ov, (them, col) = self.ov, self.gs.them

        def groups(t):
            v = self.at(t)
            rem = v[3][1] if v and v[3] else "0:00"
            if self.vertical:
                return ov.powerplay_below_boxes(self.h, team == "own", col, rem)
            y = self.y0 if team == "own" else self.y0 + int(self.h * ov.k) // 2
            return ov.powerplay_boxes(self.right + ov.gap, y, self.h, team == "own", col, rem)
        ov.add(groups, t0, t1, anim_in, anim_out)


# ---------------------------------------------------------------------------- the engine

def render(game, segs, dest, *, vertical=False, fps=50, scoreboard=True, replay_sound="continue",
           replay_scoreboard="stay", transition="flash", quality="web", replays_inset=None,
           sb_windows=None, size=None, params=None, focus=None, replay_layout="inset", camera="main",
           follow="players", log=print, still=False, goal_delay=None):
    """segs: [Seg] in output order (clip numbers group the camera paths). replays_inset: [(output
    second, Seg)] slow-motion pictures in front of the live game (full game with replays).
    goal_delay: s after the clock stop a goal counts on the scoreboard; default 0.5.6: 1 s in the
    full game (sb_windows given), at the stop in reels and clips"""
    if goal_delay is None:
        goal_delay = FULL_GOAL_DELAY if sb_windows is not None else CLIP_GOAL_DELAY
    gs = GameState(game, goal_delay)
    dfps = gs.fps
    W, H = size or ((1080, 1920) if vertical else (1920, 1080))
    vertical = W / H < 1.7         # 0.5.3: every format but 16:9: scoreboard centered on top, tags below it
    alt = is_extra(camera)
    params = params or (Params(size=(W, H), **ALT_PARAMS) if alt else params_for((W, H)))
    src = Source(game, (W, H), alt=camera if alt else False)
    # #40: segments may ask for another camera (highlight clips / replays from an extra camera)
    srcs, prm = {camera: src}, {camera: params}
    want = {s.extra.get("camera") for s in segs} - {None, camera}
    for c_ in sorted(w for w in want if is_extra(w)):
        if extra_ready(game, c_):
            srcs[c_] = Source(game, (W, H), alt=c_)
            prm[c_] = Params(size=(W, H), **ALT_PARAMS)
        else:
            log(f"camera {c_} asked for, but it is not set up for this game: main camera used")
    if "main" in want:
        srcs["main"] = Source(game, (W, H), alt=False)
        prm["main"] = params_for((W, H))
    for s in segs:
        c_ = s.extra.get("camera")
        if is_extra(c_) and c_ in srcs and srcs[c_].alt.piece(s.a)[0] is None:
            log(f"clip {s.clip + 1}: camera {c_} did not record {s.a:.1f} s; main camera used")
            c_ = None
        s.extra["cam_key"] = c_ if c_ in srcs else camera
    style = settings.output_style(game.settings(), config=game.config)
    ov = O.Overlay(style)
    for s in segs:
        s.n = int(round(s.hold * fps)) if s.hold else int(round((s.b - s.a) / s.speed * fps))
        if still:
            s.n = 1
    total = sum(s.n for s in segs)
    # per output frame: the game frame whose values the scoreboard shows; real time or not
    # 0.5.7: during a replay the scoreboard runs on from the end of the clip's real-time part, as it
    # would in the full game video (the clock stops, a goal counts at its clock stop). live[k]: the
    # values run on from frame k - 1 (inside a clip, also into its replay): a score change there is
    # animated; across a cut between clips the values just change
    gf, live, seg_of = [], [], []
    for i, s in enumerate(segs):
        for k in range(s.n):
            prev = segs[i - 1] if i > 0 else None
            if s.kind == "live":
                gf.append((s.a + k * s.speed / fps) * dfps)
                live.append(k > 0 or (prev is not None and prev.clip == s.clip and prev.kind == "live"))
            elif s.state_t is not None:
                gf.append((s.state_t + k / fps) * dfps)
                live.append(k > 0 or (prev is not None and prev.clip == s.clip and prev.kind == "live"))
            else:
                gf.append(s.a * dfps)
                live.append(False)
            seg_of.append(i)
    t_end = total / fps
    if scoreboard:
        board = Board(ov, gs, gf, fps, vertical, W, H)
        if sb_windows is not None:          # full game: per period
            for a, b in sb_windows:
                board.add(a, b, live)
        else:
            # out at each replay (export option of 0.4.0 data files) and in the clips / replays without a
            # scoreboard, back after them. 0.5.5: where a run starts at a clip's start / ends at a clip's
            # end, the clip's scoreboard_in / scoreboard_out False: no animation (as if cut from the
            # full game video), there from the first frame / until the last
            hide = replay_scoreboard in ("hide", False, "false", "no")
            runs, t, start, i0 = [], 0.0, None, 0
            for i, s in enumerate(segs):
                if (s.kind == "replay" and hide) or s.extra.get("no_sb"):
                    if start is not None and t > start:
                        runs.append((start, t, i0, i - 1))
                    start = None
                elif start is None:
                    start, i0 = t, i
                t += s.n / fps
            if start is not None and t > start:
                runs.append((start, t, i0, len(segs) - 1))
            for a, b, j0, j1 in runs:
                c0, c1 = segs[j0].extra.get("clip") or {}, segs[j1].extra.get("clip") or {}
                at_start = j0 == 0 or segs[j0 - 1].clip != segs[j0].clip
                at_end = j1 == len(segs) - 1 or segs[j1 + 1].clip != segs[j1].clip
                ain = not (at_start and c0.get("scoreboard_in") is False)
                aout = not (at_end and c1.get("scoreboard_out") is False)
                board.add(max(a, 0.3) if ain else a, min(b, t_end - 0.4) if aout else b, live, ain, aout)
        lower_bottom = board.lower_bottom
    else:
        lower_bottom = H - 70
    # lower thirds (one element across a cut when the next seg carries the same one) and replay tags
    spans, t, last = [], 0.0, {}
    for s in segs:
        d = s.n / fps
        for key, lt, f0, f1 in s.extra.get("lowers") or []:     # 0.5.3: lower-third overlays of the clip
            if s.kind == "replay":
                span = [t, t + d]
            elif s.hold:
                span = [t, t + d] if f0 - 1e-6 <= s.a <= f1 + 1e-6 else None
            else:
                a_, b_ = max(f0, s.a), min(f1, s.b)
                span = [t + (a_ - s.a) / s.speed, t + (b_ - s.a) / s.speed] if b_ > a_ else None
            if span is None:
                continue
            j = last.get(key)
            if j is not None and abs(spans[j][1] - span[0]) < 1.5 / fps:
                spans[j][1] = span[1]
            else:
                last[key] = len(spans)
                spans.append(span + [lt])
        if s.lower:
            if s.lower_at and s.hold:
                span = [t, t + d if s.a >= s.lower_at[0] else t, s.lower]
            elif s.lower_at:
                a_ = t + (s.lower_at[0] - s.a) / s.speed
                span = [max(t, a_), min(t + d, a_ + (s.lower_at[1] - s.lower_at[0]) / s.speed), s.lower]
            else:
                span = [t, t + d, s.lower]
            if spans and spans[-1][2] == s.lower and abs(spans[-1][1] - span[0]) < 1.5 / fps:
                spans[-1][1] = span[1]
            else:
                spans.append(span)
        t += d
    spans = [sp_ for sp_ in spans if sp_[1] > sp_[0] + 0.05]
    for a_, b_, lt in spans:
        ov.add(ov.lower_third_boxes(lt[0], lt[1], W, lower_bottom), max(a_, 0.3), min(b_, t_end) - 0.4)
    t, prev = 0.0, None
    CL = centered_layout(ov, gs, W, H) if vertical else None
    for s in segs:
        d = s.n / fps
        if CL is None:
            y = 24
        else:
            y = CL["tag_y"] if scoreboard and not s.extra.get("no_sb") else CL["tag_top"]
        if s.extra.get("lang") == "none":        # 0.5.3: no tags at all for this clip
            prev = None
            t += d
            continue
        if s.kind == "replay":
            ov.add(replay_tag(ov, W, y, center=CL is not None), t + 0.15, t + d - 0.35)
        elif s.hold or s.speed < 0.999:          # 0.5.0: slow motion / freeze inside the clip
            from .tactics import TAGS
            tg = TAGS.get(s.extra.get("lang") or "de", TAGS["de"])
            lab = tg["freeze"] if s.hold else tg["slow"].format(p=int(round(s.speed * 100)))
            ov.add(replay_tag(ov, W, y, lab, center=CL is not None), t + (0.15 if prev != lab else 0), t + d - 0.2)
            prev = lab
            t += d
            continue
        prev = None
        t += d
    for t0, rs in replays_inset or []:
        rs.n = int(round((rs.b - rs.a) / rs.speed * fps))
        ov.add(replay_tag(ov, W, 24), t0 + 0.15, t0 + rs.n / fps - 0.35)
    # cameras per clip
    ball = None
    if follow == "ball":
        if game.exists("ball_path"):
            ball = pd.read_csv(game.path("ball_path"), usecols=["frame", "x_m", "y_m"]).dropna()
            log(f"camera follows the players and the ball ({len(ball)} ball positions)")
        else:
            log("no ball path for this game (Tools > Game data, ball): the camera follows the players only")
    cams, fixed = {}, {}
    for c, ck in sorted({(s.clip, s.extra["cam_key"]) for s in segs}):
        sg = [s for s in segs if s.clip == c and s.extra["cam_key"] == ck]
        if all(s.extra.get("mode") == "rink" for s in sg) and srcs[ck].cam is not None and not srcs[ck].alt:
            if "rink" not in fixed:                   # 0.5.0: the whole rink in one picture (stereographic)
                from .tactics import full_view_azi
                fixed["rink"] = full_view_azi(srcs[ck].cam, "stereo", (W, H))
            cams[(c, ck)] = None
            continue
        if ck != sg[0].extra.get("keys_cam", camera):   # another camera: its own automatic path
            sg = [Seg(s.clip, s.kind, s.a, s.b, s.speed, extra=s.extra, hold=s.hold) for s in sg]
        cams[(c, ck)] = camera_for(srcs[ck], sg, prm[ck], dfps, focus=(focus or {}).get(c) if ck == camera else None,
                                   ball=ball)
    inset_cams = [camera_for(src, [rs], params, dfps) for _, rs in replays_inset or []]
    painters = overlay_painters(game, segs, srcs, (W, H), fps, log)
    nf = int(round(FADE * fps)) if transition == "flash" else 0
    out = Path(dest)
    import contextlib
    with (contextlib.nullcontext() if still else
          ffmpeg.Writer(out, W, H, fps, codec="h264" if quality != "master" else "hevc", quality=quality)) as w:
        k_all = 0
        ins = sorted([(int(round(t0 * fps)), rs, cam) for (t0, rs), cam in zip(replays_inset or [], inset_cams)],
                     key=lambda x: x[0])
        active = []
        for i, s in enumerate(segs):
            tt = s.a + np.arange(s.n) * s.speed / fps
            ck = s.extra["cam_key"]
            sv = srcs[ck]
            fx = fixed.get("rink") if cams[(s.clip, ck)] is None else None
            pan, tilt, fov = cams[(s.clip, ck)](tt) if fx is None else (np.zeros(s.n),) * 3
            pt = painters.get(s.clip) if s.kind == "live" else None
            first_of_clip = i == 0 or segs[i - 1].clip != s.clip
            last_of_clip = i == len(segs) - 1 or segs[i + 1].clip != s.clip
            for k, img in enumerate(sv.frames(s.a, s.n, s.speed, fps)):
                if img is None:
                    break
                view = sv.grade(fx.render(img)) if fx is not None else sv.view(img, pan[k], tilt[k], fov[k], (W, H), at=s.a)
                if pt is not None:                      # 0.5.0: tactics overlays / board
                    from .tactics import Pin
                    view = pt.frame(view, fx or Pin(sv.cam, pan[k], tilt[k], fov[k], (W, H)), tt[k], s.extra["ov_alpha"][k])
                # replays in front of the live game
                while ins and ins[0][0] <= k_all:
                    k0_, rs, cam = ins.pop(0)
                    rt = rs.a + np.arange(rs.n) * rs.speed / fps
                    active.append([k0_, rs, cam(rt), src.frames(rs.a, rs.n, rs.speed, fps)])
                for ac in list(active):
                    j = k_all - ac[0]
                    rimg = next(ac[3], None)
                    if rimg is None or j >= ac[1].n:
                        active.remove(ac)
                        continue
                    p_, t_, f_ = ac[2]
                    view = compose_inset(view, src.view(rimg, p_[j], t_[j], f_[j], (W, H), at=ac[1].a), replay_layout, j,
                                         ac[1].n, fps)
                # white dip between clips
                wv = 0.0
                if nf and first_of_clip and i > 0 and k < nf:
                    wv = 1 - k / nf
                if nf and last_of_clip and i < len(segs) - 1 and k >= s.n - nf:
                    wv = max(wv, (k - (s.n - nf) + 1) / nf)
                if wv > 0:
                    wv = wv * wv * (3 - 2 * wv)
                    view = cv2.addWeighted(view, 1 - wv, np.full_like(view, 255), wv, 0)
                rgb = ov.draw(np.ascontiguousarray(view[:, :, ::-1]), k_all / fps)
                if still:                               # one picture (the clip editor's check)
                    cv2.imwrite(str(dest), np.ascontiguousarray(rgb[:, :, ::-1]))
                    return Path(dest)
                w.write(np.ascontiguousarray(rgb[:, :, ::-1]))
                k_all += 1
                if k_all % 500 == 0:
                    log(f"  {k_all}/{total} frames")
    add_sound(game, out, segs, fps, dfps, replay_sound, gs)
    log(f"saved {out} ({total / fps:.0f} s)")
    return out


def params_for(size):
    """the automatic camera's limits per output shape (horizontal fov, degrees)"""
    W, H = size
    if H / W > 1.5:
        return Params(size=size, min_fov=28.0, max_fov=48.0, top_bias=0.5)
    if W / H < 1.5:                                  # 1:1, 4:5: as tall a picture as 16:9 shows
        return Params(size=size, min_fov=34.0 * W / H, max_fov=56.0 * W / H, top_bias=0.35)
    return Params(size=size)


def overlay_painters(game, segs, srcs, size, fps, log=print):
    """0.5.0: per clip with tactics overlays / board, a painter (tactics.Painter) and the overlays'
    fade per output frame of its live segments (seg.extra["ov_alpha"])"""
    from .tactics import Painter, ramp
    out = {}
    for ci in sorted({s.clip for s in segs}):
        live = [s for s in segs if s.clip == ci and s.kind == "live"]
        c = live[0].extra.get("clip") if live else None
        if c:                       # the lower thirds are drawn by the engine, not the tactics painter
            c = dict(c, overlays=[o for o in c.get("overlays") or [] if o.get("type") != "lower"])
        if not c or not (c.get("overlays") or c.get("board") in ("inset", "board")):
            continue
        sv = srcs[live[0].extra["cam_key"]]
        if sv.cam is None or sv.alt:
            log(f"clip {ci + 1}: tactics overlays need the main camera's original: left out")
            continue
        a, b = min(s.a for s in live), max(s.b for s in live)
        p = Painter(game, sv.cam, c, size, a, b, off=sv.sync(a), grade=sv.grade, log=log)
        tt = np.concatenate([s.a + np.arange(s.n) * s.speed / fps for s in live])
        fade = max(1, int(p.S["fade"] * fps))
        al = np.stack([ramp([o["from"] - 1e-6 <= t <= o["to"] + 1e-6 for t in tt], fade) for o in p.ovs], 1) \
            if p.ovs else np.zeros((len(tt), 0))
        k = 0
        for s in live:
            s.extra["ov_alpha"] = al[k:k + s.n]
            k += s.n
        out[ci] = p
    return out


def compose_inset(live, rep, layout, j, n, fps):
    """the replay in front of the live game: inset = big, centered, the live picture dimmed
    behind; corner = smaller, bottom right. Eased in / out over 0.3 s."""
    H, W = live.shape[:2]
    e = min(1.0, j / (0.3 * fps), (n - 1 - j) / (0.3 * fps))
    e = max(0.0, e) ** 2 * (3 - 2 * max(0.0, e))
    s = 0.72 if layout == "inset" else 0.42
    w, h = int(W * s), int(H * s)
    small = cv2.resize(rep, (w, h), interpolation=cv2.INTER_AREA)
    out = live
    if layout == "inset":
        out = cv2.addWeighted(live, 1 - 0.55 * e, np.zeros_like(live), 0.55 * e, 0)
        x, y = (W - w) // 2, (H - h) // 2 + int(30 * (1 - e))
    else:
        x, y = W - w - 32, H - h - 32 + int(30 * (1 - e))
    b = 4
    roi = out[y - b:y + h + b, x - b:x + w + b]
    framed = np.full_like(roi, 255)
    framed[b:-b, b:-b] = small
    out[y - b:y + h + b, x - b:x + w + b] = cv2.addWeighted(roi, 1 - e, framed, e, 0)
    return out


# ---------------------------------------------------------------------------- sound

def atempo(sp):
    """ffmpeg filter for speed sp (atempo takes 0.5..2 per stage; old portrait_render.atempo)"""
    if sp >= 1:
        return "anull"
    st = []
    while sp < 0.5:
        st.append("atempo=0.5")
        sp /= 0.5
    st.append(f"atempo={sp:.6f}")
    return ",".join(st)


def add_sound(game, out, segs, fps, dfps, replay_sound, gs):
    """the game sound per segment: real time as recorded; replays per replay_sound; slow motion
    inside a clip slowed (silent with replay_sound "off"), freeze frames silent"""
    srcp = game.path("video")
    if not ffmpeg.probe(srcp)["audio"]:
        return
    parts = []
    last_live_end = None
    for j, s in enumerate(segs):
        dur = s.n / fps
        fmt = "aresample=48000,aformat=channel_layouts=stereo"
        rsound = s.extra.get("sound") or replay_sound     # 0.5.3: per clip's replay
        if s.kind == "live" and (s.hold or (s.speed < 0.999 and s.extra.get("quiet", replay_sound == "off"))):
            parts.append(f"aevalsrc=0:c=stereo:s=48000:d={dur:.4f}[a{j}]")
            last_live_end = s.b
        elif s.kind == "live" and s.speed < 0.999:
            parts.append(f"[1:a:0]atrim=start={s.a:.4f}:end={s.b:.4f},asetpts=PTS-STARTPTS,{atempo(s.speed)},"
                         f"{fmt},apad,atrim=end={dur:.4f}[a{j}]")
            last_live_end = s.b
        elif s.kind == "live":
            parts.append(f"[1:a:0]atrim=start={s.a:.4f}:end={s.b:.4f},asetpts=PTS-STARTPTS,{fmt},"
                         f"apad,atrim=end={dur:.4f}[a{j}]")
            last_live_end = s.b
        elif rsound == "slowed":
            parts.append(f"[1:a:0]atrim=start={s.a:.4f}:end={s.b:.4f},asetpts=PTS-STARTPTS,{atempo(s.speed)},"
                         f"{fmt},apad,atrim=end={dur:.4f}[a{j}]")
        elif rsound == "continue" and last_live_end is not None:
            parts.append(f"[1:a:0]atrim=start={last_live_end:.4f}:end={last_live_end + dur:.4f},"
                         f"asetpts=PTS-STARTPTS,{fmt},apad,atrim=end={dur:.4f}[a{j}]")
            last_live_end += dur
        else:
            parts.append(f"aevalsrc=0:c=stereo:s=48000:d={dur:.4f}[a{j}]")
    fc = ";".join(parts) + ";" + "".join(f"[a{j}]" for j in range(len(segs))) + \
        f"concat=n={len(segs)}:v=0:a=1[aout]"
    tmp = out.with_name(out.stem + ".sound" + out.suffix)
    ffmpeg.run(["-i", str(out), "-i", str(srcp), "-filter_complex", fc, "-map", "0:v:0", "-map", "[aout]",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", str(tmp)])
    tmp.replace(out)


# ---------------------------------------------------------------------------- exports

def reel_segs(game, gs, clips, replay=True, slowmo=None, lower_third_at="goal", scorer=True):
    segs = []
    for ci, c in enumerate(clips):
        gi = clip_goal(c, gs)
        lt = None
        if scorer and c.get("lower", True):
            n = c.get("scorer")
            if n:
                names = {k: v for k, v in gs.scorer.values()}
                lt = (str(n), names.get(str(n), ""))
            elif gi is not None and gi in gs.scorer:
                lt = gs.scorer[gi]
        live = Seg(ci, "live", c["start"], c["end"], keys=c.get("keys"), stop=c.get("stop"))
        if c.get("camera") == "main" or is_extra(c.get("camera")):     # #40: camera per clip (any extra one)
            live.extra["camera"] = c["camera"]
        segs.append(live)
        tg = gs.goal_frames()[gi] / gs.fps + 1.0 if gi is not None else None
        if lt and lower_third_at in ("goal", "whole"):
            if lower_third_at == "whole" or tg is None:
                live.lower = lt
            else:   # from 1 s after the goal on, running on through the replay
                live.lower, live.lower_at = lt, (tg, c["end"])
        if replay and c.get("replay"):
            a, b = c["replay"]
            rs = Seg(ci, "replay", a, b, speed=slowmo or c.get("speed") or 0.5, keys=c.get("keys"),
                     stop=c.get("stop"), state_t=c["end"])
            rc = c.get("replay_camera") or c.get("camera")
            if rc == "main" or is_extra(rc):              # #40: replay from another angle
                rs.extra["camera"] = rc
            if lt and (lower_third_at in ("replay", "whole") or (lower_third_at == "goal" and tg is not None
                                                                   and tg < c["end"])):
                rs.lower = lt
            segs.append(rs)
    return segs


# ---------------------------------------------------------------------------- 0.5.0: one clip list

def lower_of(c, gi, gs, scorer=True):
    """(number, name) of the clip's lower third, or None"""
    if not scorer or c.get("lower", True) is False:
        return None
    n = c.get("scorer")
    if n:
        names = {k: v for k, v in gs.scorer.values()}
        return str(n), names.get(str(n), "")
    return gs.scorer.get(gi) if gi is not None else None


def clip_segs(game, gs, clips, fmt="16:9", replay=True, slowmo=None, lower_third_at=None, scorer=True):
    """segments of clips of the one clip list (core.clipset) in one output format: the clip's own
    time (slow-motion stretches, freeze frames), then its replay. 0.5.3: the lower thirds are the
    clip's "lower" overlays (name + number from the roster, or a text); lower_third_at / scorer
    are no longer used"""
    from ..core import clipset
    roster = getattr(gs, "roster", {})
    segs = []
    for ci, c in enumerate(clips):
        gi = clip_goal(c, gs)
        fr = clipset.framing(c, fmt)
        cam = fr["camera"]
        stop = gs.goal_frames()[gi] / gs.fps if gi is not None else float(c["end"])
        base = {"clip": c, "mode": fr["mode"], "lang": c.get("lang") or "none", "keys_cam": cam or "main"}
        if c.get("scoreboard") is False:
            base["no_sb"] = True
        lw, lw_rep = [], []
        for oi, o in enumerate(c.get("overlays") or []):
            if o.get("type") != "lower":
                continue
            lt = (None, o["text"]) if o.get("text") is not None and not o.get("player") else \
                (str(o.get("player") or ""), roster.get(str(o.get("player") or ""), ""))
            if not (lt[0] or lt[1]):
                continue
            lw.append(((ci, oi), lt, float(o["from"]), float(o["to"])))
            if o.get("replay"):
                lw_rep.append(((ci, oi), lt, -1e9, 1e9))
        for p in clipset.pieces(c):
            if p[0] == "hold":
                sg = Seg(ci, "live", p[1], p[1], speed=0.0, keys=fr["keys"], stop=stop, hold=p[2])
            else:
                sg = Seg(ci, "live", p[1], p[2], speed=p[3], keys=fr["keys"], stop=stop)
                sg.extra["quiet"] = bool(p[4])
            sg.extra.update(base)
            sg.extra["lowers"] = lw
            if cam:
                sg.extra["camera"] = cam
            segs.append(sg)
        rp = c.get("replay")
        if replay and rp:
            rs = Seg(ci, "replay", float(rp["a"]), float(rp["b"]), speed=slowmo or rp.get("speed") or 0.5,
                     keys=fr["keys"], stop=stop, state_t=float(c["end"]))
            rs.extra.update(base)
            rs.extra["mode"] = fr["mode"]
            rs.extra["lowers"] = lw_rep
            if c.get("replay_scoreboard") is False:     # 0.5.4: per clip
                rs.extra["no_sb"] = True
            if rp.get("sound"):
                rs.extra["sound"] = rp["sound"]
            rc = c.get("replay_camera") or cam
            if rc:
                rs.extra["camera"] = rc
            segs.append(rs)
    return segs


def unified(c, gs=None):
    """any clip (0.5.x, a 0.4.0 highlight clip, a tactics clip spec) in the current shape"""
    from ..core import clipset
    if "length" in c:
        raise ValueError("tactics clip spec: convert with clipset.from_tactics(game, spec)")
    if not ("framing" in c or "slow" in c or isinstance(c.get("replay"), dict)):
        c = clipset.from_legacy(c)
    return clipset.clean(clipset.upgrade(c, gs))


def _render_clips(game, gs, clips, dest, fmt, scoreboard=True, scorer=True, lower_third_at=None, slowmo=None,
                  replay_sound=None, replay_scoreboard="stay", transition="flash", quality="web", fps=50, log=print):
    from ..core import clipset
    replay_sound = replay_sound or "continue"      # clips without their own replay sound (0.4.0 data files)
    auto = [i + 1 for i, c in enumerate(clips) if fmt != "16:9" and clipset.framing(c, fmt)["mode"] == "auto"]
    if auto:
        log(f"no {fmt} keyframes in clip{'s' if len(auto) > 1 else ''} {', '.join(map(str, auto))}: automatic camera")
    segs = clip_segs(game, gs, clips, fmt, True, slowmo, lower_third_at, scorer)
    return render(game, segs, dest, size=clipset.FORMATS[fmt], fps=fps, scoreboard=scoreboard,
                  replay_sound=replay_sound, replay_scoreboard=replay_scoreboard, transition=transition,
                  quality=quality, log=log)


def highlights(game, dest, format="16:9", scoreboard=True, scorer=True, lower_third_at=None, slowmo=None,
               replay_sound=None, replay_scoreboard="stay", transition="flash", quality="web", fps=50,
               log=print, clips=None, **_):
    """the highlight reel in any format: the clips switched on for the reel, each with its own
    time, then its replay; clips: the reel's clips (a data file of the low data mode)"""
    from ..core import clipset
    fmt = clipset.fmt_of(format)
    gs = GameState(game)
    if clips is None:
        clips = [c for c in clipset.load(game, gs)[0] if c.get("reel", True)]
    else:
        clips = [unified(c, gs) for c in clips]
    if not clips:
        raise ValueError("no clip is in the highlight reel (Clips: switch on 'In the reel')")
    return _render_clips(game, gs, clips, dest, fmt, scoreboard, scorer, lower_third_at, slowmo, replay_sound,
                         replay_scoreboard, transition, quality, fps, log)


def single_clip(game, dest, index=0, format="16:9", scoreboard=True, scorer=True, lower_third_at=None,
                slowmo=None, replay_sound=None, quality="web", fps=50, log=print, clip=None, **_):
    """one clip of the list (index or id) in any format, or the clip given (a data file)"""
    from ..core import clipset
    fmt = clipset.fmt_of(format)
    gs = GameState(game)
    if clip is None:
        clips = clipset.load(game, gs)[0]
        hit = [c for c in clips if c.get("id") == index]
        if not hit:
            if not str(index).isdigit() or not 0 <= int(index) < len(clips):
                raise ValueError(f"there is no clip {index} (the list has {len(clips)})")
            hit = [clips[int(index)]]
        clip = hit[0]
    else:
        clip = unified(clip, gs)
    d = Path(dest)
    if d.suffix.lower() != ".mp4":
        d = d / f"{clip.get('name') or 'clip'}.mp4"
    return _render_clips(game, gs, [clip], d, fmt, scoreboard, scorer, lower_third_at, slowmo, replay_sound,
                         quality=quality, fps=fps, log=log)


def still(game, clip, fmt, t, dest, log=print):
    """one picture of a clip at game-video second t, as the export draws it (no scoreboard)"""
    from ..core import clipset
    fmt = clipset.fmt_of(fmt)
    gs = GameState(game)
    c = dict(unified(clip), start=float(t), end=float(t) + 0.04, slow=[], freeze=[], replay=None)
    segs = clip_segs(game, gs, [c], fmt, False, None, "goal", False)
    return render(game, segs, dest, size=clipset.FORMATS[fmt], fps=25, scoreboard=False, still=True, log=log)


def horizontal(game, dest, scoreboard=True, scorer=True, lower_third_at="goal", slowmo=None,
               replay_sound="continue", replay_scoreboard="stay", transition="flash", quality="web",
               fps=50, log=print, clips=None, **_):
    """the 16:9 highlight reel (0.4.0 name)"""
    return highlights(game, dest, "16:9", scoreboard, scorer, lower_third_at, slowmo, replay_sound,
                      replay_scoreboard, transition, quality, fps, log, clips)


def vertical(game, dest, scorer=True, lower_third_at="whole", slowmo=None, replay_sound="slowed",
             replay_scoreboard="stay", transition="flash", quality="web", fps=50, log=print, **_):
    """the 9:16 highlight reel (0.4.0 name): scoreboard centered near the top, lower third with the
    scorer during the whole clip, sound of the replay slowed"""
    return highlights(game, dest, "9:16", True, scorer, lower_third_at, slowmo, replay_sound,
                      replay_scoreboard, transition, quality, fps, log)


def framing_view(game):
    """the view the vertical framing keyframes are set on: "alt" (the second camera's fisheye video)
    or "main". edit/portrait.json says it ("view"); older files: the second camera whenever its
    files are there (the old portrait tools' rule)"""
    has_alt = extra_ready(game, "alt")
    if game.exists("portrait"):
        v = json.loads(game.path("portrait").read_text(encoding="utf-8")).get("view")
        if v == "main" or is_extra(v):
            return v if cam_ok(game, v) else "main"
    return "alt" if has_alt else "main"


def single(game, dest, index=0, scoreboard=True, slowmo=None, format="horizontal", replay_sound="continue",
           quality="web", fps=50, log=print, clip=None, **_):
    """one clip (0.4.0 name; format horizontal / vertical or 16:9 / 9:16 / 1:1 / 4:5)"""
    return single_clip(game, dest, index, format, scoreboard, True, None, slowmo, replay_sound, quality, fps,
                       log, clip)


def period_segs(gs, test=None):
    """one live seg per period: the scoreboard from SB_BEFORE s before the clock starts to
    SB_AFTER s after it ends, EXTRA s of video around that; test = (head s) for quick checks"""
    dfps = gs.fps
    segs = []
    for i, (a, b) in enumerate(gs.periods):
        s0 = a / dfps - SB_BEFORE - EXTRA
        s1 = b / dfps + SB_AFTER + EXTRA
        if test:
            s1 = min(s1, s0 + test)
        segs.append(Seg(i, "live", round(s0 * dfps) / dfps, round(s1 * dfps) / dfps))
    return segs


def rest_weight(gs, ramp=3.0):
    pspan = gs.periods

    def w(fr_):
        out = np.zeros(len(fr_))
        rp = ramp * gs.fps
        for a, b in pspan:
            u = np.clip(np.minimum((fr_ - (a - rp)) / rp, ((b + rp) - fr_) / rp), 0, 1)
            out = np.maximum(out, u * u * (3 - 2 * u))
        return out
    return w


def _full(game, dest, gs, scoreboard, quality, fps, replays, replay_layout, test, log, window=None,
          camera="main", follow="players"):
    segs = period_segs(gs, test)
    pers = list(gs.periods)
    if is_extra(camera):    # keep each stretch inside one recording piece of the extra camera
        from ..core.layout import CamView
        rig = AltRig(CamView(game, camera))
        keep = []
        for s, pr in zip(segs, pers):
            ab = rig.cut(s.a, s.b, gs.fps)
            if ab is None:
                log(f"period {s.clip + 1}: the extra camera did not record it; left out")
                continue
            if ab != (s.a, s.b):
                log(f"period {s.clip + 1}: {s.a:.1f}-{s.b:.1f} s cut to {ab[0]:.1f}-{ab[1]:.1f} s "
                    f"(the extra camera did not record the rest)")
            s.a, s.b = ab
            keep.append((s, pr))
        segs, pers = [k[0] for k in keep], [k[1] for k in keep]
    if window:              # tests: only this stretch (game-video seconds)
        keep = []
        for s, pr in zip(segs, pers):
            a, b = max(s.a, window[0]), min(s.b, window[1])
            if b > a:
                s.a, s.b = a, b
                keep.append((s, pr))
        segs, pers = [k[0] for k in keep], [k[1] for k in keep]
    for s in segs:
        s.extra["rest"] = rest_weight(gs)
    # scoreboard windows in output seconds
    win, t = [], 0.0
    for s, (a, b) in zip(segs, pers):
        n = round((s.b - s.a) * fps)
        win.append((t + max(0.3, a / gs.fps - SB_BEFORE - s.a), t + min(n / fps - 0.4, b / gs.fps + SB_AFTER - s.a)))
        t += n / fps
    inset = []
    if replays:
        clips = in_reel(all_clips(game, gs))
        t = 0.0
        offs = []
        for s in segs:
            offs.append((s.a, s.b, t))
            t += round((s.b - s.a) * fps) / fps
        for c in clips:
            if not c.get("replay"):
                continue
            gi = clip_goal(c, gs)
            # starts when the score has changed (goal + FULL_GOAL_DELAY), else right after the clip
            at = (gs.goal_frames()[gi] / gs.fps + FULL_GOAL_DELAY + 0.5) if gi is not None else c["end"]
            for a, b, t0 in offs:
                if a <= at < b:
                    inset.append((t0 + at - a, Seg(-1, "replay", c["replay"][0], c["replay"][1],
                                                   speed=c.get("speed") or 0.5)))
    if is_extra(camera):    # replays only where the extra camera recorded them
        inset = [(t0, rs) for t0, rs in inset if rig.piece(rs.a)[0] is not None and rig.piece(rs.b)[0] is not None]
    out = render(game, segs, dest, fps=fps, scoreboard=scoreboard, quality=quality, sb_windows=win,
                 goal_delay=FULL_GOAL_DELAY, replays_inset=inset, replay_layout=replay_layout, transition="flash", camera=camera,
                 follow=follow, log=log)
    if not window and not test:     # #27: the cut as rendered, for the Game Center's video time map
        res, v = [], 0.0
        for sg in segs:
            d = round((sg.b - sg.a) * fps) / fps
            res.append([round(v, 4), round(sg.a, 4), round(d, 4)])
            v += d
        from ..core.layout import write_json
        write_json(game.path("fullgame"), {"segments": res, "source": "full-game export", "camera": camera})
        if not replays:      # the tactics editor shows it (0.3.1)
            try:
                game.link("fullgame_video", dest)
            except Exception:      # noqa: BLE001
                pass
        log(f"cut written to {game.path('fullgame').name} (the Game Center file uses it)")
    return out


def use_alt(game, camera=None):
    """the second camera is used when asked for (camera="alt"), or by default when the game's
    settings say so (alt.use) and its three files are there"""
    if camera == "main" or is_extra(camera):
        return camera
    from ..core.layout import CamView, extra_cameras
    for c in extra_cameras(game):        # the first extra camera set to be used in the full game
        if (CamView(game, c["id"]).settings().get("alt") or {}).get("use") and extra_ready(game, c["id"]):
            return c["id"]
    return "main"


def full_game(game, dest, follow="players", scoreboard=True, quality="web", fps=25, test=None, window=None,
              camera=None, log=print, **_):
    return _full(game, dest, GameState(game), scoreboard, quality, fps, False, "inset", test, log, window,
                 use_alt(game, camera), follow)


def full_game_replays(game, dest, follow="players", scoreboard=True, replay_layout="inset", quality="web",
                      fps=25, test=None, window=None, camera=None, log=print, **_):
    return _full(game, dest, GameState(game), scoreboard, quality, fps, True, replay_layout, test, log, window,
                 use_alt(game, camera), follow)
