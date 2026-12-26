"""Tracking (port of track.py, functions verbatim): ByteTrack per period on the detections with
feet on the rink, jersey color groups, then shadow tracks removed, color jumps cut, close
encounters checked with the jersey colors, breaks stitched. Writes the tracks, the audit of every
decision and the color groups (tracking/color_groups.json / .png).

    run(game, limit=None, **options)   options = the old command-line flags (margin, color_diff, ...)
"""
import json
import warnings
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
import supervision as sv  # noqa: E402

DEFAULTS = dict(colors=True, margin=1.0, margin_front=0.3, front_zone=2.0, min_height=0.5, min_conf=0.1,
                activation=0.25, lost_buffer=1.5, match=0.8, min_frames=3, color_groups=4, encounter=0.3,
                color_diff=15, stitch_gap=2.0, shadow_share=0.8, jump_color=30, fix_swaps=False, no_cut=False)



def load_rink(path):
    with open(path) as f:
        d = json.load(f)
    return np.array(d["H_px_to_m"], float), d["rink_size_m"]


def px_to_m(H, x, y):
    pts = np.stack([x, y], axis=1).reshape(-1, 1, 2).astype(np.float64)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def stem(path):
    for ext in (".csv.gz", ".csv"):
        if path.endswith(ext):
            return path[: -len(ext)]
    return path


# ---------------------------------------------------------------- colors

WEIGHTS = np.array([0.5, 1.0, 1.0], np.float32)  # lightness counts less than hue


def cluster_colors(lab, k):
    """k-means on Lab colors; returns centers (unweighted Lab)."""
    data = (lab * WEIGHTS).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
    _, labels, centers = cv2.kmeans(data, k, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    return centers / WEIGHTS


def assign_colors(lab, centers):
    d = ((lab[:, None, :] - centers[None, :, :]) * WEIGHTS) ** 2
    return d.sum(axis=2).argmin(axis=1)


def save_swatch(centers, counts, path):
    k = len(centers)
    img = np.full((140, 150 * k, 3), 255, np.uint8)
    lab = np.clip(centers, 0, 255).astype(np.uint8).reshape(1, k, 3)
    bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)[0]
    for i in range(k):
        cv2.rectangle(img, (150 * i + 10, 10), (150 * i + 140, 100),
                      tuple(int(v) for v in bgr[i]), -1)
        cv2.putText(img, f"group {i}", (150 * i + 12, 118), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(img, f"{counts[i]:.0%}", (150 * i + 12, 134),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(path, img)


def majority(colors, min_share):
    """Dominant color group of a set of detections, or -1 if unclear."""
    c = colors[colors >= 0]
    if len(c) < 5:
        return -1
    vals, cnt = np.unique(c, return_counts=True)
    j = cnt.argmax()
    return int(vals[j]) if cnt[j] / len(c) >= min_share else -1


# ---------------------------------------------------------------- encounters

def color_dist(c1, c2):
    """Distance between two Lab colors (lightness counts half)."""
    if c1 is None or c2 is None:
        return None
    return float(np.sqrt((((c1 - c2) * WEIGHTS) ** 2).sum()))


class Tracks:
    """Track rows with fast lookups by current ID; rows are in frame order."""

    def __init__(self, tr):
        self.tr = tr
        self.frame = tr.frame.to_numpy()
        self.tid = tr.track_id.to_numpy().copy()
        self.lab = tr[["L", "a", "b"]].to_numpy(float)
        self.xy = tr[["x_m", "y_m"]].to_numpy(float)
        self.rows = {int(k): v for k, v in tr.groupby("track_id").indices.items()}
        self.orig_rows = {k: v.copy() for k, v in self.rows.items()}
        self.next_id = int(self.tid.max()) + 1
        self.cut_end, self.cut_start = {}, {}  # frame of the cut that ended/started a track

    def window(self, t, lo, hi):
        """Rows of track t with lo <= frame < hi."""
        r = self.rows.get(t)
        if r is None or len(r) == 0:
            return np.array([], int)
        f = self.frame[r]
        return r[np.searchsorted(f, lo):np.searchsorted(f, hi)]

    def color(self, rows, min_n=5):
        c = self.lab[rows]
        c = c[~np.isnan(c[:, 0])]
        return np.median(c, axis=0) if len(c) >= min_n else None

    def current_id(self, orig, f):
        r = self.orig_rows[orig]
        k = np.searchsorted(self.frame[r], f)
        if k < len(r) and self.frame[r[k]] == f:
            return int(self.tid[r[k]])
        return None

    def split_after(self, t, f, new_id=None):
        """Rows of t after frame f get a new ID; returns that ID."""
        r = self.rows[t]
        later = self.frame[r] > f
        if not later.any():
            return None
        new_id = self.next_id if new_id is None else new_id
        self.next_id = max(self.next_id, new_id + 1)
        self.tid[r[later]] = new_id
        self.rows[t] = r[~later]
        self.rows[new_id] = np.sort(np.r_[self.rows.get(new_id, np.array([], int)), r[later]])
        self.cut_end[t], self.cut_start[new_id] = f, f
        return new_id

    def swap_after(self, a, b, f):
        ra, rb = self.rows[a], self.rows[b]
        la, lb = self.frame[ra] > f, self.frame[rb] > f
        self.tid[ra[la]], self.tid[rb[lb]] = b, a
        self.rows[a] = np.sort(np.r_[ra[~la], rb[lb]])
        self.rows[b] = np.sort(np.r_[rb[~lb], ra[la]])

    def swap_rows(self, row_a, row_b, a, b):
        self.tid[row_a], self.tid[row_b] = b, a
        self.rows[a] = np.sort(np.r_[self.rows[a][self.rows[a] != row_a], row_b])
        self.rows[b] = np.sort(np.r_[self.rows[b][self.rows[b] != row_b], row_a])

    def merge(self, a, b):
        """Append track b to track a."""
        self.tid[self.rows[b]] = a
        self.rows[a] = np.sort(np.r_[self.rows[a], self.rows[b]])
        del self.rows[b]

    def result(self):
        out = self.tr.copy()
        out["track_id"] = self.tid
        return out


def find_encounters(tr, min_iou, join_gap):
    """List of (frame_start, frame_end, id_a, id_b) where two tracks' boxes overlap."""
    hits = {}
    for f, g in tr.groupby("frame"):
        if len(g) < 2:
            continue
        b = g[["x1", "y1", "x2", "y2"]].to_numpy()
        ids = g.track_id.to_numpy()
        x1 = np.maximum(b[:, None, 0], b[None, :, 0])
        y1 = np.maximum(b[:, None, 1], b[None, :, 1])
        x2 = np.minimum(b[:, None, 2], b[None, :, 2])
        y2 = np.minimum(b[:, None, 3], b[None, :, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        iou = inter / (area[:, None] + area[None, :] - inter)
        ii, jj = np.where(np.triu(iou >= min_iou, 1))
        for i, j in zip(ii, jj):
            key = (min(ids[i], ids[j]), max(ids[i], ids[j]))
            hits.setdefault(key, []).append(f)
    enc = []
    for (a, b), frames in hits.items():
        frames = np.array(sorted(frames))
        breaks = np.where(np.diff(frames) > join_gap)[0]
        starts = np.r_[frames[0], frames[breaks + 1]]
        ends = np.r_[frames[breaks], frames[-1]]
        enc.extend((int(s), int(e), int(a), int(b)) for s, e in zip(starts, ends))
    return sorted(enc)


def find_shadows(tr, min_inside=0.7, max_feet=1.0, share=0.8):
    """Tracks that spend >= `share` of their frames with their box (or the
    other one's) >= `min_inside` inside the box of one longer track, feet less
    than `max_feet` meters apart: the same person detected twice.
    Returns {shadow track: host track}."""
    hits = {}
    for f, g in tr.groupby("frame"):
        if len(g) < 2:
            continue
        b = g[["x1", "y1", "x2", "y2"]].to_numpy()
        xy = g[["x_m", "y_m"]].to_numpy()
        ids = g.track_id.to_numpy()
        x1 = np.maximum(b[:, None, 0], b[None, :, 0])
        y1 = np.maximum(b[:, None, 1], b[None, :, 1])
        x2 = np.minimum(b[:, None, 2], b[None, :, 2])
        y2 = np.minimum(b[:, None, 3], b[None, :, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        inside = inter / np.minimum(area[:, None], area[None, :])
        feet = np.linalg.norm(xy[:, None] - xy[None, :], axis=2)
        ii, jj = np.where(np.triu((inside >= min_inside) & (feet < max_feet), 1))
        for i, j in zip(ii, jj):
            hits[(ids[i], ids[j])] = hits.get((ids[i], ids[j]), 0) + 1
            hits[(ids[j], ids[i])] = hits.get((ids[j], ids[i]), 0) + 1
    life = tr.groupby("track_id").size().to_dict()
    best = {}
    for (t, u), n in hits.items():
        if n >= share * life[t] and (life[t], t) < (life[u], u):
            if t not in best or n > best[t][0]:
                best[t] = (n, u)
    shadows = {t: u for t, (n, u) in best.items()}
    # a host that is itself a shadow: point to the final host
    for t in shadows:
        seen = {t}
        while shadows[t] in shadows and shadows[t] not in seen:
            seen.add(shadows[t])
            shadows[t] = shadows[shadows[t]]
    return shadows


def cut_color_jumps(T, thr, window=None, min_gap=2, audit=None):
    """Cut a track where it resumes after a gap of >= min_gap frames with a
    clearly different jersey color (median of `window` frames before / after,
    default 1 s)."""
    window = window or FPS
    n = 0
    for t in list(T.rows):
        r = T.rows[t]
        fr = T.frame[r]
        points = []
        for k in np.where(np.diff(fr) >= min_gap)[0]:
            d = color_dist(T.color(r[max(0, k + 1 - window):k + 1]),
                           T.color(r[k + 1:k + 1 + window]))
            if d is not None and d >= thr:
                points.append((int(fr[k]), d))
        cur = t
        for f, d in points:
            if audit is not None:
                audit.append(dict(kind="jump", reason="", s=f, e=f, dist=d,
                                  A=T.window(cur, f + 1 - window, f + 1 + window),
                                  B=np.array([], int)))
            cur = T.split_after(cur, f)
            n += 1
    return n


def resolve_encounters(T, enc, window, thr, audit=None, fix_swaps=False):
    """At each encounter compare jersey colors before and after:
    clearly different and unchanged -> keep; clearly swapped -> cut (or swap
    back with fix_swaps);
    similar (teammates) or unclear -> cut both tracks after the encounter.
    Each decision is appended to `audit`: the rows that follow each player
    through the encounter (for a cut: as the tracker had linked them)."""
    stats = {"kept": 0, "swapped": 0, "cut": 0, "ended": 0}

    def log(kind, reason, d):
        if audit is not None:
            audit.append(dict(kind=kind, reason=reason, s=s, e=e, dist=d,
                              A=T.window(a, s - window, e + 1 + window),
                              B=T.window(b, s - window, e + 1 + window)))

    dists = []
    for s, e, oa, ob in enc:
        a, b = T.current_id(oa, e), T.current_id(ob, e)
        if a is None or b is None or a == b:
            continue
        pre_a, pre_b = T.color(T.window(a, s - window, s)), T.color(T.window(b, s - window, s))
        post_a = T.color(T.window(a, e + 1, e + 1 + window))
        post_b = T.color(T.window(b, e + 1, e + 1 + window))
        if len(T.window(a, e + 1, 10**9)) == 0 and len(T.window(b, e + 1, 10**9)) == 0:
            stats["ended"] += 1
            continue
        d_ab = color_dist(pre_a, pre_b)
        if d_ab is not None:
            dists.append(d_ab)
        if d_ab is not None and d_ab >= thr:
            # fix single frames inside the encounter where the boxes are swapped
            for f in range(s, e + 1):
                ra, rb = T.window(a, f, f + 1), T.window(b, f, f + 1)
                if len(ra) == 1 and len(rb) == 1:
                    ca, cb = T.color(ra, 1), T.color(rb, 1)
                    if ca is not None and cb is not None:
                        keep = color_dist(ca, pre_a) + color_dist(cb, pre_b)
                        swap = color_dist(ca, pre_b) + color_dist(cb, pre_a)
                        if swap + thr / 2 < keep:
                            T.swap_rows(ra[0], rb[0], a, b)
            # decide for the time after the encounter (also if only one continues)
            keep = swap = 0.0
            known = False
            if post_a is not None:
                keep += color_dist(post_a, pre_a)
                swap += color_dist(post_a, pre_b)
                known = True
            if post_b is not None:
                keep += color_dist(post_b, pre_b)
                swap += color_dist(post_b, pre_a)
                known = True
            if known and keep + thr / 2 < swap:
                stats["kept"] += 1
                log("kept", "", d_ab)
                continue
            if known and swap + thr / 2 < keep:
                stats["swapped"] += 1
                if fix_swaps:
                    T.swap_after(a, b, e)
                    log("swapped", "", d_ab)
                    continue
                log("cut", "swapped", d_ab)
                T.split_after(a, e)
                T.split_after(b, e)
                continue
        log("cut", "similar" if d_ab is not None and d_ab < thr else "unclear", d_ab)
        T.split_after(a, e)
        T.split_after(b, e)
        stats["cut"] += 1
    return stats, np.array(dists)


def stitch(T, max_gap, thr, speed=8.0, slack=1.5, spread=2.0, margin=2.0, audit=None,
           window=None):
    """Join a track that ends with one that starts shortly after, when that
    candidate clearly fits best both ways: same jersey color, reachable, and
    closest to where the player was heading (extrapolated from the last half
    second). Ambiguous cases (e.g. two teammates after crossing) stay apart."""
    window = window or FPS   # frames for the jersey color at each end (1 s)
    half = round(FPS / 2)    # frames for the heading at each end (0.5 s)
    info = {}
    for t, r in T.rows.items():
        if len(r) == 0:
            continue
        rs, re = r[:half], r[-half:]
        dt_s = max(T.frame[rs[-1]] - T.frame[rs[0]], 1) / FPS
        dt_e = max(T.frame[re[-1]] - T.frame[re[0]], 1) / FPS
        info[t] = dict(s=int(T.frame[r[0]]), e=int(T.frame[r[-1]]),
                       ps=T.xy[r[0]], pe=T.xy[r[-1]],
                       vs=(T.xy[rs[-1]] - T.xy[rs[0]]) / dt_s,
                       ve=(T.xy[re[-1]] - T.xy[re[0]]) / dt_e,
                       cs=T.color(r[:window]), ce=T.color(r[-window:]))
    starts = sorted(info, key=lambda t: info[t]["s"])
    start_frames = np.array([info[t]["s"] for t in starts])
    succ, pred = {}, {}
    for t, I in info.items():
        lo = np.searchsorted(start_frames, I["e"] + 1)
        hi = np.searchsorted(start_frames, I["e"] + max_gap + 1)
        for u in starts[lo:hi]:
            if u == t:
                continue
            U = info[u]
            gap = (U["s"] - I["e"]) / FPS
            if np.linalg.norm(U["ps"] - I["pe"]) > slack + speed * gap:
                continue  # nobody runs that fast
            d = color_dist(I["ce"], U["cs"])
            if d is None or d >= thr:
                continue
            # how far each end is from where the other one was heading
            fwd = np.linalg.norm(U["ps"] - (I["pe"] + I["ve"] * gap))
            bwd = np.linalg.norm(I["pe"] - (U["ps"] - U["vs"] * gap))
            cost = (fwd + bwd) / 2
            if cost > slack + spread * gap:
                continue
            succ.setdefault(t, []).append((cost, u))
            pred.setdefault(u, []).append((cost, t))

    def clear_best(options):
        options = sorted(options)
        if len(options) == 1 or options[1][0] >= 2 * options[0][0] + margin:
            return options[0][1]
        return None

    pairs = []
    for t, opts in succ.items():
        u = clear_best(opts)
        # a cut means "not sure who this is": never bridge a cut end or start,
        # but such pieces still count as rivals that make a choice unclear
        if t in T.cut_end or u is None or u in T.cut_start:
            continue
        if clear_best(pred[u]) == t:
            pairs.append((t, u))
    head = {}
    for t, u in sorted(pairs, key=lambda p: info[p[0]]["e"]):
        h = head.get(t, t)
        if audit is not None:
            e, s = info[t]["e"], info[u]["s"]
            audit.append(dict(kind="stitch", reason="", s=e, e=s,
                              dist=color_dist(info[t]["ce"], info[u]["cs"]),
                              A=np.r_[T.window(h, e + 1 - window, e + 1),
                                      T.window(u, s, s + window)],
                              B=np.array([], int)))
        T.merge(h, u)
        head[u] = h
    return len(pairs)


# ---------------------------------------------------------------- main



def run(game, limit=None, dest=None, log=print, **options):
    from pathlib import Path
    from ..core.settings import game_fps
    global FPS
    args = SimpleNamespace(**{**DEFAULTS, **{k: v for k, v in options.items() if k in DEFAULTS}})
    args.colors = args.colors and game.exists("colors")
    FPS = game_fps(game)
    out_path = Path(dest) if dest else game.out("tracks")
    out_audit = out_path.with_name(out_path.name.replace(".csv.gz", "_audit.csv.gz")) if dest else game.out("tracks_audit")
    H, (L, W) = load_rink(game.path('rink'))
    periods = [(q["start_frame"], q["end_frame"]) for q in json.loads(game.path('periods').read_text(encoding='utf-8'))["periods"]]
    if limit:
        periods = [(a, min(b, a + limit)) for a, b in periods]

    log("reading detections ...")
    df = pd.read_csv(game.path('detections'))
    df["row"] = np.arange(len(df))
    n_all = len(df)
    df = df[df.conf >= args.min_conf].copy()
    feet = px_to_m(H, ((df.x1 + df.x2) / 2).to_numpy(), df.y2.to_numpy())
    df["x_m"], df["y_m"] = feet[:, 0], feet[:, 1]
    m = args.margin
    on = df.x_m.between(-m, L + m) & df.y_m.between(-args.margin_front, W + m)
    df = df[on].copy()
    log(f"{n_all} detections, {len(df)} with feet on the rink")

    # size check near the front boards (learned from boxes further inside)
    df["h"] = df.y2 - df.y1
    ref = df[(df.conf >= 0.5) & (df.y_m > args.front_zone)]
    bins = pd.cut(ref.y2, 20)
    med = ref.groupby(bins, observed=True).agg(y=("y2", "median"), h=("h", "median"),
                                               n=("h", "size"))
    med = med[med.n >= 20]
    if len(med) >= 3 and args.min_height > 0:
        a, b = np.polyfit(med.y, med.h, 1)
        short = (df.y_m < args.front_zone) & (df.h < args.min_height * (a * df.y2 + b))
        df = df[~short]
        log(f"dropped {int(short.sum())} head-only boxes near the front boards")
    df = df.drop(columns="h")

    # jersey colors
    df["color"] = -1
    groups_info = None
    if args.colors:
        col = pd.read_csv(game.path('colors'))
        df = df.merge(col, on="row", how="left")
        has = df.L.notna()
        lab = df.loc[has, ["L", "a", "b"]].to_numpy(np.float32)
        conf_ok = (df.loc[has, "conf"] >= 0.5).to_numpy()
        centers = cluster_colors(lab[conf_ok], args.color_groups)
        df.loc[has, "color"] = assign_colors(lab, centers)
        counts = df.loc[has, "color"].value_counts(normalize=True).reindex(
            range(args.color_groups), fill_value=0).to_numpy()
        swatch = str(out_audit.with_name('color_groups.png'))
        save_swatch(centers, counts, swatch)
        groups_info = {"centers_lab": centers.tolist(), "share": counts.tolist()}
        log(f"color groups: {', '.join(f'{c:.0%}' for c in counts)} (see {swatch})")
    else:
        df["L"] = df["a"] = df["b"] = np.nan

    # tracking
    groups = {f: g for f, g in df.groupby("frame")}
    cols = ["x1", "y1", "x2", "y2"]
    rows, id_offset = [], 0
    for pi, (a, b) in enumerate(periods):
        tracker = sv.ByteTrack(track_activation_threshold=args.activation,
                               # in frames at 30 fps; ByteTrack scales it by frame_rate / 30
                               lost_track_buffer=round(args.lost_buffer * 30),
                               minimum_matching_threshold=args.match,
                               frame_rate=FPS,
                               minimum_consecutive_frames=args.min_frames)
        max_id = 0
        for f in range(a, b):
            g = groups.get(f)
            if g is None:
                det = sv.Detections.empty()
            else:
                det = sv.Detections(xyxy=g[cols].to_numpy(np.float32),
                                    confidence=g.conf.to_numpy(np.float32),
                                    class_id=np.zeros(len(g), int),
                                    data={"color": g.color.to_numpy(int),
                                          "row": g.row.to_numpy(int),
                                          "lab": g[["L", "a", "b"]].to_numpy(float)})
            out = tracker.update_with_detections(det)
            if len(out):
                ids = out.tracker_id.astype(int)
                max_id = max(max_id, ids.max())
                feet = px_to_m(H, (out.xyxy[:, 0] + out.xyxy[:, 2]) / 2, out.xyxy[:, 3])
                colr = out.data["color"]
                drow = out.data["row"]
                lab = out.data["lab"]
                for k in range(len(out)):
                    x1, y1, x2, y2 = out.xyxy[k]
                    rows.append((f, ids[k] + id_offset, x1, y1, x2, y2,
                                 out.confidence[k], feet[k, 0], feet[k, 1], int(colr[k]),
                                 *lab[k], int(drow[k])))
            if (f - a) % 9000 == 0:
                log(f"period {pi + 1}: frame {f - a}/{b - a}")
        id_offset += max_id + 1

    tr = pd.DataFrame(rows, columns=["frame", "track_id", "x1", "y1", "x2", "y2",
                                     "conf", "x_m", "y_m", "color", "L", "a", "b", "row"])
    n_raw = tr.track_id.nunique()
    audit = []
    if args.shadow_share > 0:
        shadows = find_shadows(tr, share=args.shadow_share)
        sh = tr.track_id.isin(list(shadows))
        for t, u in shadows.items():
            rt = tr.index[tr.track_id == t]
            f0, f1 = tr.frame[rt].min(), tr.frame[rt].max()
            ru = tr.index[(tr.track_id == u) & tr.frame.between(f0 - FPS, f1 + FPS)]
            audit.append(dict(kind="shadow", reason="", s=int(f0), e=int(f1), dist=None,
                              boxes={"A": tr.loc[rt, ["frame", "x1", "y1", "x2", "y2"]],
                                     "B": tr.loc[ru, ["frame", "x1", "y1", "x2", "y2"]]}))
        tr = tr[~sh].reset_index(drop=True)
        log(f"removed {len(shadows)} duplicate tracks ({int(sh.sum())} boxes) that sat on "
              f"top of another track")
    T = Tracks(tr)
    if args.jump_color > 0 and args.colors:
        n_jump = cut_color_jumps(T, args.jump_color, audit=audit)
        log(f"cut {n_jump} tracks that resumed after a gap with a different jersey color")

    if not args.no_cut:
        log("checking close encounters ...")
        enc = find_encounters(tr, args.encounter, join_gap=round(FPS / 6))
        stats, dists = resolve_encounters(T, enc, window=FPS, thr=args.color_diff,
                                          audit=audit, fix_swaps=args.fix_swaps)
        log(f"{len(enc)} encounters: {stats['kept']} clearly fine (different colors), "
              f"{stats['swapped']} swapped colors ({'fixed' if args.fix_swaps else 'cut'}), "
              f"{stats['cut']} cut, "
              f"{stats['ended']} where both tracks end anyway")
        if len(dists):
            q = np.percentile(dists, [10, 25, 50, 75, 90])
            log("color difference between the two players at encounters: "
                  f"10%: {q[0]:.0f}  25%: {q[1]:.0f}  median: {q[2]:.0f}  "
                  f"75%: {q[3]:.0f}  90%: {q[4]:.0f}  (threshold {args.color_diff:.0f})")
    n_cut = len(T.rows)
    if args.stitch_gap > 0:
        n_joined = stitch(T, round(args.stitch_gap * FPS), args.color_diff, audit=audit)
        log(f"stitched {n_joined} track breaks with a single clear continuation")
    tr = T.result()
    tr[["L", "a", "b"]] = tr[["L", "a", "b"]].round()

    tr.to_csv(out_path, index=False, float_format="%.2f")
    if audit:
        boxes = tr[["frame", "x1", "y1", "x2", "y2"]].to_numpy()
        parts = []
        for i, ev in enumerate(audit):
            for who in ("A", "B"):
                if "boxes" in ev:
                    d = ev["boxes"][who].reset_index(drop=True)
                else:
                    d = pd.DataFrame(boxes[ev[who]], columns=["frame", "x1", "y1", "x2", "y2"])
                if len(d) == 0:
                    continue
                d.insert(0, "who", who)
                d.insert(0, "dist", np.nan if ev["dist"] is None else round(ev["dist"], 1))
                d.insert(0, "f_end", ev["e"])
                d.insert(0, "f_start", ev["s"])
                d.insert(0, "reason", ev["reason"])
                d.insert(0, "kind", ev["kind"])
                d.insert(0, "event", i)
                parts.append(d)
        audit_path = out_audit
        a = pd.concat(parts)
        a["frame"] = a.frame.astype(int)
        a.to_csv(audit_path, index=False, float_format="%.1f")
        log(f"saved {len(audit)} decisions for checking in {audit_path}")
    if groups_info is not None:
        with open(out_audit.with_name('color_groups.json'), "w") as f:
            json.dump(groups_info, f, indent=1)

    play = sum(b - a for a, b in periods)
    per_frame = tr.groupby("frame").size().reindex(
        [f for a, b in periods for f in range(a, b)], fill_value=0)
    lengths = tr.groupby("track_id").size() / FPS
    log(f"\nsaved {out_path}")
    log(f"tracks: {len(lengths)} (from the tracker: {n_raw}, after cuts: {n_cut}); "
          f"median length {lengths.median():.1f} s, {(lengths >= 1).sum()} of at least 1 s, "
          f"{(lengths >= 10).sum()} longer than 10 s")
    log(f"people on the rink per frame: median {per_frame.median():.0f}, "
          f"12-16 in {per_frame.between(12, 16).mean():.0%} of {play} frames")


