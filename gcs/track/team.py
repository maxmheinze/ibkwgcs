"""Team of every track from its jersey color (port of team.py).

run(game): k-means of the tracks' median jersey colors (Lab, lightness counts half) into k groups,
then a name per group (us / them / ref / unclear) and the team per track (team.csv: track_id,
cluster, team, ratio, frames). The old script asked a person for the names (--map); here they are
found from the named groups of the other games on this machine (our team, this opponent, referees);
for an opponent seen for the first time the group nearest to its team color; our groups = those
like our jerseys elsewhere whose track time together is closest to the opponent's. team_groups.json
records how each name was found ("how") and needs_check when our team or the opponent has less
than 15 % of the track time or no referee group was found: the team groups tool then shows the contact sheet
(tracking/team_groups.jpg) and lets the person rename the groups (names=[...]).

box_teams(tr, game, fps): team of every box from its 1-s median color (for training labels and
the label checks), as before.
"""
import json

import cv2
import numpy as np
import pandas as pd

from ..core import ffmpeg
from ..core.settings import game_fps

W = np.array([0.5, 1.0, 1.0])   # lightness counts half (as in the tracker)
NAMES = ("us", "them", "ref", "unclear")


def track_colors(path, min_frames):
    t = pd.read_csv(path, usecols=["frame", "track_id", "x1", "y1", "x2", "y2", "L", "a", "b"])
    n = t.groupby("track_id").size()
    c = t[t.L.notna()].groupby("track_id")[["L", "a", "b"]].median()
    c = c[n.reindex(c.index) >= min_frames]
    return t, c


def load_groups(game):
    d = game.read_json("team_groups")
    if "names" not in d:                       # older files: majority team of the group's tracks
        names = ["unclear"] * len(d["centers"])
        if game.exists("team"):
            t = pd.read_csv(game.path("team"))
            t = t[t.team != "unclear"]
            for k, s in t.groupby("cluster").team:
                names[int(k)] = s.value_counts().index[0]
        d["names"] = names
    return d


def cluster_names(game):
    return list(load_groups(game)["names"])


def box_teams(tr, game, fps):
    """team of every box of tr (frame, track_id, L, a, b): nearest group of the track's 1-s rolling
    median jersey color; sees a swap inside a track"""
    d0 = load_groups(game)
    centers = np.array(d0["centers"])
    names = np.array(list(d0["names"]) + ["unclear"])
    d = tr[["frame", "track_id", "L", "a", "b"]].sort_values(["track_id", "frame"])
    med = (d.groupby("track_id")[["L", "a", "b"]]
           .rolling(max(1, int(round(fps))), center=True, min_periods=max(1, int(fps // 5)))
           .median().reset_index(level=0, drop=True))
    X = med.loc[d.index].to_numpy() * W
    ok = np.isfinite(X).all(1)
    k = np.full(len(d), len(centers))
    k[ok] = np.argmin(((X[ok][:, None] - centers[None]) ** 2).sum(-1), 1)
    return pd.Series(names[k], index=d.index).reindex(tr.index)


# ---------------------------------------------------------------- naming without a person
def hex_lab(h):
    h = h.lstrip("#")
    bgr = np.array([[[int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)]]], np.uint8)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[0, 0].astype(float)


def references(game):
    """named group centers (weighted Lab) of the other games on this machine:
    {"us": [...], "them": [...] (same opponent), "ref": [...]}"""
    me, opp = game.uid, (game.settings().get("opponent") or {}).get("short")
    ref = {"us": [], "them": [], "ref": []}
    for g in game.config.games():
        try:
            if g.uid == me or not g.exists("team_groups"):
                continue
            d = load_groups(g)
        except (ValueError, OSError):
            continue
        same = (g.settings().get("opponent") or {}).get("short") == opp
        for c, n in zip(d["centers"], d["names"]):
            if n == "us" or n == "ref" or (n == "them" and same):
                ref[n].append(np.array(c))
    return ref


def auto_names(game, centers, share, near_them=14.0, near_us=30.0, near_ref=14.0):
    """opponent first (remembered groups of this opponent, else the group nearest to its team color),
    then the groups like our remembered jerseys whose track time together is closest to theirs (both
    teams have the same number of people on the rink), then referees like in other games"""
    ref = references(game)
    k = len(centers)
    names, how = ["unclear"] * k, [""] * k

    def dist(c, lst):
        return min((float(np.linalg.norm(c - r)) for r in lst), default=np.inf)
    for i, c in enumerate(centers):
        d = dist(c, ref["them"])
        if d < near_them:
            names[i], how[i] = "them", f"like this opponent in another game ({d:.0f})"
    if "them" not in names:
        col = (game.settings().get("opponent") or {}).get("color")
        free = [i for i in range(k) if share[i] >= 0.1]
        if col and free:
            target = hex_lab(col) * W
            i = min(free, key=lambda j: np.linalg.norm(centers[j] - target))
            names[i], how[i] = "them", "nearest to the opponent's color"
    them = sum(share[i] for i in range(k) if names[i] == "them")
    cand = [i for i in range(k) if names[i] == "unclear" and dist(centers[i], ref["us"]) < near_us]
    best = None
    from itertools import combinations
    for r in range(1, len(cand) + 1):
        for sub in combinations(cand, r):
            cost = (abs(sum(share[i] for i in sub) - them), sum(dist(centers[i], ref["us"]) for i in sub))
            if best is None or cost < best[0]:
                best = (cost, sub)
    for i in (best[1] if best else ()):
        names[i], how[i] = "us", f"like us in another game ({dist(centers[i], ref['us']):.0f})"
    for i, c in enumerate(centers):
        d = dist(c, ref["ref"])
        if names[i] == "unclear" and d < near_ref:
            names[i], how[i] = "ref", f"like the referees in another game ({d:.0f})"
    return names, how


def sheet(video, rows, out, h=150, cols=12):
    from PIL import Image, ImageDraw
    from ..render.overlay import font
    tiles = {}
    for f, x1, y1, x2, y2, cap_txt, key in sorted(rows, key=lambda r: r[0]):
        try:
            img = ffmpeg.frame(video, int(f))
        except Exception:
            continue
        w, hh = x2 - x1, y2 - y1
        a, b = int(max(0, x1 - .15 * w)), int(min(img.shape[1], x2 + .15 * w))
        c, d = int(max(0, y1 - .1 * hh)), int(min(img.shape[0], y2 + .1 * hh))
        crop = img[c:d, a:b]
        s = h / crop.shape[0]
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), h))[:, :int(h * .7)]
        tile = np.full((h + 22, int(h * .7), 3), 30, np.uint8)
        tile[:h, :crop.shape[1]] = crop
        im = Image.fromarray(tile)
        ImageDraw.Draw(im).text((4, h + 2), cap_txt, font=font(15, "SemiBold"), fill=(255, 255, 255))
        tiles.setdefault(key, []).append(np.asarray(im))
    blank = np.zeros((h + 22, int(h * .7), 3), np.uint8)
    rows_ = [np.hstack(tiles[k][:cols] + [blank] * (cols - len(tiles[k][:cols]))) for k in sorted(tiles)]
    cv2.imwrite(str(out), np.vstack(rows_), [cv2.IMWRITE_JPEG_QUALITY, 88])


def apply_names(game, names, min_ratio=1.5, min_seconds=0.4, log=print):
    """team per track from the named groups (the old --map step)"""
    d0 = load_groups(game)
    centers = np.array(d0["centers"])
    assert len(names) == len(centers), "one name per group"
    assert all(n in NAMES for n in names), f"names: {NAMES}"
    fps = game_fps(game)
    t, c = track_colors(game.path("tracks"), max(3, int(min_seconds * fps)))
    n = t.groupby("track_id").size().reindex(c.index)
    X = c.to_numpy() * W
    d = np.sqrt(((X[:, None] - centers[None]) ** 2).sum(-1))
    o = np.argsort(d, 1)
    near = d[np.arange(len(d)), o[:, 0]]
    second = d[np.arange(len(d)), o[:, 1]]
    ratio = second / np.maximum(near, 1e-6)
    team = np.array(names)[o[:, 0]]
    other = np.array(names)[o[:, 1]]
    team = np.where((ratio < min_ratio) & (other != team), "unclear", team)
    if list(d0.get("names", [])) != list(names) or not d0.get("how"):
        d0["how"] = ["set by a person"] * len(names)
    d0["names"] = list(names)
    if d0.get("sheet") and game.exists("video"):      # #5: the example sheet shows the names given
        rows = [(r[0], r[1], r[2], r[3], r[4], f"{r[5]} {names[r[5]]} {d0['share'][r[5]]:.0%}", r[5])
                for r in d0["sheet"]]
        try:
            sheet(game.path("video"), rows, game.path("team_groups").with_suffix(".jpg"))
        except Exception as e:     # noqa: BLE001  the sheet is only a picture
            log(f"(example sheet not redrawn: {e})")
    out = pd.DataFrame({"track_id": c.index, "cluster": o[:, 0], "team": team,
                        "ratio": ratio.round(2), "frames": n.to_numpy()})
    tot = out.groupby("team").frames.sum() / out.frames.sum()
    d0["needs_check"] = bool(tot.get("us", 0) < 0.15 or tot.get("them", 0) < 0.15 or "ref" not in names)
    game.write_json("team_groups", d0)
    out.to_csv(game.out("team"), index=False)
    log("teams: " + ", ".join(f"{k} {v:.0%}" for k, v in tot.items())
        + ("  (please check the team groups)" if d0["needs_check"] else ""))
    return out


def run(game, k=6, min_seconds=0.4, min_ratio=1.5, names=None, log=print, **_):
    from sklearn.cluster import KMeans
    fps = game_fps(game)
    t, c = track_colors(game.path("tracks"), max(3, int(min_seconds * fps)))
    n = t.groupby("track_id").size().reindex(c.index)
    X = c.to_numpy() * W
    pre = preset_groups(game) if not names else None
    if pre:                        # #5: the groups a person named before the run, kept fixed
        centers = np.array(pre["centers"])
        k = len(centers)
    else:
        km = KMeans(k, n_init=10, random_state=0).fit(X, sample_weight=n.to_numpy())
        order = np.argsort(-km.cluster_centers_[:, 0])   # light to dark
        centers = km.cluster_centers_[order]
    lab = np.argmin(((X[:, None] - centers[None]) ** 2).sum(-1), 1)
    share = (pd.Series(n.to_numpy()).groupby(lab).sum() / n.sum()).reindex(range(k), fill_value=0).to_numpy()
    kept = person_names(game, centers) if not names and not pre else None
    if pre:
        names, how = list(pre["names"]), ["set by a person before the run"] * k
    elif names:
        how = ["set by a person"] * k
    elif kept:                     # #9: a rerun keeps the names a person gave (nearest old group)
        names, how = kept, ["set by a person (kept)"] * k
    else:
        names, how = auto_names(game, centers, share)
    game.write_json("team_groups", {"centers": centers.tolist(), "k": k, "names": list(names), "how": how,
                                    "share": [round(float(s), 3) for s in share]})
    for i in range(k):
        L, a, b = centers[i] / W
        log(f"group {i}: Lab {L:.0f} {a:.0f} {b:.0f}, {share[i]:.0%} of track time -> {names[i]}"
            + (f" ({how[i]})" if how[i] else ""))
    # contact sheet for the team groups tool
    rng = np.random.default_rng(0)
    rows = []
    for g in range(k):
        ids = c.index[lab == g]
        for tid in rng.choice(ids, min(12, len(ids)), replace=False):
            r = t[t.track_id == tid]
            r = r.iloc[len(r) // 2]
            rows.append((r.frame, r.x1, r.y1, r.x2, r.y2, f"{g} {names[g]} {share[g]:.0%}", g))
    if game.exists("video"):
        sheet(game.path("video"), rows, game.path("team_groups").with_suffix(".jpg"))
    d1 = load_groups(game)
    d1["sheet"] = [[int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), int(r[6])] for r in rows]
    game.write_json("team_groups", d1)
    return apply_names(game, names, min_ratio, min_seconds, log)


def person_names(game, centers, max_lab=25.0):
    """names a person gave in the existing team_groups, mapped to new centers by nearest Lab;
    None when there are none or a new group has no old one near it"""
    if not game.exists("team_groups"):
        return None
    try:
        d = load_groups(game)
    except (OSError, ValueError, KeyError):
        return None
    if not any(str(h).startswith("set by a person") for h in d.get("how") or []):
        return None
    old = np.array(d["centers"])
    dist = np.sqrt(((np.asarray(centers)[:, None] - old[None]) ** 2).sum(-1))     # weighted Lab
    j = dist.argmin(1)
    if (dist[np.arange(len(j)), j] > max_lab).any():
        return None
    return [d["names"][i] for i in j]


# ---------------------------------------------------------------------------- #5 before the run
def quick_groups(game, n=80, k=6, min_conf=0.35, log=print, **_):
    """Color groups before the overnight run (#5): people on ~80 frames spread over the play
    periods, their jersey colors in k groups, an example sheet per group and a first guess of the
    names. A person names the groups (tool "Color groups"); the overnight "Team colors" step then
    puts every track into these fixed groups instead of guessing (setup/color_groups.json)."""
    import math
    from sklearn.cluster import KMeans
    from .colors import torso
    from .detect import crop_box, load_model
    from ..core import hw
    video = str(game.path("video"))
    info = ffmpeg.probe(video)
    fw, fh = info["width"], info["height"]
    per = [(q["start_frame"], min(q["end_frame"], info["frames"])) for q in game.read_json("periods")["periods"]]
    tot = sum(b - a for a, b in per)
    want = [(i + 0.5) / n * tot for i in range(n)]
    frames, acc = [], 0
    for a, b in per:
        while want and want[0] < acc + (b - a):
            frames.append(int(a + want.pop(0) - acc))
        acc += b - a
    rk = game.read_json("rink")
    poly = np.array(rk["rink_polygon"], float)
    x1, y1, x2, y2 = crop_box(poly, fw, fh)
    imgsz = min(int(math.ceil(max(x2 - x1, y2 - y1) / 32) * 32), 2560)
    dev = hw.device()
    model = load_model(game)
    pp = poly.astype(np.float32).reshape(-1, 1, 2)
    rows = []
    for i, f in enumerate(frames):
        img = ffmpeg.frame(video, f)
        r = model.predict(img[y1:y2, x1:x2], imgsz=imgsz, conf=min_conf, classes=[0], device=dev,
                          half=fw >= 3000 and hw.half_ok(dev), verbose=False)[0]
        for b in r.boxes.xyxy.cpu().numpy():
            bx1, by1, bx2, by2 = b + [x1, y1, x1, y1]
            if cv2.pointPolygonTest(pp, (float((bx1 + bx2) / 2), float(by2)), False) < 0:
                continue                                        # feet outside the rink: spectators
            c = torso(img, bx1, by1, bx2, by2)
            if c is not None:
                rows.append((f, bx1, by1, bx2, by2, *c))
        if i % 20 == 19:
            log(f"{i + 1}/{len(frames)} frames, {len(rows)} people")
    if len(rows) < 3 * k:
        raise RuntimeError(f"only {len(rows)} people found on {len(frames)} frames: check the rink corners and play periods")
    R = np.array(rows, float)
    X = R[:, 5:8] * W                                           # same Lab scale as the track colors
    km = KMeans(k, n_init=10, random_state=0).fit(X)
    order = np.argsort(-km.cluster_centers_[:, 0])
    centers = km.cluster_centers_[order]
    g = np.argmin(((X[:, None] - centers[None]) ** 2).sum(-1), 1)
    share = np.bincount(g, minlength=k) / len(g)
    kept = person_names(game, centers) if game.exists("team_groups") else None
    names, how = (kept, ["set by a person (kept)"] * k) if kept else auto_names(game, centers, share)
    rng = np.random.default_rng(0)
    sheet_rows = []
    for j in range(k):
        idx = np.flatnonzero(g == j)
        for i in rng.choice(idx, min(12, len(idx)), replace=False):
            sheet_rows.append([int(R[i, 0]), float(R[i, 1]), float(R[i, 2]), float(R[i, 3]), float(R[i, 4]), j])
    d = {"centers": centers.tolist(), "k": k, "names": list(names), "how": list(how),
         "share": [round(float(s), 3) for s in share], "sheet": sheet_rows, "people": len(rows), "frames": len(frames),
         "named": False}
    game.write_json("color_groups", d)
    draw_quick_sheet(game, d)
    for j in range(k):
        log(f"group {j}: {share[j]:.0%} of the people -> {names[j]} (guess)")
    log("please name the color groups now (Tools > Color groups) so the overnight run uses them")
    return d


def draw_quick_sheet(game, d):
    rows = [(r[0], r[1], r[2], r[3], r[4], f"{r[5]} {d['names'][r[5]]} {d['share'][r[5]]:.0%}", r[5]) for r in d["sheet"]]
    sheet(game.path("video"), rows, game.path("color_groups").with_suffix(".jpg"))


def name_quick_groups(game, names):
    d = game.read_json("color_groups")
    assert len(names) == len(d["centers"]) and all(x in NAMES for x in names), f"one name per group: {NAMES}"
    d["names"], d["how"], d["named"] = list(names), ["set by a person"] * len(names), True
    game.write_json("color_groups", d)
    draw_quick_sheet(game, d)
    return d


def preset_groups(game):
    """the color groups a person named before the run (#5), or None"""
    if not game.exists("color_groups"):
        return None
    d = game.read_json("color_groups")
    return d if d.get("named") else None
