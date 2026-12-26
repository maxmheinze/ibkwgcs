"""Identification network (port of identify.py): an OSNet (person re-identification) with a
classifier over our roster + "00" (opponent) + "rr" (referee / other), trained on the player crops.

predict_step(game)        per track: the network's mean log-probability over its crops, plus the jersey
                          number readings as extra evidence -> pred.csv (track_id, pred, conf, second,
                          seconds) + pred_probs.npz (all classes, for assign) + crop_lp.npy (per crop,
                          for the label checks)
train(games, dest, ...)   a new network from several games: number readings on our-colored tracks,
                          pseudo labels (opponents, referees, goalies), checked labels (labels_rows,
                          review decisions) override; crops whose jersey color contradicts the label
                          are dropped. Starts from the OSNet weights pretrained on MSMT17.
"""
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..core import hw
from ..core.settings import game_fps

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
PRETRAINED = "osnet_x1_0_msmt17.pt"


def vote(reads, min_conf):
    """number per track from its readings; {track: (number, score, weight)} (poc_autolabel.vote)"""
    two = defaultdict(Counter)
    one = defaultdict(Counter)
    for r in reads.itertuples():
        if r.conf < min_conf or not isinstance(r.read, str) or not r.read:
            continue
        txt = r.read.lstrip("0") or "0"
        if len(txt) == 2:
            two[r.track_id][txt] += r.conf
        elif len(txt) == 1:
            one[r.track_id][txt] += r.conf
    out = {}
    for t in set(two) | set(one):
        cand = Counter()
        for num, w in two[t].items():
            cand[num] += 2 * w
        for d, w in one[t].items():
            cand[d] += w
            for num in list(two[t]):
                if num.endswith(d):
                    cand[num] += 0.5 * w
        if not cand:
            continue
        (num, w), = cand.most_common(1)
        out[t] = (num, w / sum(cand.values()), w)
    return out


def number_named(reads, roster):
    if reads is None:
        return {}, {}
    votes = vote(reads, 0.5)
    named = {t: num for t, (num, share, w) in votes.items() if share >= 0.6 and w >= 1.5 and num in roster}
    return named, votes


_CLS = {}


def model_classes(cfg):
    """the numbers the current identification network knows (sidecar json, else read once)"""
    p = cfg.model("ids")
    if not p or not Path(p).exists():
        return None
    key = (str(p), Path(p).stat().st_mtime)
    if key in _CLS:
        return _CLS[key]
    side = Path(p).with_suffix(".classes.json")
    cls = None
    if side.exists():
        cls = json.loads(side.read_text(encoding="utf-8"))
    else:
        try:
            import torch
            cls = list(torch.load(p, map_location="cpu", weights_only=False)["classes"])
            side.write_text(json.dumps(cls), encoding="utf-8")
        except Exception:      # noqa: BLE001  no processing module here
            cls = None
    _CLS[key] = cls
    return cls


def missing_numbers(game):
    """lineup numbers the identification network does not know (#12), or []"""
    if not game.exists("lineup"):
        return []
    from ..data import lineup as LU
    cls = model_classes(game.config)
    if cls is None:
        return []
    return [n for n in LU.numbers(LU.load(game.path("lineup"))) if n not in cls]


def crops_of(game):
    return np.load(game.path("crops"), mmap_mode="r"), pd.read_csv(game.path("crops_index"))


def reads_of(game):
    return pd.read_csv(game.path("reads"), dtype={"read": str}) if game.exists("reads") else None


def crop_labels(game, idx):
    """checked label of every crop (by its detection row), '' where none"""
    if not game.exists("labels_rows"):
        return np.full(len(idx), "", object)
    d = np.load(game.path("labels_rows"))
    lab = pd.Series(d["label"], index=d["row"])
    lab = lab[~lab.index.duplicated()]
    return lab.reindex(idx.row.to_numpy()).fillna("").astype(str).to_numpy()


def crop_teams(game, idx):
    from ..track import team as T
    if not (game.exists("team_groups") and game.exists("tracks")):
        return None
    tr = pd.read_csv(game.path("tracks"), usecols=["frame", "track_id", "L", "a", "b"])
    bt = T.box_teams(tr, game, game_fps(game))
    s = pd.Series(bt.to_numpy(), index=pd.MultiIndex.from_arrays([tr.frame, tr.track_id]))
    s = s[~s.index.duplicated()]
    return (s.reindex(pd.MultiIndex.from_arrays([idx.frame.to_numpy(), idx.track_id.to_numpy()]))
            .fillna("unclear").to_numpy())


def device():
    import torch
    d = hw.device()
    return torch.device(d if d in ("mps", "cuda") else "cpu")


def net_and_head(dev, n_classes, weights=None, pretrained=None):
    import torch
    from torch import nn
    from .osnet import OSNet, from_state
    if weights:
        net = from_state(weights["net"])
    else:
        net = OSNet()
        if pretrained:
            sd = torch.load(pretrained, map_location="cpu", weights_only=False)
            if isinstance(sd, dict) and "net" in sd and "head" in sd:      # a team network: its features
                return _from_team(sd, dev, n_classes)
            sd = sd.get("state_dict", sd)
            sd = {k.removeprefix("module."): v for k, v in sd.items()}
            net = from_state(sd) if "classifier.weight" in sd else net
    net = net.to(dev)
    head = nn.Linear(net.feature_dim, n_classes).to(dev)
    if weights:
        head.load_state_dict(weights["head"])
    return net, head


def _from_team(sd, dev, n_classes):
    """start from a trained team network: its feature part, a new classifier for the new roster"""
    from torch import nn
    from .osnet import from_state
    net = from_state(sd["net"]).to(dev)
    return net, nn.Linear(net.feature_dim, n_classes).to(dev)


OSNET_URL = "https://drive.google.com/uc?id=112EMUfBPYeYg70w-syK6V6Mx8-Qb9Q1M"   # torchreid model zoo


def osnet_weights(cfg, log=print):
    """OSNet pretrained on MSMT17 (person re-identification), downloaded once into the models folder"""
    p = cfg.models_dir / PRETRAINED
    if not p.exists():
        import urllib.request
        p.parent.mkdir(parents=True, exist_ok=True)
        log(f"downloading the OSNet start weights (11 MB) to {p.parent}")
        tmp = p.with_suffix(".part")
        urllib.request.urlretrieve(OSNET_URL, tmp)
        if tmp.stat().st_size < 5e6:
            tmp.unlink()
            raise RuntimeError("the OSNet download failed (Google Drive refused it): put "
                               f"{PRETRAINED} into {p.parent} by hand, or train from an existing team network")
        tmp.replace(p)
    return p


def train_games(games, cfg, dest=None, iters=3000, fresh=False, log=print, use=None):
    """a new team network from checked games (GUI: This computer > Networks; CLI: gcs train-ids).
    Roster = every number in the games' lineups. Starts from the current team network (its features,
    a new classifier), or from OSNet when there is none (or fresh=True). The new network becomes this
    machine's ID network; the old file stays."""
    import datetime as dt
    from ..data import lineup as LU
    for g in games:
        # #13: a checked game (labels) needs no readings / training labels (October legacy games)
        need = ("crops", "crops_index", "lineup") + (() if g.exists("labels_rows") else ("reads", "pseudo"))
        miss = [k for k in need if not g.exists(k)]
        if miss:
            raise ValueError(f"{g.id}: {', '.join(miss)} missing (run the overnight steps and the lineup first)")
    roster = sorted({n for g in games for n in LU.numbers(LU.load(g.path("lineup")))}, key=lambda n: (len(n), n))
    log(f"roster ({len(roster)}): {' '.join(roster)}")
    cur = cfg.model("ids")
    start = osnet_weights(cfg, log) if fresh or not cur.exists() else cur
    log(f"starting from {start.name}")
    explicit = bool(dest)
    dest = Path(dest) if dest else cfg.models_dir / f"ids_{dt.datetime.now():%Y%m%d_%H%M}.pt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    train(games, str(dest), roster, iters=iters, pretrained=str(start), log=log)
    if use if use is not None else not explicit:     # #14: --dest = keep using the old network
        cfg.set_model("ids", dest)
        log(f"this machine now uses {dest} for the identification")
    else:
        log(f"saved {dest}; this machine keeps using {cur.name} (switch in This computer > Networks)")
    return dest


def prep(a, dev, train):
    import torch
    import torch.nn.functional as F
    x = torch.from_numpy(np.ascontiguousarray(a[..., ::-1])).to(dev).permute(0, 3, 1, 2).float() / 255
    if train:  # small scale / shift / color changes, no flips
        n = x.shape[0]
        s = torch.empty(n, device=dev).uniform_(0.88, 1.0)
        theta = torch.zeros(n, 2, 3, device=dev)
        theta[:, 0, 0], theta[:, 1, 1] = s, s
        theta[:, 0, 2] = torch.empty(n, device=dev).uniform_(-0.06, 0.06)
        theta[:, 1, 2] = torch.empty(n, device=dev).uniform_(-0.06, 0.06)
        x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False),
                          padding_mode="border", align_corners=False)
        b = torch.empty(n, 1, 1, 1, device=dev).uniform_(0.8, 1.2)
        c = torch.empty(n, 1, 1, 1, device=dev).uniform_(0.8, 1.2)
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (((x - m) * c + m) * b).clamp(0, 1)
    x = F.interpolate(x, size=(256, 128), mode="bilinear", align_corners=False)
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1)
    return (x - mean) / std


def features(net, x):
    v = net.global_avgpool(net.forward_features(x)).flatten(1)
    return net.fc(v) if net.fc is not None else v


# ---------------------------------------------------------------- predict
def readings_only_classes(game):
    """0.7.0, no identification network on this computer: the lineup's numbers + 00 (opponent) + rr"""
    from ..data import lineup as LU
    nums = LU.numbers(LU.load(game.path("lineup"))) if game.exists("lineup") else []
    return [str(n) for n in nums] + ["00", "rr"]


def predict_step(game, model=None, save_crops=True, log=print, **_):
    fps = game_fps(game)
    a, idx = crops_of(game)
    t0 = time.time()
    path = Path(model) if model else game.config.model("ids")
    if not path or not Path(path).exists():          # 0.7.0: no network yet -> readings + automatic labels
        return _readings_only(game, idx, fps, save_crops, log, t0)
    import torch
    dev = device()
    ck = torch.load(path, map_location="cpu", weights_only=False)
    classes = ck["classes"]
    net, head = net_and_head(dev, len(classes), ck)
    net.eval()
    B = 512
    lp = np.zeros((len(a), len(classes)), np.float32)
    with torch.inference_mode():
        for s in range(0, len(a), B):
            x = a[s:s + B]
            n = len(x)
            if n < B:
                x = np.concatenate([x, np.repeat(x[:1], B - n, 0)])
            out = torch.log_softmax(head(features(net, prep(x, dev, False))), 1)
            lp[s:s + n] = out[:n].cpu().numpy()
            if s // B % 50 == 0:
                log(f"  network: {s + n}/{len(a)} crops")
    # #12: lineup numbers the network does not know (new players, new numbers): their clear
    # readings still become proposals (extra classes), and the person is told to train first
    missing = []
    if game.exists("lineup"):
        from ..data import lineup as LU
        missing = [n for n in LU.numbers(LU.load(game.path("lineup"))) if n not in classes]
    if missing:
        log(f"WARNING: the identification network does not know #{', #'.join(missing)} (new players or new "
            f"numbers): their clear number readings are kept as proposals; better: train the network from "
            f"this game's readings first (Tools > Player identification)")
    net_classes = list(classes)
    classes = net_classes + missing
    named, votes = number_named(reads_of(game), [c for c in classes if c not in ("00", "rr")])
    us = None
    if game.exists("team"):     # readings only on tracks whose jersey color is ours
        tm = pd.read_csv(game.path("team")).set_index("track_id").team
        us = set(tm.index[tm == "us"])
        votes = {t: v for t, v in votes.items() if t in us}
    rows, probs = [], []
    cix = {c: k for k, c in enumerate(classes)}
    for t, ix in idx.groupby("track_id").indices.items():
        s_ = lp[ix].mean(axis=0)
        if missing:
            s_ = np.r_[s_, np.full(len(missing), s_.min() - 5.0)]
        if us is not None and t in us and "rr" in cix:
            s_[cix["rr"]] = s_.min() - 5.0          # #12: a track in our colors is never a referee
        if t in votes and votes[t][0] in cix:
            num, share, w = votes[t]
            if num in missing:                      # only the reading speaks for it
                s_[cix[num]] = s_.max() + 2.0 * min(w, 3) * share - 2.0
            s_[cix[num]] += 2.0 * min(w, 3) * share
        p = np.exp(s_ - s_.max())
        p /= p.sum()
        probs.append(p.astype(np.float32))
        o = np.argsort(-p)
        rows.append((t, classes[o[0]], round(float(p[o[0]]), 4), classes[o[1]], round(len(ix) * 5 / fps, 1)))
    d = pd.DataFrame(rows, columns=["track_id", "pred", "conf", "second", "seconds"])
    out = game.out("pred")
    d.to_csv(out, index=False)
    np.savez(game.out("pred_probs"), track_id=d.track_id.to_numpy(), classes=np.array(classes),
             p=np.stack(probs))
    if save_crops:
        np.save(game.out("crop_lp"), lp.astype(np.float16))
        game.path("crop_lp").with_suffix(".json").write_text(json.dumps({"classes": net_classes}), encoding="utf-8")
    log(f"{len(d)} tracks identified ({time.time() - t0:.0f} s)")
    return d


def _readings_only(game, idx, fps, save_crops, log, t0):
    """proposals without a network: clear jersey-number readings (our colors) and the automatic labels
    (opponents 00, referees rr, goalies at the goals); every other track stays unsure, so the ID check
    works as hand labeling. Its checked labels then train the first network (This computer > Networks)."""
    classes = readings_only_classes(game)
    log("no identification network on this computer: proposals come only from the jersey-number readings "
        "and the automatic labels; train a network in This computer > Networks for better ones")
    cix = {c: k for k, c in enumerate(classes)}
    named, votes = number_named(reads_of(game), [c for c in classes if c not in ("00", "rr")])
    us = None
    if game.exists("team"):
        tm = pd.read_csv(game.path("team")).set_index("track_id").team
        us = set(tm.index[tm == "us"])
        votes = {t: v for t, v in votes.items() if t in us}
    ps = {}
    if game.exists("pseudo"):
        pdf = pd.read_csv(game.path("pseudo"), dtype={"pseudo": str})
        ps = {int(t): str(v) for t, v in zip(pdf.track_id, pdf.pseudo.fillna("")) if str(v) in cix}
    rows, probs = [], []
    for t, ix in idx.groupby("track_id").indices.items():
        s_ = np.zeros(len(classes))
        if us is not None and t in us and "rr" in cix:
            s_[cix["rr"]] = -5.0
        if t in ps:
            s_[cix[ps[t]]] += 4.0
        if t in votes and votes[t][0] in cix:
            num, share, w = votes[t]
            s_[cix[num]] += 2.0 * min(w, 3) * share + 2.0
        p = np.exp(s_ - s_.max())
        p /= p.sum()
        probs.append(p.astype(np.float32))
        o = np.argsort(-p)
        rows.append((t, classes[o[0]], round(float(p[o[0]]), 4), classes[o[1]], round(len(ix) * 5 / fps, 1)))
    d = pd.DataFrame(rows, columns=["track_id", "pred", "conf", "second", "seconds"])
    d.to_csv(game.out("pred"), index=False)
    np.savez(game.out("pred_probs"), track_id=d.track_id.to_numpy(), classes=np.array(classes),
             p=np.stack(probs) if probs else np.zeros((0, len(classes)), np.float32))
    np.save(game.out("crop_lp"), np.zeros((len(idx), len(classes)), np.float16))   # no per-crop opinion
    game.path("crop_lp").with_suffix(".json").write_text(json.dumps({"classes": classes, "readings_only": True}),
                                                         encoding="utf-8")
    sure = int((d.conf >= 0.5).sum())
    log(f"{len(d)} tracks: {sure} with a proposal from readings / automatic labels, the rest unsure "
        f"({time.time() - t0:.0f} s)")
    return d


# ---------------------------------------------------------------- train
def train(games, dest, roster, extra=None, iters=3000, batch=64, lr=3e-4, color_check=True,
          pretrained=None, log=print):
    """games: Game objects with crops, reads, pseudo labels (and labels_rows / review where checked);
    extra: {game uid: DataFrame(track_id, label)} checked decisions that override everything"""
    import torch
    import torch.nn.functional as F
    dev = device()
    torch.manual_seed(0)
    np.random.seed(0)
    classes = list(roster) + ["00", "rr"]
    cix = {c: k for k, c in enumerate(classes)}
    arrays, picks, ys = [], [], []
    for game in games:
        a, idx = crops_of(game)
        lab = crop_labels(game, idx)
        y = np.array([cix.get(x, -1) if x.isdigit() and x != "00"
                      else cix.get(x if x in cix else ("" if x == "" else "rr"), -1) for x in lab])
        named, _ = number_named(reads_of(game), roster)
        ps = pd.read_csv(game.path("pseudo"), dtype={"pseudo": str}).set_index("track_id") \
            if game.exists("pseudo") else None
        if ps is not None and "team" in ps:
            us = set(ps.index[ps.team == "us"])
            named = {t: v for t, v in named.items() if t in us}
        nn_ = idx.track_id.map(named).fillna("").to_numpy()
        free = (y < 0) & (nn_ != "")
        y[free] = [cix[x] for x in nn_[free]]
        if ps is not None:
            pt = idx.track_id.map(ps.pseudo.fillna("")).fillna("").to_numpy()
            pl = np.array([cix.get(x, -1) if x else -1 for x in pt])
            take = (y < 0) & (pl >= 0)
            y[take] = pl[take]
        ex = (extra or {}).get(game.uid)
        if ex is not None:
            et = idx.track_id.map(ex.set_index("track_id").label).fillna("").to_numpy()
            el = np.array([cix.get(x, -1) if x else -1 for x in et])
            y[el >= 0] = el[el >= 0]
        bt = crop_teams(game, idx) if color_check else None
        if bt is not None:
            own_y = (y >= 0) & (y < cix["00"])
            bad = (own_y & np.isin(bt, ["them", "ref"])) | ((y == cix["00"]) & (bt == "us")) | (free & (bt != "us"))
            y[bad] = -1
        rows = np.flatnonzero(y >= 0)
        log(f"{game.id}: {len(rows)} training crops")
        arrays.append(a)
        picks.append(np.stack([np.full(len(rows), len(arrays) - 1), rows], 1))
        ys.append(y[rows])
    pick, y_all = np.concatenate(picks), np.concatenate(ys)
    cnt = np.bincount(y_all, minlength=len(classes))
    log("per class: " + ", ".join(f"{c}:{n}" for c, n in zip(classes, cnt)))
    # #23d: every class equally often; inside a class every game equally (one game's light / long
    # tracks do not dominate), and classes seen in few games (new players) up to 2x more often
    gk = pick[:, 0]
    key = y_all.astype(np.int64) * 1000 + gk
    uk, inv, kc = np.unique(key, return_inverse=True, return_counts=True)
    n_games = np.bincount(uk // 1000, minlength=len(classes))
    w = 1.0 / kc[inv] / np.maximum(n_games[y_all], 1)
    most = max(int(n_games[:len(classes) - 2].max(initial=1)), 1)
    num = y_all < len(classes) - 2                  # numbers only, not 00 / rr
    w[num] *= np.clip(np.sqrt(most / np.maximum(n_games[y_all[num]], 1)), 1.0, 2.0)
    few = [f"{c} ({n_games[k]})" for k, c in enumerate(classes[:-2]) if 0 < n_games[k] < most]
    if few:
        log("seen in fewer games (sampled more often): " + ", ".join(few))
    w /= w.sum()
    net, head = net_and_head(dev, len(classes), pretrained=pretrained)
    opt = torch.optim.AdamW(list(net.parameters()) + list(head.parameters()), lr=lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=iters)
    net.train()
    t0 = time.time()
    for it in range(iters):
        k = np.random.choice(len(pick), batch, p=w)
        k = k[np.lexsort((pick[k, 1], pick[k, 0]))]
        x = np.stack([arrays[a][r] for a, r in pick[k]])
        loss = F.cross_entropy(head(features(net, prep(x, dev, True))), torch.from_numpy(y_all[k]).to(dev),
                               label_smoothing=0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if it % 250 == 0:
            log(f"  iteration {it}/{iters}, loss {loss.item():.3f}")
    torch.save({"net": net.state_dict(), "head": head.state_dict(), "classes": classes, "holdout": {}}, dest)
    Path(dest).with_suffix(".classes.json").write_text(json.dumps(classes), encoding="utf-8")   # #12: known numbers
    log(f"saved {dest} ({time.time() - t0:.0f} s)")
