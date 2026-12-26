"""Training labels without hand labeling, per track (port of pseudo.py): team "them" -> 00,
"ref" -> rr; a track of the unclear groups that stays in a goal area (>= 90 % of its frames within
1.5 m in front of the goal line or behind it and 3.5 m of the middle, >= 3 s) -> our starting
goalie at our goal (x = L after normalizing), 00 at the other; none in modes without goalies. Output: track_id, team, pseudo ("" = none)."""
import numpy as np
import pandas as pd

from ..core.settings import game_fps
from ..data import lineup as LU


def period_of(game, frames):
    """period number (1, 2, ...) of each frame from the play periods (0 outside)"""
    import json
    per = json.loads(game.path("periods").read_text(encoding="utf-8"))["periods"]
    out = np.zeros(len(frames), int)
    for i, q in enumerate(per):
        out[(frames >= q["start_frame"]) & (frames < q["end_frame"])] = i + 1
    # between periods: the period that follows
    for i, q in reversed(list(enumerate(per))):
        out[(out == 0) & (frames < q["start_frame"])] = i + 1
    out[out == 0] = len(per)
    return out


def run(game, share=0.9, min_seconds=3.0, log=print, **_):
    fps = game_fps(game)
    from ..core.geometry import dims
    from ..core.settings import mirror_x, play
    st = game.settings()
    D = dims(st)
    gks = LU.goalies(LU.load(game.path("lineup"))) if play(st)["goalie"] else []
    gk = gks[0] if gks else None                   # 4 on 4 without goalies: no goalie labels
    t = pd.read_csv(game.path("tracks"), usecols=["frame", "track_id", "x_m", "y_m"])
    t["x_m"] = mirror_x(st, t.x_m, period_of(game, t.frame.to_numpy()))
    mid = (t.y_m - D.GY).abs() < 3.5 * min(1.0, D.W / 20.0)
    t["right"] = (t.x_m >= D.GX[1] - 1.5) & mid
    t["left"] = (t.x_m <= D.GX[0] + 1.5) & mid
    g = t.groupby("track_id")
    s = pd.DataFrame({"n": g.size(), "right": g.right.mean(), "left": g.left.mean()})
    tm = pd.read_csv(game.path("team")).set_index("track_id").team
    s["team"] = tm.reindex(s.index).fillna("")
    s["pseudo"] = np.select([s.team == "them", s.team == "ref"], ["00", "rr"], "")
    long_ = s.n >= min_seconds * fps
    unclear = s.team == "unclear"
    if gk is not None:
        s.loc[long_ & unclear & (s.right >= share), "pseudo"] = gk
        s.loc[long_ & unclear & (s.left >= share), "pseudo"] = "00"
    s[["team", "pseudo"]].rename_axis("track_id").to_csv(game.out("pseudo"))
    w = s.n / fps / 60
    log("training labels: " + ", ".join(f"{k or 'none'} {w[s.pseudo == k].sum():.1f} min"
                                        for k in ["00", "rr"] + ([gk] if gk else []) + [""]))
