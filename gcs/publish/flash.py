"""Match record from Floorballflash (the Austrian floorball platform): roster with numbers and names,
goals with scorer / assist numbers, penalties with player and rule code, date, venue,
competition, final score. One file: setup/flash.json.

Reads anonymously through Floorballflash's public MCP endpoint (JSON-RPC over HTTP, the
`graphql_query` tool, read-only). Only public data; nothing about the caller is sent.

    gcs run <game> flash          (needs flash_game_id in game.json)

Which side is ours: game.json "flash_us" (home / away, chosen in the Studio) if set, else the team
settings' flash_team (or name) matched against home / away; no match: FlashSideError, the Studio
asks which side is ours and saves it (per game, and the team name as this computer's default).

Without Floorballflash the same file is written by hand (gcs.publish.manual: "source": "manual").
Times: Floorballflash counts ms from the game start; game_s here = seconds since the period
start (the convention of the whole pipeline).
"""
import datetime as dt
import json
import urllib.request

from ..core.layout import write_json

ENDPOINT = "https://mcp.floorballflash.at/"
USER_AGENT = "IBKW-Game-Center-Studio"

QUERY = """query($id: Int!) { gameById(id: $id) {
  id state dateScheduled { year month day } timeScheduled { hour min }
  gameType { periods periodDuration }
  effectiveVenue { name city }
  round { group { phase { competition { id name season } } } }
  home { name score fieldplayers { id num name surname } goalies { id num name surname } }
  away { name score fieldplayers { id num name surname } goalies { id num name surname } }
  events { goals { team time period order scorer assist ps og en }
           penalties { team time period order playerId code pim } } } }"""


class FlashError(RuntimeError):
    pass


class FlashSideError(FlashError):
    """neither side matches our team name: the person picks home or away"""
    def __init__(self, home, away, team_name):
        super().__init__(f"neither {home} nor {away} is {team_name!r}: choose which side is yours "
                         f"(Tools › Match record)")
        self.home, self.away = home, away


def _call(query, variables, timeout=30):
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                       "params": {"name": "graphql_query", "arguments": {"query": query, "variables": variables}}})
    req = urllib.request.Request(ENDPOINT, body.encode(), {
        "Content-Type": "application/json", "Accept": "application/json, text/event-stream",
        "User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode("utf-8")
    # answer: plain JSON or a server-sent event stream ("data: {...}")
    msgs = [json.loads(ln[5:]) for ln in raw.splitlines() if ln.startswith("data:")] or [json.loads(raw)]
    res = next((m for m in msgs if m.get("id") == 1), msgs[-1])
    if "error" in res:
        raise FlashError(res["error"].get("message", str(res["error"])))
    content = res["result"].get("content", [])
    text = "".join(c.get("text", "") for c in content if c.get("type") == "text")
    if res["result"].get("isError"):
        raise FlashError(text or "query failed")
    data = json.loads(text)
    if data.get("errors"):
        raise FlashError("; ".join(e.get("message", "") for e in data["errors"]))
    return data["data"]


def fetch_raw(game_id):
    g = _call(QUERY, {"id": int(game_id)}).get("gameById")
    if not g:
        raise FlashError(f"no game {game_id} on Floorballflash")
    return g


def _norm(s):
    return " ".join((s or "").lower().split())


def convert(g, team_name, side=None):
    """raw gameById -> flash.json dict (see module doc); side: "home" | "away" chosen by the person"""
    home, away = g["home"], g["away"]
    if side in ("home", "away"):
        us = side
    elif _norm(home["name"]) == _norm(team_name):
        us = "home"
    elif _norm(away["name"]) == _norm(team_name):
        us = "away"
    else:
        raise FlashSideError(home["name"], away["name"], team_name)
    them = "away" if us == "home" else "home"
    per_s = (g.get("gameType") or {}).get("periodDuration", 20) * 60
    side = {us: "own", them: "opp"}
    num = {}                                   # person id -> number, both teams
    roster, roster_them = [], []
    for s in ("home", "away"):
        for kind, key in (("F", "fieldplayers"), ("G", "goalies")):
            for p in g[s].get(key) or []:
                if p.get("num") is not None:
                    num[p["id"]] = str(p["num"])
                (roster if s == us else roster_them).append(
                    {"num": str(p["num"]) if p.get("num") is not None else None,
                     "name": f"{p.get('name', '')} {p.get('surname', '')}".strip(), "type": kind})
    t = lambda ev: round(ev["time"] / 1000 - (ev["period"] - 1) * per_s, 1)  # noqa: E731
    goals = [{"team": side[e["team"]], "period": e["period"], "game_s": t(e),
              "scorer": num.get(e["scorer"]), "assist": num.get(e["assist"]),
              "penalty_shot": e.get("ps", False), "own_goal": e.get("og", False), "empty_net": e.get("en", False)}
             for e in sorted(g["events"]["goals"], key=lambda e: e["time"])]
    pens = [{"team": side[e["team"]], "period": e["period"], "game_s": t(e), "minutes": sum(e.get("pim") or [2]),
             "player": num.get(e.get("playerId")), "code": e.get("code")}
            for e in sorted(g["events"]["penalties"], key=lambda e: e["time"])]
    d, tm = g.get("dateScheduled"), g.get("timeScheduled")
    comp = (((g.get("round") or {}).get("group") or {}).get("phase") or {}).get("competition") or {}
    venue = g.get("effectiveVenue") or {}
    return {
        "source": f"floorballflash game {g['id']}",
        "fetched": dt.date.today().isoformat(),
        "game_id": g["id"], "state": g.get("state"),
        "date": f"{d['year']:04d}-{d['month']:02d}-{d['day']:02d}" if d else None,
        "time": f"{tm['hour']:02d}:{tm['min']:02d}" if tm else None,
        "venue": venue.get("name"), "city": venue.get("city"),
        "competition": comp.get("name"), "competition_id": comp.get("id"), "season": comp.get("season"),
        "home": home["name"], "away": away["name"], "us": us,
        "score": f"{g[us]['score']}:{g[them]['score']}",
        "periods": (g.get("gameType") or {}).get("periods", 2), "period_s": per_s,
        "team": g[us]["name"], "roster": roster, "roster_them": roster_them, "goals": goals, "penalties": pens,
    }


EDIT_FIELDS = {"goals": ("scorer", "assist", "team", "period", "game_s", "penalty_shot", "own_goal", "empty_net"),
               "penalties": ("player", "minutes", "team", "period", "game_s", "code")}


def _match(a, b):
    return a.get("team") == b.get("team") and a.get("period") == b.get("period") \
        and abs(float(a.get("game_s") or 0) - float(b.get("game_s") or 0)) <= 3


def keep_edits(old, new):
    """copy entries marked "edited" (changed or added in the Studio) from the old file into the
    freshly fetched one; returns how many"""
    n = 0
    for key in ("goals", "penalties"):
        lst = new.setdefault(key, [])
        for o in old.get(key) or []:
            if not o.get("edited"):
                continue
            m = next((x for x in lst if _match(x, o)), None)
            if m is None:
                lst.append(dict(o))
            else:
                m.update({k: o[k] for k in EDIT_FIELDS[key] if k in o}, edited=o["edited"])
            n += 1
        lst.sort(key=lambda x: (x.get("period") or 0, float(x.get("game_s") or 0)))
    return n


def edit(game, goals=None, penalties=None):
    """the Floorballflash tool's edit table: entries whose values differ from the file (or new
    ones) are marked edited with the date"""
    import datetime as dt
    d = game.read_json("flash")
    stamp = f"edited in the Studio {dt.date.today().isoformat()}"
    for key, rows in (("goals", goals), ("penalties", penalties)):
        if rows is None:
            continue
        old = d.get(key) or []
        out = []
        for r in rows:
            r = {k: v for k, v in r.items() if k in EDIT_FIELDS[key] or k == "edited"}
            for k in ("scorer", "assist", "player"):
                if k in r:
                    r[k] = str(r[k]).strip() or None
            r["period"], r["game_s"] = int(r.get("period") or 1), float(r.get("game_s") or 0)
            prev = next((o for o in old if _match(o, r)), None)
            if prev is None or any(str(prev.get(k)) != str(r.get(k)) for k in EDIT_FIELDS[key] if k in r):
                r = {**(prev or {}), **r, "edited": stamp}
            else:
                r = {**prev, **r}
            out.append(r)
        out.sort(key=lambda x: (x["period"], x["game_s"]))
        d[key] = out
    game.write_json("flash", d)
    return d


def choose_side(game, side, remember=True):
    """the person's answer: our side in this game (saved in game.json) and, remember = True, that
    team's name as this computer's Floorballflash team (later games find it themselves)"""
    if side not in ("home", "away"):
        raise FlashError("side must be home or away")
    from ..core.settings import save_game
    st = game.settings()
    st["flash_us"] = side
    save_game(game.settings_file, st)
    sides = game.read_json("flash_sides") if game.exists("flash_sides") else {}
    if remember and sides.get(side):
        game.config.data.setdefault("us", {})["flash_team"] = sides[side]
        game.config.save()
    return sides.get(side)


def fetch_step(game, log=print, **_):
    st = game.settings()
    if not st.get("flash_game_id"):
        raise FlashError("no flash_game_id in the game settings")
    from ..core.settings import us
    name = (game.config.data.get("us") or {}).get("flash_team") or us(st, game.config)[0]
    raw = fetch_raw(st["flash_game_id"])
    out = None
    for nm in dict.fromkeys([name, us(st, game.config)[0]]):    # the remembered team, then this game's name
        try:
            out = convert(raw, nm, st.get("flash_us"))
            break
        except FlashSideError as e:
            err = e
    if out is None:
        game.write_json("flash_sides", {"game_id": raw["id"], "home": err.home, "away": err.away})
        raise err
    if game.exists("flash"):            # #34: edits made in the Studio survive a re-fetch
        n = keep_edits(game.read_json("flash"), out)
        if n:
            log(f"{n} edited goal / penalty entries kept")
    game.write_json("flash", out)
    # fill empty game settings from it
    changed = False
    for k, v in (("date", out["date"]), ("score", out["score"])):
        if not st.get(k) and v:
            st[k] = v
            changed = True
    p = st["periods"]
    if out.get("periods") in (1, 2, 3) and out.get("period_s") and \
            (p["count"], p["minutes"]) != (out["periods"], out["period_s"] / 60):
        p["count"], p["minutes"] = out["periods"], out["period_s"] / 60
        p["we_defend"] = (p["we_defend"] + [p["we_defend"][-1]] * 3)[:p["count"]]
        changed = True
    opp = out["away"] if out["us"] == "home" else out["home"]
    if not st["opponent"].get("name"):
        st["opponent"]["name"] = opp
        changed = True
    if changed:
        from ..core.settings import save_game
        save_game(game.settings_file, st)
    log(f"Floorballflash {out['game_id']}: {out['home']} – {out['away']} {out['score']} (ours: {out['us']}), "
        f"{len(out['roster'])} players, {len(out['goals'])} goals, {len(out['penalties'])} penalties")
    return out
