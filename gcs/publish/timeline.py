"""Shifts timeline (#29): the old shifts.py page, scrollable, time running down, one column
per player in lineup order, clock stops squeezed, goals / penalties marked, hover details per
shift. A media export (Tables > Shifts timeline) written from data/shifts.csv + the clock."""
import base64
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..clock.model import GameClock
from ..data import lineup as LU

FPS = 25.0      # set per game in run()
FAMILY = "League Spartan"
PURPLE = "#4a1d71"


def font_face_css():
    out = []
    d = Path(__file__).resolve().parents[1] / "ui" / "web" / "assets"
    for w, num in (("Regular", 400), ("SemiBold", 600), ("Bold", 700)):
        f = d / f"LeagueSpartan-{w}.ttf"
        if f.exists():
            out.append(f"@font-face {{ font-family:'{FAMILY}'; font-weight:{num}; font-style:normal;"
                       f" src:url(data:font/ttf;base64,{base64.b64encode(f.read_bytes()).decode()}) format('truetype'); }}")
    return "\n".join(out)


_CLOCK = None


def fmt(sec):
    if sec is None or not np.isfinite(sec):
        return ""
    return f"{int(sec // 60):02d}:{int(sec % 60):02d}"


def game_time(frames, clock):
    return _CLOCK.game_time(frames)


def clock_events(clock):
    """Stops with type and game time, per period."""
    ev = []
    for k, q in enumerate(clock["periods"], 1):
        types = q.get("types") or [None] * len(q["stops"])
        for (f0, f1), t in zip(q["stops"], types):
            _, gs = game_time([max(f0 - 1, q["start_frame"])], clock)
            ev.append({"period": k, "f0": f0, "f1": f1, "type": t or "stop",
                       "game": float(gs[0]) if np.isfinite(gs[0]) else 0.0})
    return ev


def write_html(sh, sp, clock, events, path, goalies, title, lines=None):
    """Scrollable timeline: time runs down, one column per player (in lineup
    order: line 1 G LW C RW LD RD, line 2, ...; without a lineup goalie first)."""
    PPS = 2.0  # pixels per real second
    GAP = 60   # pixels between the periods
    if lines:
        players = list(sp.index)
        ln, sl = LU.line_name(lines), LU.slot_of(lines)
        sub = {p: (f"{ln[p].replace('Line ', 'L')} {sl[p]}" if p in ln else "")
               for p in players}
    else:
        players = sorted(sh.player.unique(), key=lambda x: (x not in goalies, int(x)))
        sub = {p: ("G" if p in goalies else "") for p in players}
    STOP = 5   # pixels for a clock stop (stoppages are left out of the timeline)
    # piecewise map frame -> pixel per period: running stretches at PPS px per second,
    # every stretch with the clock stopped squeezed to STOP px
    maps, offs, y = [], [], 0.0
    for q in clock["periods"]:
        offs.append(y)
        fx, px = [q["start_frame"]], [0.0]
        for f0, f1, _ in q["running"]:
            if f0 > fx[-1]:
                fx.append(f0); px.append(px[-1] + STOP)
            fx.append(f1); px.append(px[-1] + (f1 - max(f0, fx[-2])) / FPS * PPS)
        if q["end_frame"] > fx[-1]:
            fx.append(q["end_frame"]); px.append(px[-1] + STOP)
        maps.append((np.array(fx, float), np.array(px)))
        y += px[-1] + GAP
    height = y - GAP

    def Y(k, frame):
        fx, px = maps[k - 1]
        return offs[k - 1] + float(np.interp(frame, fx, px))

    score = {"own": 0, "opp": 0}
    ev_html, ticks = [], []
    for e in sorted(events, key=lambda e: e["f0"]):
        top = Y(e["period"], e["f0"])
        h = max(2.0, Y(e["period"], e["f1"]) - top)
        ev_html.append(f'<div class="stop" style="top:{top:.1f}px;height:{h:.1f}px"></div>')
        if e["type"] == "penalty":
            ev_html.append(f'<div class="ev pen" style="top:{top:.1f}px"><span>P{e["period"]} '
                           f'{fmt(e["game"])} &nbsp;penalty</span></div>')
    # goals from the clock's goal list (a goal need not have a typed stop)
    for gl in sorted(clock.get("goals", []), key=lambda x: x["frame"]):
        k = gl.get("period") or next((i for i, q in enumerate(clock["periods"], 1)
                                      if q["start_frame"] <= gl["frame"] <= q["end_frame"]), 1)
        us = gl["team"] == "own"
        score["own" if us else "opp"] += 1
        _, gs = game_time([gl["frame"]], clock)
        later = [r[2] for r in clock["periods"][k - 1]["running"] if r[0] >= gl["frame"]]
        gt = float(gs[0]) if np.isfinite(gs[0]) else (later[0] if later else 0.0)
        txt = (f'P{k} {fmt(gt)} &nbsp;GOAL {"us" if us else "them"} &nbsp;'
               f'{score["own"]}:{score["opp"]}')
        ev_html.append(f'<div class="ev goal {"us" if us else "them"}" '
                       f'style="top:{Y(k, gl["frame"]):.1f}px"><span>{txt}</span></div>')
    # game-minute ticks
    for k, q in enumerate(clock["periods"], 1):
        for m in range(0, int(q["game_seconds"] // 60) + 1):
            for f0, f1, t0 in q["running"]:
                if t0 <= m * 60 < t0 + (f1 - f0) / FPS or (m == 0 and t0 == 0):
                    fr = f0 + (m * 60 - t0) * FPS
                    ticks.append(f'<div class="tick{" major" if m % 5 == 0 else ""}" '
                                 f'style="top:{Y(k, fr):.1f}px"><span>{m:02d}:00</span></div>')
                    break
        ticks.append(f'<div class="phead" style="top:{offs[k - 1] - 28:.1f}px">Period {k}</div>')

    cols = []
    for pl in players:
        bars = []
        for r in sh[sh.player == pl].itertuples():
            top = Y(r.period, r.start_frame)
            h = max(2.0, Y(r.period, r.end_frame) - top)
            info = {"Player": f"#{pl}", "Shift": f"{r.shift} (period {r.period})",
                    "Start": f"{r.start_game} game, {r.start} video",
                    "Length": f"{r.length_s:.0f} s ({r.game_length_s:.0f} s clock running)",
                    "Distance": f"{r.distance_m:.0f} m ({r.m_per_min:.0f} m/min)",
                    "Speed": f"max {r.max_speed_kmh:.1f} km/h, {r.sprints} sprints",
                    "> 15 km/h": f"{r.hi_dist_m:.0f} m",
                    "Plus/minus": f"{r.plus_minus:+d} ({r.goals_for}:{r.goals_against})",
                    "Rest before": "" if not np.isfinite(r.rest_before_s) else f"{r.rest_before_s:.0f} s",
                    "With": " ".join(f"#{x}" for x in str(sh.at[r.Index, "with"]).split()
                                     if x != "nan")}
            data = html.escape(json.dumps(info), quote=True)
            mark = "pm-plus" if r.goals_for > r.goals_against else (
                "pm-minus" if r.goals_against > r.goals_for else "")
            rows_ = "".join(f"<div><span>{html.escape(k)}</span><b>{html.escape(v)}</b></div>"
                            for k, v in info.items() if v)
            flip = " flip" if players.index(pl) >= len(players) / 2 else ""
            bars.append(f'<details class="bar {mark}{flip}" name="shift" style="top:{top:.1f}px;'
                        f'height:{h:.1f}px" data-info="{data}"><summary aria-label="#{html.escape(pl)} '
                        f'shift {r.shift}"></summary><div class="info">{rows_}'
                        f'<p class="close">tap the shift again to close</p></div></details>')
        cols.append(f'<div class="col">{"".join(bars)}</div>')
    heads = "".join(f'<div class="h"><span class="hash">#</span>{html.escape(pl)}'
                    f'<small>{html.escape(sub[pl])}</small></div>' for pl in players)
    tcols = ["shifts", "toi_min", "toi_game_min", "median_shift_s", "median_rest_s",
             "distance_km", "m_per_min", "hi_dist_m", "sprints", "max_speed_kmh", "plus_minus"]
    tnames = ["Shifts", "Time played (min)", "Game time played (min)", "Median shift s", "Median rest s",
              "Distance km", "m/min", "> 15 km/h m", "Sprints", "Max km/h", "+/-"]
    def cell(c, v):
        if not np.isfinite(v):
            return "<td>–</td>"
        return f"<td>{int(v):+d}</td>" if c == "plus_minus" else f"<td>{v:g}</td>"
    trows = "".join("<tr><th>#" + html.escape(pl) + (f" <small>{html.escape(sub[pl])}</small>"
                                                     if sub[pl] else "") + "</th>"
                    + "".join(cell(c, float(sp.loc[pl, c])) for c in tcols) + "</tr>"
                    for pl in players)
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Shifts {html.escape(title)}</title>
<style>
{font_face_css()}
:root {{ --bg:#ffffff; --ink:#1f1f1f; --ink2:#5a5a5a; --line:#e6e6e6; --stop:#d6d6dc;
  --bar:{PURPLE}; --bar-hi:#7a4bb0; --us:{PURPLE}; --them:#8a8a8a; --pen:#b06a00;
  --tip:#ffffff; --tipb:#d0d0d0; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{
  --bg:#17151b; --ink:#ececec; --ink2:#a8a8a8; --line:#2c2a31; --stop:#3a3842;
  --bar:#a77fd8; --bar-hi:#c6a6ee; --us:#a77fd8; --them:#9a9a9a; --pen:#e0a040;
  --tip:#211f26; --tipb:#3a3740; }} }}
:root[data-theme="dark"] {{ --bg:#17151b; --ink:#ececec; --ink2:#a8a8a8; --line:#2c2a31;
  --stop:#3a3842; --bar:#a77fd8; --bar-hi:#c6a6ee; --us:#a77fd8; --them:#9a9a9a;
  --pen:#e0a040; --tip:#211f26; --tipb:#3a3740; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink);
  font:15px/1.4 "League Spartan", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
header {{ padding:16px; }}
h1 {{ font-size:20px; margin:0 0 4px; }}
.sub {{ color:var(--ink2); font-size:13px; }}
.tablewrap {{ overflow-x:auto; padding:0 16px 12px; }}
table {{ border-collapse:collapse; font-size:12px; font-variant-numeric:tabular-nums; }}
th, td {{ padding:3px 8px; text-align:right; border-bottom:1px solid var(--line); }}
thead th {{ color:var(--ink2); font-weight:600; white-space:nowrap; }}
.wrap {{ padding:0 16px 40px; }}
.grid {{ --axis:64px; position:relative; display:grid;
  grid-template-columns:var(--axis) repeat({len(players)}, minmax(0, 1fr)); }}
.heads {{ position:sticky; top:0; z-index:5; background:var(--bg); border-bottom:1px solid var(--line); }}
.h {{ text-align:center; font-weight:600; padding:6px 0; }}
.h small, th small {{ display:block; font-weight:400; font-size:10px; color:var(--ink2); }}
th small {{ display:inline; }}
.body {{ position:relative; height:{height:.0f}px; margin-top:34px; }}
.col {{ position:relative; border-left:1px solid var(--line); }}
.axis {{ position:relative; }}
.bar {{ position:absolute; left:22%; right:22%; background:var(--bar); border-radius:4px;
  margin:0; -webkit-tap-highlight-color:transparent; }}
.bar > summary {{ display:block; height:100%; list-style:none; cursor:pointer; outline:none;
  position:relative; }}
.bar > summary::-webkit-details-marker {{ display:none; }}
.bar > summary::before {{ content:""; position:absolute; inset:0 -8px; }}
.bar:hover, .bar:focus-within, .bar.sel, .bar[open] {{ background:var(--bar-hi);
  box-shadow:0 0 0 2px var(--bg), 0 0 0 3px var(--bar); }}
/* details without JavaScript (e.g. in-app previews that do not run scripts) */
.info {{ display:none; }}
.bar[open] > .info {{ display:block; position:absolute; top:0; left:calc(100% + 10px); z-index:30;
  width:270px; background:var(--tip); border:1px solid var(--tipb); border-radius:6px;
  padding:8px 10px; font-size:12px; color:var(--ink); box-shadow:0 4px 14px rgba(0,0,0,.15); }}
.bar.flip[open] > .info {{ left:auto; right:calc(100% + 10px); }}
.info div {{ display:flex; gap:10px; justify-content:space-between; }}
.info span {{ color:var(--ink2); }}
.info b {{ font-variant-numeric:tabular-nums; text-align:right; }}
.info .close {{ display:none; }}
.js .info {{ display:none !important; }}
.stops {{ position:absolute; left:var(--axis); right:0; top:0; bottom:0; z-index:0; }}
.overlay {{ position:absolute; left:var(--axis); right:0; top:0; bottom:0; pointer-events:none; z-index:2; }}
.stop {{ position:absolute; left:0; right:0; background:var(--stop); }}
.ev {{ position:absolute; left:calc(-1 * var(--axis)); right:0; border-top:2px solid var(--them); }}
.ev.us {{ border-top-color:var(--us); }}
.ev.pen {{ border-top:2px dashed var(--pen); }}
.ev span {{ position:absolute; left:calc(var(--axis) + 4px); top:-19px; font-size:11px; font-weight:600;
  background:var(--bg); padding:0 4px; color:var(--ink); white-space:nowrap; }}
.tick {{ position:absolute; left:0; width:var(--axis); border-top:1px solid var(--line); }}
.tick span {{ position:absolute; top:-8px; left:4px; font-size:10px; color:var(--ink2);
  font-variant-numeric:tabular-nums; background:var(--bg); }}
.tick.major span {{ color:var(--ink); font-weight:600; }}
.phead {{ position:absolute; left:0; font-weight:700; font-size:13px; white-space:nowrap; }}
.legend {{ display:flex; gap:16px; flex-wrap:wrap; font-size:12px; color:var(--ink2); padding:0 16px 12px; }}
.legend i {{ display:inline-block; width:14px; height:10px; vertical-align:middle; margin-right:4px; border-radius:2px; }}
#tip {{ position:fixed; z-index:20; pointer-events:none; display:none; background:var(--tip);
  border:1px solid var(--tipb); border-radius:6px; padding:8px 10px; font-size:12px;
  box-shadow:0 4px 14px rgba(0,0,0,.15); max-width:280px; }}
#tip div {{ display:flex; gap:10px; justify-content:space-between; }}
#tip b {{ font-variant-numeric:tabular-nums; }}
#tip span {{ color:var(--ink2); }}
#tip .close {{ display:none; }}
@media (max-width: 640px) {{
  header {{ padding:12px; }}
  .wrap, .tablewrap, .legend {{ padding-left:8px; padding-right:8px; }}
  .grid {{ --axis:40px; }}
  .h {{ font-size:11px; padding:6px 0; }}
  .h .hash {{ display:none; }}
  .tick span {{ font-size:9px; left:2px; }}
  .ev span {{ font-size:10px; }}
  .bar {{ left:16%; right:16%; border-radius:3px; }}
  th:first-child, td:first-child {{ position:sticky; left:0; background:var(--bg); }}
  #tip {{ left:8px !important; right:8px; top:auto !important; bottom:8px; max-width:none;
    font-size:14px; padding:12px 14px; }}
  #tip .close {{ display:block; color:var(--ink2); font-size:12px; margin-top:6px; text-align:center; }}
  .bar[open] > .info, .bar.flip[open] > .info {{ position:fixed; left:8px; right:8px; top:auto;
    bottom:8px; width:auto; font-size:14px; padding:12px 14px; }}
  .info .close {{ display:block; color:var(--ink2); font-size:12px; margin:6px 0 0; text-align:center; }}
}}
</style></head><body>
<header><h1>Shifts {html.escape(title)}</h1>
<div class="sub">Time runs downwards (game time, clock running, 1 s = {PPS:g} px; clock
stops are left out and shown as thin gray lines); left: game clock.
Hover, tap or focus a shift for details. Final score {score["own"]}:{score["opp"]} (us : them).</div></header>
<div class="legend"><span><i style="background:var(--bar)"></i>shift on the rink</span>
<span><i style="background:var(--stop);height:4px"></i>clock stopped (left out)</span>
<span><i style="background:var(--us);height:2px"></i>our goal</span>
<span><i style="background:var(--them);height:2px"></i>their goal</span>
<span><i style="border-top:2px dashed var(--pen);height:0"></i>penalty</span></div>
<div class="tablewrap"><table><thead><tr><th></th>{"".join(f"<th>{t}</th>" for t in tnames)}</tr></thead>
<tbody>{trows}</tbody></table></div>
<div class="wrap"><div class="grid heads"><div class="h"></div>{heads}</div>
<div class="grid body"><div class="axis">{"".join(ticks)}</div>
<div class="stops">{"".join(x for x in ev_html if 'class="stop"' in x)}</div>{"".join(cols)}
<div class="overlay">{"".join(x for x in ev_html if 'class="stop"' not in x)}</div></div></div>
<div id="tip" role="tooltip"></div>
<script>
document.documentElement.classList.add("js");
const tip = document.getElementById("tip");
const small = matchMedia("(max-width: 640px)");
let pinned = null;
function show(el, x, y) {{
  const info = JSON.parse(el.dataset.info);
  tip.replaceChildren();
  for (const [k, v] of Object.entries(info)) {{
    if (!v) continue;
    const row = document.createElement("div");
    const a = document.createElement("span"); a.textContent = k;
    const b = document.createElement("b"); b.textContent = v;
    row.append(a, b); tip.append(row);
  }}
  const c = document.createElement("p"); c.className = "close";
  c.textContent = "tap anywhere to close"; tip.append(c);
  tip.style.display = "block";
  if (small.matches) return;  // bottom panel on phones (CSS)
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = Math.max(8, Math.min(x + 14, innerWidth - w - 8)) + "px";
  tip.style.top = Math.max(8, Math.min(y + 14, innerHeight - h - 8)) + "px";
}}
function hide() {{
  tip.style.display = "none";
  if (pinned) pinned.classList.remove("sel");
  pinned = null;
}}
for (const el of document.querySelectorAll(".bar")) {{
  el.addEventListener("pointermove", e => {{
    if (e.pointerType === "mouse" && !pinned) show(el, e.clientX, e.clientY);
  }});
  el.addEventListener("pointerleave", e => {{
    if (e.pointerType === "mouse" && !pinned) tip.style.display = "none";
  }});
  const sum = el.querySelector("summary");
  sum.addEventListener("click", e => {{  // tap on phones, click on desktop: keep it open
    e.preventDefault();  // the scripted panel replaces the built-in open/close
    e.stopPropagation();
    if (pinned === el) {{ hide(); return; }}
    hide();
    pinned = el; el.classList.add("sel");
    show(el, e.clientX, e.clientY);
  }});
  sum.addEventListener("focus", () => {{
    if (pinned) return;
    const r = el.getBoundingClientRect(); show(el, r.right, r.top);
  }});
  sum.addEventListener("blur", () => {{ if (!pinned) tip.style.display = "none"; }});
}}
document.addEventListener("click", hide);
document.addEventListener("keydown", e => {{ if (e.key === "Escape") hide(); }});
</script></body></html>"""
    with open(path, "w") as fh:
        fh.write(page)
    pass



def run(game, dest, title=None, log=print, **_):
    """write the timeline page to dest (.html file, or a folder: <dest>/shifts_timeline.html)"""
    global FPS, _CLOCK
    clock = GameClock.of(game)
    _CLOCK = clock
    FPS = clock.fps
    sh = pd.read_csv(game.path("shifts"), dtype={"player": str})
    sp = pd.read_csv(game.path("shift_players"), dtype={"player": str}, index_col=0)
    sp.index = sp.index.astype(str)
    lines = LU.load(game.path("lineup")) if game.exists("lineup") else None
    gks = set(LU.goalies(lines)) if lines else {"1"}
    st = game.settings()
    p = Path(dest)
    if p.suffix.lower() != ".html":
        p = p / "shifts_timeline.html"
    p.parent.mkdir(parents=True, exist_ok=True)
    data = {**clock.data, "periods": clock.periods}
    if not title and not st.get("title"):
        from ..core.settings import us as us_names
        opp = (st.get("opponent") or {}).get("name") or (st.get("opponent") or {}).get("short") or ""
        title = f"{us_names(st, game.config)[0]} – {opp}" + (f" ({st['date']})" if st.get("date") else "")
    write_html(sh, sp, data, clock_events(data), str(p), gks, title or st.get("title"), lines)
    log(f"{p}")
    return p
