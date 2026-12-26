"use strict";
/* Game Center, static public version (made by Game Center Studio, AGPL-3.0). Data:
   data/games.json (one entry per game, "file" = its data file), data/<game>.json (the
   Studio's Game Center upload), data/<game>_summary.json (season page totals) and
   data/competitions.json ([{id, name, season}]). Our team's name and color come from the data
   (us, us_color). No login, no edit mode: the Studio export rewrites the files. */

const LEAD = 2;   // s of video before a clicked event
let GAMES = [], COMPS = [], SUMS = {}, D = null, P = [], player = null, ready = false, LIST = [], curIdx = -1, NOW = 0;
const st = {
  types: { goal: true, shot: true, penalty: true, shift: true },
  team: "", outcome: "", player: "", tab: "events",
  show: { opp: true, numbers: true, trails: true, names: false },
  measure: false, pair: [], sync: 0,
  until: false,   // stats only up to the moment the video shows (not the default; not the Shifts tab)
  sp: "",         // player selected in the Shifts tab (independent of the Events filter st.player)
  only: false,    // play only st.sp's shifts
  chip: "time",   // cards under the video: "time" (shift time) or "speed"
};
try { Object.assign(st.show, JSON.parse(localStorage.getItem("fb_show") || "{}")); } catch (e) {}
try { st.tab = localStorage.getItem("fb_tab") || "events"; st.chip = localStorage.getItem("fb_chip") || "time"; } catch (e) {}
const $ = id => document.getElementById(id);
const fmt = s => { s = Math.max(0, s); return String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(Math.floor(s % 60)).padStart(2, "0"); };
const pct = (a, b) => b ? Math.round(100 * a / b) + " %" : "–";
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const sum = (a, f) => a.reduce((s, x) => s + (f ? f(x) : x), 0);
function uiColor(hex) {   // team colour readable on the dark page: dark colours mixed with white
  const n = parseInt(hex.slice(1), 16), c = [n >> 16, (n >> 8) & 255, n & 255];
  const L = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
  if (L >= 95) return hex;
  const t = Math.min(0.6, (95 - L) / 95 + 0.25);
  return "#" + c.map(v => Math.round(v + (255 - v) * t).toString(16).padStart(2, "0")).join("");
}
const US_DEFAULT = "#3f6fb5";
function mix(hex, t, to = 255) {   // toward white (to = 255) or black (to = 0) by t
  const n = parseInt(hex.slice(1), 16), c = [n >> 16, (n >> 8) & 255, n & 255];
  return "#" + c.map(v => Math.round(v + (to - v) * t).toString(16).padStart(2, "0")).join("");
}
let UC = usColors(US_DEFAULT);
function usColors(hex) {   // our team color: fill, lighter, text on the dark page, goalie (darker)
  hex = /^#[0-9a-fA-F]{6}$/.test(hex || "") ? hex : US_DEFAULT;
  return { c: hex, l: mix(hex, .3), t: uiColor(mix(hex, .45)), g: mix(hex, .4, 0) };
}
function setUs(hex) {
  UC = usColors(hex);
  const r = document.documentElement.style;
  r.setProperty("--us", UC.c); r.setProperty("--us-l", UC.l); r.setProperty("--us-t", UC.t);
}
function textOn(hex) {
  const n = parseInt(hex.slice(1), 16), r = n >> 16, g = (n >> 8) & 255, b = n & 255;
  return (0.299 * r + 0.587 * g + 0.114 * b) > 160 ? "rgba(0,0,0,.9)" : "rgba(255,255,255,.9)";
}

// ---------- routing: #  |  #<game>
async function route() {
  const [g, arg] = location.hash.slice(1).split("/");
  if (g === "season" && COMPS.some(c => c.id === arg)) return showSeason(arg);
  if (!g || !GAMES.some(q => q.game === g)) return showMenu();
  if (!D || D.game !== g) await loadGame(g);
  showGame();
}
window.addEventListener("hashchange", route);
$("backBtn").onclick = () => { location.hash = ""; };

const compName = id => { const c = COMPS.find(c => c.id === id); return c ? c.name + " " + c.season : "Other games"; };
function showMenu() {
  if (ready) player.pauseVideo();
  $("menuView").hidden = false; $("gameView").hidden = true; $("seasonView").hidden = true; $("backBtn").hidden = true;
  $("title").textContent = ""; document.title = "Game Center";
  // one block per competition-season (newest first), its games newest first
  const ids = [...new Set(GAMES.slice().reverse().map(q => q.comp || ""))];
  $("menuBody").innerHTML = (ids.length ? "" : '<p class="note">No games yet.</p>')
    + ids.map(id => `<div class="comp"><div class="comphead"><h2>${esc(compName(id))}</h2>
      ${id && GAMES.some(q => q.comp === id) ? `<button class="btn solid" data-season="${esc(id)}">Season stats</button>` : ""}</div>
      <div class="cards">${GAMES.slice().reverse().filter(q => (q.comp || "") === id).map(card).join("")}
      </div></div>`).join("");
  for (const c of document.querySelectorAll(".card[data-g]")) c.onclick = () => { location.hash = c.dataset.g; };
  for (const b of document.querySelectorAll("[data-season]")) b.onclick = () => { location.hash = "season/" + b.dataset.season; };
}
function card(q) {
    const [a, b] = q.score.split(":"), c = q.them_color || "#8a8a8a";
    return `<div class="card" data-g="${esc(q.game)}">
      <div class="thumb" style="background-image:url(https://i.ytimg.com/vi/${esc(q.youtube)}/hqdefault.jpg)">
        <div class="score"><span style="background:${usColors(q.us_color).c};color:${textOn(usColors(q.us_color).c)}">${esc(q.us || "")} ${esc(a)}</span><span style="background:${c};color:${textOn(c)}">${esc(b)} ${esc(q.them)}</span></div></div>
      <div class="body"><div class="tag">${esc(compName(q.comp))}</div><div class="date">${esc(q.date || "")}</div><div class="ttl">${esc(q.title)}</div>
      <div class="meta">${q.shots ? `Shot attempts ${q.shots[0]} : ${q.shots[1]}` : ""}</div></div></div>`;
}
function showGame() {
  $("menuView").hidden = true; $("seasonView").hidden = true; $("gameView").hidden = false; $("backBtn").hidden = false;
  $("title").textContent = D.title + "  " + D.score;
  document.title = D.title + " · Game Center";
  $("ytAll").href = ytAt(0);
  setTab(st.tab);
  if (!player && window.YT && YT.Player) makePlayer();
}
for (const b of $("rtabs").children) b.onclick = () => setTab(b.dataset.t);
function setTab(t) {
  st.tab = t;
  try { localStorage.setItem("fb_tab", t); } catch (e) {}
  for (const b of $("rtabs").children) b.classList.toggle("on", b.dataset.t === t);
  for (const k of ["events", "shifts", "lines", "team"]) $("t-" + k).hidden = k !== t;
  layout();
  if (t === "team") renderTeam();
  if (t === "lines") renderLines();
  if (MOBILE && t === "events") drawShotMap(-1e9);
  if (t === "shifts") renderPlayers(true);
}

// ---------- time: YouTube seconds <-> game-video frame (fakepan --full-game stretches)
function v2f(v) {
  let s = D.segments[0];
  for (const q of D.segments) if (v >= q[0]) s = q;
  return (s[1] + Math.min(v - s[0], s[2])) * D.fps;
}
function f2v(f) {
  const t = f / D.fps;
  let best = null;
  for (const q of D.segments) {
    if (t >= q[1] && t <= q[1] + q[2]) return q[0] + t - q[1];
    const d = t < q[1] ? q[1] - t : t - q[1] - q[2];
    if (!best || d < best[0]) best = [d, t < q[1] ? q[0] : q[0] + q[2] - 0.1];
  }
  return best[1];
}
function clockAt(f) {   // [s in the period, period] as overlay.clock_seconds
  const ps = D.periods;
  for (let k = 0; k < ps.length; k++) {
    const q = ps[k];
    if (f < q.start || f > q.end) continue;
    let t = 0;
    for (const [a, b, t0] of q.running) if (a <= f) t = t0 + (Math.min(f, b) - a) / D.fps;
    return [Math.min(t, 1200), k + 1];
  }
  const after = ps.map((q, k) => f > q.end ? k : -1).filter(k => k >= 0);
  const before = ps.map((q, k) => f < q.start ? k : -1).filter(k => k >= 0);
  if (before.length && (!after.length || ps[before[0]].start - f < f - ps[after[after.length - 1]].end))
    return [0, before[0] + 1];
  return [1200, (after.length ? after[after.length - 1] : 0) + 1];
}
const clockText = f => { const [t, k] = clockAt(f); return "P" + k + " " + fmt(t); };
const running = f => D.periods.some(q => q.running.some(([a, b]) => a <= f && f < b));

// ---------- positions (delta-coded sample index, cm)
function prep() {
  P = D.players.map(p => {
    const f = new Int32Array(p.f.length);
    let a = 0;
    for (let i = 0; i < f.length; i++) { a += p.f[i]; f[i] = a; }
    return { ...p, f, x: Int16Array.from(p.x), y: Int16Array.from(p.y), lo: f[0], hi: f[f.length - 1],
      sh: p.team === "own" ? D.shifts.filter(s => s[0] === p.id) : null };
  });
}
function posAt(p, q) {
  if (q < p.lo || q > p.hi + 1) return null;
  const f = p.f;
  let lo = 0, hi = f.length - 1;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (f[m] <= q) lo = m; else hi = m - 1; }
  const d = q - f[lo];
  if (lo + 1 < f.length && f[lo + 1] - f[lo] === 1)
    return [(p.x[lo] + (p.x[lo + 1] - p.x[lo]) * d) / 100, (p.y[lo] + (p.y[lo + 1] - p.y[lo]) * d) / 100];
  return d <= 1 ? [p.x[lo] / 100, p.y[lo] / 100] : null;
}

// ---------- names
const OUT = { goal: "Goal", saved: "Saved", wide: "Wide", blocked: "Blocked", post: "Post" };
const teamName = t => t === "own" ? D.us : D.them;
const own = n => P.find(q => q.id === n && q.team === "own");
function pname(n, long) { if (!n) return ""; const p = own(n); return "#" + n + ((st.show.names || long) && p && p.name ? " " + p.name : ""); }
const lineName = v => v == null || v === "" ? "" : String(v).toLowerCase() === "rotation" ? "Rotation" : /^\d+$/.test(v) ? "Line " + v : String(v);

// ---------- events
function events() {
  const out = [];
  for (const e of D.events) {
    if (!st.types[e.type]) continue;
    if (st.team && e.team !== st.team) continue;
    if (e.type === "shot") {
      if (st.outcome === "ongoal" && !(e.outcome === "saved" || e.goal)) continue;
      if (st.outcome && st.outcome !== "ongoal" && e.outcome !== st.outcome) continue;
      if (st.player && e.shooter !== st.player) continue;
    } else if (e.type === "goal") {
      if (st.outcome && !["goal", "ongoal"].includes(st.outcome)) continue;
      if (st.player && e.scorer !== st.player && e.assist !== st.player) continue;
    } else if (e.type === "penalty") {
      if (st.outcome || (st.player && e.player !== st.player)) continue;
    } else if (st.outcome || st.player) continue;
    out.push(e);
  }
  if (st.types.shift && st.player && st.team !== "opp" && !st.outcome) {
    let n = 0;
    for (const s of D.shifts) if (s[0] === st.player)
      out.push({ type: "shift", frame: s[1], end: s[2], len: s[3], dist: s[4], team: "own", n: ++n });
  }
  return out.sort((a, b) => a.frame - b.frame);
}
const epn = (n, long) => esc(pname(n, long));   // names come from uploaded files: always escaped in HTML
function evText(e) {
  if (e.type === "goal") {
    const who = e.team === "own" ? (e.scorer ? epn(e.scorer) : "") + (e.assist ? " (A " + epn(e.assist) + ")" : "") : "";
    return ["<b>" + esc(e.score) + "</b> Goal " + esc(teamName(e.team)), who];
  }
  if (e.type === "shot") {
    const who = e.team === "own" && e.shooter ? epn(e.shooter) + " · " : "";
    const det = [e.xg != null ? "xG " + e.xg.toFixed(2) : "", e.dist != null ? e.dist.toFixed(1) + " m" : "", e.slot ? "slot" : "", e.rebound ? "rebound" : "",
      e.strength && e.strength !== "5v5" ? esc(e.strength) : ""].filter(Boolean).join(" · ");
    return ["Shot " + esc(teamName(e.team)) + " · " + esc(OUT[e.outcome] || e.outcome || "?"), who + det];
  }
  if (e.type === "penalty") return ["Penalty " + esc(teamName(e.team)) + (e.minutes ? " · " + e.minutes + " min" : ""),
    [e.team === "own" && e.player ? epn(e.player) : "", e.code ? "rule " + esc(e.code) : ""].filter(Boolean).join(" · ")];
  if (e.type === "shift") return ["Shift " + e.n + " · " + epn(st.player), fmt(e.len) + " · " + e.dist + " m"];
  return [e.type, ""];
}
function evColor(e) {
  if (e.type === "goal") return "var(--goal)";
  if (e.type === "penalty") return "#e05555";
  if (e.type === "shift") return "#5aa0d8";
  return e.team === "own" ? "var(--us-t)" : D.ui_them;
}
function renderList() {
  LIST = events();
  const el = $("list");
  el.innerHTML = "";
  LIST.forEach(e => {
    const [a, b] = evText(e);
    const d = document.createElement("div");
    d.className = "ev";
    const faint = e.type === "shot" && !(e.outcome === "saved" || e.goal);
    d.innerHTML = `<span class="t">${clockText(e.frame)}</span><span class="dot" style="background:${evColor(e)};${faint ? "opacity:.45" : ""}"></span><span><div class="ttl">${a}</div><div class="sub">${b || ""}</div></span>`;
    d.onclick = () => jump(e.frame);
    el.appendChild(d);
  });
  $("count").textContent = LIST.length + " events" + (MOBILE ? " · tap one to watch it on YouTube" : "");
  if (MOBILE && st.tab === "events") drawShotMap(-1e9);
  curIdx = -1;
}
const ytAt = sec => `https://youtu.be/${encodeURIComponent(D.youtube)}${sec > 0 ? "?t=" + Math.floor(sec) : ""}`;
function jump(frame) {
  if (MOBILE) { window.open(ytAt(f2v(frame) - LEAD), "_blank", "noopener"); return; }   // no embedded video on phones
  if (!ready) return;
  player.seekTo(Math.max(0, f2v(frame) - LEAD), true);
  player.playVideo();
}
function setPlayer(n) {   // Events tab filter only
  st.player = n; $("playerSel").value = n; renderList();
}
function selectSP(n) {    // Shifts tab selection (board, list, cards): not the Events filter
  if (n !== st.sp) st.only = false;
  st.sp = n; status.key = "";
  if (st.tab === "shifts") renderPlayers(true);
}

// ---------- controls
function buildControls() {
  const T = $("types");
  T.innerHTML = "";
  for (const [k, lab] of [["goal", "Goals"], ["shot", "Shots"], ["penalty", "Penalties"], ["shift", "Shifts"]]) {
    if (k === "shift" && MOBILE) continue;   // shifts of the player picked in the Shifts tab (desktop only)
    const b = document.createElement("span");
    b.className = "tg" + (st.types[k] ? " on" : "");
    b.textContent = lab;
    if (k === "shift") b.title = "shifts of the selected player";
    b.onclick = () => { st.types[k] = !st.types[k]; b.classList.toggle("on"); renderList(); };
    T.appendChild(b);
  }
  const G = $("toggles");
  G.innerHTML = "";
  for (const [k, lab] of [["opp", "Opponents"], ["numbers", "Numbers"], ["trails", "Trails"], ["names", "Names"], ["measure", "Distance"]]) {
    if (k === "names" && !D.players.some(p => p.name)) continue;
    const b = document.createElement("span");
    const on = () => k === "measure" ? st.measure : st.show[k];
    b.className = "tg" + (on() ? " on" : "");
    b.textContent = lab;
    if (k === "measure") b.title = "click two players on the board";
    b.onclick = () => {
      if (k === "measure") { st.measure = !st.measure; st.pair = []; }
      else {
        st.show[k] = !st.show[k];
        try { localStorage.setItem("fb_show", JSON.stringify(st.show)); } catch (e) {}
        if (k === "names") { fillPlayers(); renderList(); status.key = ""; }
      }
      b.classList.toggle("on", on());
    };
    G.appendChild(b);
  }
  $("smXg").textContent = hasXG() ? " · larger = higher xG" : "";
  $("optThem").textContent = D.them; $("optUs").textContent = D.us; $("sUsName").textContent = D.us;
  $("sThName").textContent = D.them;
  $("sThBox").style.background = D.them_color;
  $("sThBox").style.color = textOn(D.them_color);
  fillPlayers();
}
function fillPlayers() {
  $("playerSel").innerHTML = '<option value="">All players</option>' + D.own.map(n => {
    const p = own(n);
    return `<option value="${esc(n)}">${esc(pname(n))}${p && p.goalie ? " (G)" : ""}</option>`;
  }).join("");
  $("playerSel").value = st.player;
}
$("teamSel").onchange = e => { st.team = e.target.value; renderList(); };
$("outSel").onchange = e => { st.outcome = e.target.value; renderList(); };
$("playerSel").onchange = e => setPlayer(e.target.value);
function setSync(v) { st.sync = Math.round(v * 10) / 10; $("syncV").textContent = st.sync.toFixed(1) + " s";
  try { localStorage.setItem("fb_sync_" + D.game, st.sync); } catch (e) {} }
$("syncM").onclick = () => setSync(st.sync - 0.1);
$("syncP").onclick = () => setSync(st.sync + 0.1);

// ---------- layout: the video as large as the left column allows, strip below
const ASPECT = 41.2 / 21.2;   // rink + margin
function layout() {
  if ($("gameView").hidden) return;
  const narrow = matchMedia("(max-width: 1100px), (max-height: 600px)").matches;
  const W = $("left").clientWidth;
  const H = narrow ? Infinity : innerHeight - 56 - 28 - 10 - 92;   // header, padding, gap, strip
  const vw = Math.floor(Math.min(W, H / 0.5625));
  $("vbox").style.width = vw + "px"; $("vbox").style.height = Math.round(vw * 0.5625) + "px";
  $("strip").style.width = vw + "px";
  const rw = $("t-" + st.tab).clientWidth - 20;
  if (st.tab === "events") sizeCanvas($("shotmap"), rw, rw / ASPECT);
  if (st.tab === "shifts") sizeCanvas($("board"), rw, rw / ASPECT);
}
addEventListener("resize", () => { layout(); if (MOBILE && st.tab === "events") drawShotMap(-1e9); if (st.tab === "team") renderTeam(); if (st.tab === "lines") renderLines(); if (st.tab === "shifts") renderPlayers(true); });
function sizeCanvas(c, w, h) {
  const dpr = devicePixelRatio || 1;
  c.style.width = w + "px"; c.style.height = h + "px";
  c.width = Math.round(w * dpr); c.height = Math.round(h * dpr);
}

// ---------- rink drawing (any canvas): x 0..40 left -> right, back boards on top
function geoOf(c) { const s = c.width / 41.2; return { s, X: x => (x + 0.6) * s, Y: y => (20.6 - y) * s }; }
function drawRink(c, arrow = true) {
  const g = geoOf(c), ctx = c.getContext("2d"), s = g.s, { X, Y } = g;
  ctx.fillStyle = "#161616"; ctx.fillRect(0, 0, c.width, c.height);
  ctx.fillStyle = "#242424"; ctx.beginPath(); ctx.roundRect(X(0), Y(20), 40 * s, 20 * s, 3 * s); ctx.fill();
  ctx.strokeStyle = "#5a5a5a"; ctx.lineWidth = Math.max(1, s * .12); ctx.stroke();
  ctx.lineWidth = Math.max(1, s * .06); ctx.strokeStyle = "#4a4a4a";
  ctx.beginPath(); ctx.moveTo(X(20), Y(0)); ctx.lineTo(X(20), Y(20)); ctx.stroke();
  ctx.beginPath(); ctx.arc(X(20), Y(10), 3 * s, 0, 7); ctx.stroke();
  for (const [x0, dir] of [[2.85, 1], [37.15, -1]]) {   // 0.65 m behind the goal line
    const rect = (xa, xb, ya, yb) => ctx.strokeRect(Math.min(X(xa), X(xb)), Y(yb), Math.abs(xb - xa) * s, (yb - ya) * s);
    rect(x0, x0 + dir * 4, 7.5, 12.5); rect(x0, x0 + dir, 8.75, 11.25);   // goal area, goalkeeper area
    ctx.fillStyle = "#d0d0d0"; ctx.fillRect(Math.min(X(x0), X(x0 + dir * .65)), Y(10.8), .65 * s, 1.6 * s);
  }
  ctx.fillStyle = "#4a4a4a";
  for (const [x, y] of [[20, 10], [3.5, 1.5], [36.5, 1.5], [3.5, 18.5], [36.5, 18.5], [20, 1.5], [20, 18.5]]) {
    ctx.beginPath(); ctx.arc(X(x), Y(y), s * .15, 0, 7); ctx.fill();
  }
  if (arrow) {   // we attack the left goal (no arrow glyph in the font: drawn)
    const ty = Y(-0.3);
    ctx.fillStyle = ctx.strokeStyle = "#6a6a6a"; ctx.font = `600 ${Math.max(9, Math.round(s * .55))}px system-ui, sans-serif`;
    ctx.textAlign = "left"; ctx.textBaseline = "middle"; ctx.fillText(D.us + " attacks", X(17.6), ty);
    ctx.beginPath(); ctx.moveTo(X(17.2), ty); ctx.lineTo(X(15.4), ty); ctx.moveTo(X(15.9), ty - s * .22); ctx.lineTo(X(15.4), ty); ctx.lineTo(X(15.9), ty + s * .22); ctx.stroke();
  }
  return g;
}
function shotMark(ctx, g, e, hl) {
  if (e.x == null) return;
  const s = g.s, x = g.X(e.x), y = g.Y(e.y), r = Math.max(3, s * (hl ? .55 : .38)) * (e.xg != null ? .7 + 3 * e.xg : 1);   // size: xG
  const col = e.team === "own" ? UC.t : D.ui_them;
  ctx.globalAlpha = hl ? 1 : .85;
  ctx.beginPath();
  if (e.goal) {
    for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + i * Math.PI / 5, rr = i % 2 ? r * .45 : r * 1.3; ctx.lineTo(x + rr * Math.cos(a), y + rr * Math.sin(a)); }
    ctx.closePath(); ctx.fillStyle = "#f2c14e"; ctx.fill();
  } else if (e.outcome === "saved") { ctx.arc(x, y, r, 0, 7); ctx.fillStyle = col; ctx.fill(); }
  else { ctx.arc(x, y, r * .85, 0, 7); ctx.strokeStyle = col; ctx.lineWidth = Math.max(1.5, s * .1); ctx.stroke(); }
  if (hl) { ctx.beginPath(); ctx.arc(x, y, r * 2, 0, 7); ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.stroke(); }
  ctx.globalAlpha = 1;
}
function canvasXY(c, ev) {
  const r = c.getBoundingClientRect();
  return [(ev.clientX - r.left) * c.width / r.width, (ev.clientY - r.top) * c.height / r.height];
}

// ---------- events tab: shot map of the listed shots, the current one highlighted
function drawShotMap(f) {
  const c = $("shotmap"), g = drawRink(c), ctx = c.getContext("2d");
  const shots = LIST.filter(e => e.type === "shot");
  const near = shots.filter(e => e.frame - LEAD * D.fps <= f && f < e.frame + 3 * D.fps).pop();
  for (const e of shots) if (e !== near) shotMark(ctx, g, e, false);
  if (near) shotMark(ctx, g, near, true);
}
$("shotmap").addEventListener("click", ev => {
  const c = $("shotmap"), [x, y] = canvasXY(c, ev), g = geoOf(c);
  let best = null;
  for (const e of LIST) if (e.type === "shot" && e.x != null) {
    const d = Math.hypot(g.X(e.x) - x, g.Y(e.y) - y);
    if (d < g.s * 1.2 && (!best || d < best[0])) best = [d, e];
  }
  if (best) jump(best[1].frame);
});

// ---------- shifts tab: live board
let hits = [];
function drawBoard(f) {
  const c = $("board"), ctx = c.getContext("2d"), g = drawRink(c), s = g.s, q = f / D.step;
  const dpr = devicePixelRatio || 1;
  hits = [];
  const R = Math.max(9 * dpr, s * .95);   // player circle radius (~1 m)
  const pos = {};
  for (const team of ["opp", "own"]) {
    if (team === "opp" && !st.show.opp) continue;
    for (const p of P) {
      if (p.team !== team) continue;
      const a = posAt(p, q);
      if (!a) continue;
      // only players on the rink: ours while on a shift (as the shift-time cards), theirs
      // while inside the rink (their bench is in front of the front boards, y < 0)
      if (team === "own" ? !p.sh.some(s => s[1] <= f && f < s[2]) : (a[1] < -0.2 || a[0] < -0.5 || a[0] > 40.5)) continue;
      pos[p.team + p.id] = a;
      if (st.show.trails) {
        ctx.beginPath(); let first = true;
        for (let k = 30; k >= 0; k--) {
          const b = posAt(p, q - k);
          if (!b) { first = true; continue; }
          if (first) { ctx.moveTo(g.X(b[0]), g.Y(b[1])); first = false; } else ctx.lineTo(g.X(b[0]), g.Y(b[1]));
        }
        ctx.strokeStyle = team === "own" ? UC.t + "8c" : "rgba(170,170,170,.35)";
        ctx.lineWidth = Math.max(1, s * .1); ctx.stroke();
      }
      const isSel = (team === "own" && p.id === st.sp) || st.pair.includes(p.team + p.id);
      ctx.beginPath(); ctx.arc(g.X(a[0]), g.Y(a[1]), team === "own" ? R * (isSel ? 1.2 : 1) : R * .75, 0, 7);
      ctx.fillStyle = team === "own" ? (p.goalie ? UC.g : UC.c) : D.ui_them; ctx.fill();
      ctx.strokeStyle = isSel ? "#f2c14e" : team === "own" ? "#ececec" : "rgba(255,255,255,.6)";
      ctx.lineWidth = (isSel ? 2.5 : 1.2) * dpr; ctx.stroke();
      if (team === "own" && st.show.numbers) {
        ctx.fillStyle = "#ececec"; ctx.font = `700 ${Math.round(R * 1.0)}px system-ui, sans-serif`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText(p.id, g.X(a[0]), g.Y(a[1]) + R * .08);
      }
      if (team === "own" && st.show.names && p.name) {   // surname under the circle
        const nm = p.name.trim().split(/\s+/).pop();
        ctx.font = `600 ${Math.round(R * .8)}px system-ui, sans-serif`; ctx.textAlign = "center"; ctx.textBaseline = "top";
        ctx.lineWidth = 3 * dpr; ctx.strokeStyle = "#161616"; ctx.strokeText(nm, g.X(a[0]), g.Y(a[1]) + R * 1.15);
        ctx.fillStyle = "#ececec"; ctx.fillText(nm, g.X(a[0]), g.Y(a[1]) + R * 1.15);
      }
      hits.push([g.X(a[0]), g.Y(a[1]), p.team + p.id]);
    }
  }
  // distance between two picked players (live, follows them)
  let txt = st.measure ? "Click two players on the board" : "";
  if (st.measure && st.pair.length) {
    const [a, b] = st.pair.map(k => pos[k]);
    const nm = k => k.startsWith("own") ? pname(k.slice(3)) : D.them;
    if (a && b) {
      ctx.setLineDash([6 * dpr, 4 * dpr]); ctx.strokeStyle = "#f2c14e"; ctx.lineWidth = 2 * dpr;
      ctx.beginPath(); ctx.moveTo(g.X(a[0]), g.Y(a[1])); ctx.lineTo(g.X(b[0]), g.Y(b[1])); ctx.stroke(); ctx.setLineDash([]);
      const d = Math.hypot(a[0] - b[0], a[1] - b[1]);
      const mx = (g.X(a[0]) + g.X(b[0])) / 2, my = (g.Y(a[1]) + g.Y(b[1])) / 2;
      ctx.font = `700 ${Math.round(R * 1.2)}px system-ui, sans-serif`; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
      ctx.lineWidth = 3 * dpr; ctx.strokeStyle = "#161616"; ctx.strokeText(d.toFixed(1) + " m", mx, my - 4);
      ctx.fillStyle = "#f2c14e"; ctx.fillText(d.toFixed(1) + " m", mx, my - 4);
      txt = `${esc(nm(st.pair[0]))} – ${esc(nm(st.pair[1]))}: <b>${d.toFixed(1)} m</b>`;
    } else txt = st.pair.length === 1 ? (pos[st.pair[0]] ? "Click a second player" : "Player not tracked here") : "Not both tracked here";
  }
  if (txt !== drawBoard.txt) { $("measure").innerHTML = txt; drawBoard.txt = txt; }
}
$("board").addEventListener("click", ev => {
  const c = $("board"), [x, y] = canvasXY(c, ev);
  let best = null;
  for (const h of hits) {
    if (!st.measure && !h[2].startsWith("own")) continue;
    const d = Math.hypot(h[0] - x, h[1] - y);
    if (d < geoOf(c).s * 1.3 && (!best || d < best[0])) best = [d, h[2]];
  }
  if (!best) return;
  if (st.measure) {
    if (st.pair.includes(best[1])) st.pair = st.pair.filter(k => k !== best[1]);
    else st.pair = [...st.pair, best[1]].slice(-2);
  } else {
    const n = best[1].slice(3);
    selectSP(st.sp === n ? "" : n);
  }
});

// ---------- shifts tab: players (live status) + details
function playerState(n, f) {   // on the rink: [true, s on], else [false, s since the last shift]
  const sh = D.shifts.filter(s => s[0] === n);
  const on = sh.find(s => s[1] <= f && f < s[2]);
  if (on) return [true, (f - on[1]) / D.fps, sh.filter(s => s[1] <= f).length, sh.length];
  const prev = sh.filter(s => s[2] <= f).pop();
  return [false, prev ? (f - prev[2]) / D.fps : null, sh.filter(s => s[1] <= f).length, sh.length];
}
function renderPlayers(full) {
  const f = NOW;
  const order = D.own.filter(n => D.shifts.some(s => s[0] === n));
  const key = order.map(n => { const s = playerState(n, f); return n + (s[0] ? "o" : "b") + Math.floor(s[1] ?? -1) + s[2]; }).join() + st.sp + st.show.names;
  if (!full && key === renderPlayers.key) return;
  renderPlayers.key = key;
  const rows = playerRows(false);   // the Shifts tab always shows the whole game
  if (full) {
    $("plist").innerHTML = order.map(n => {
      const r = rows.find(q => q.num === n) || {}, p = own(n) || {};
      return `<div class="pr${n === st.sp ? " sel" : ""}" data-n="${esc(n)}"><span class="n">${esc(n)}</span>
        <span class="nm">${esc(p.name || "")} <small>${esc([lineName(r.line), r.pos].filter(Boolean).join(" · "))}</small></span>
        <span class="st" id="ps-${esc(n)}"></span></div>${n === st.sp ? '<div class="pdet" id="pdet"></div>' : ""}`;
    }).join("");
    for (const el of $("plist").querySelectorAll(".pr")) el.onclick = () => selectSP(st.sp === el.dataset.n ? "" : el.dataset.n);
    if (st.sp && $("pdet")) {
      renderDetail(st.sp);
      const row = $("plist").querySelector(".pr.sel");
      if (row && MOBILE) row.scrollIntoView({ block: "start" });   // the page scrolls on phones
      else if (row) $("plist").scrollTop = row.offsetTop;
    }
  }
  for (const n of order) {
    const el = $("ps-" + n);
    if (!el) continue;
    if (MOBILE) {   // no video: whole-game values
      const r = rows.find(q => q.num === n) || {};
      el.className = "st"; el.innerHTML = `<b>${r.toi == null ? "–" : fmt(r.toi * 60)}</b><br>${r.shifts ?? 0} shifts`;
      continue;
    }
    const [on, t, k, tot] = playerState(n, f);
    el.className = "st" + (on ? " on" : "");
    el.innerHTML = on ? `on the rink <b>${fmt(t)}</b><br>shift ${k} of ${tot}` : (t == null ? `<b>–</b><br>shift 0 of ${tot}` : `bench <b>${fmt(t)}</b><br>shift ${k} of ${tot}`);
  }
}
function renderDetail(n) {
  const box = $("pdet");
  const r = playerRows(false).find(q => q.num === n) || {};
  const sh = D.shifts.filter(s => s[0] === n);
  const shots = D.events.filter(e => e.type === "shot" && e.team === "own" && e.shooter === n);
  const W = box.clientWidth - 16;
  box.innerHTML = `<div class="onlybar deskonly"><button class="btn${st.only ? " solid on" : " solid"}" id="onlyBtn">${st.only ? "Playing only #" + esc(n) + "'s shifts · stop" : "Watch only #" + esc(n) + "'s shifts"}</button>
      <span class="note" id="onlyInfo" style="margin:0"></span></div>
    <div class="minis">
      <div class="mini"><div class="v">${r.toi == null ? "–" : fmt(r.toi * 60)}</div><div class="k">Time played</div></div>
      <div class="mini"><div class="v">${r.shifts ?? "–"} · ${r.shift == null ? "–" : fmt(r.shift)}</div><div class="k">Shifts · median length</div></div>
      <div class="mini"><div class="v">${r.km?.toFixed(2) ?? "–"} km</div><div class="k">Distance · ${r.mpm == null ? "–" : Math.round(r.mpm)} m/min</div></div>
      <div class="mini"><div class="v">${r.vmax?.toFixed(1) ?? "–"}</div><div class="k">Top speed km/h · ${r.spr ?? 0} sprints</div></div>
      <div class="mini"><div class="v">${r.g ?? 0} G · ${r.a ?? 0} A</div><div class="k">${shots.length} shots, ${shots.filter(onGoal).length} on goal</div></div>
      <div class="mini"><div class="v">${r.pm == null ? "–" : (r.pm > 0 ? "+" : "") + r.pm} · ${r.ash == null ? "–" : Math.round(r.ash * 100) + " %"}</div><div class="k">+/- · attempts share on the rink</div></div>
      ${r.xg != null ? `<div class="mini"><div class="v">${XG2(r.xg)} · ${(r.gmx > 0 ? "+" : "") + r.gmx.toFixed(2)}</div><div class="k">xG · goals minus xG</div></div>
      <div class="mini"><div class="v">${XG2(r.xgf)} : ${XG2(r.xga)}</div><div class="k">xG for : against on the rink</div></div>` : ""}
      ${r.patt != null ? `<div class="mini"><div class="v">${r.patt} · ${P100(r.ppct)}</div><div class="k">Passes · completion</div></div>
      <div class="mini"><div class="v">${fmt(r.poss)} · ${r.won} / ${r.lost}</div><div class="k">Possession · balls won / lost</div></div>` : ""}
    </div>
    <div><div id="paceChart"></div><p class="cap">Running pace over the game: <b style="color:var(--goal)">average up to each moment</b> (m/min of playing time; the ball = ${MOBILE ? "the game average" : "now"}) and the last minute (thin)</p></div>
    <div><div id="shiftChart"></div><p class="cap">Shifts over the game: bar height = length · ${MOBILE ? "tap a bar to watch the shift on YouTube" : "click a bar to watch the shift"}</p></div>
    <div><canvas id="heat"></canvas><p class="cap">Where #${esc(n)} played: on a shift, clock running (${esc(D.us)} attacks left)</p></div>
    ${shots.length ? `<div><canvas id="pshots"></canvas><p class="cap">Shots by #${esc(n)} · click one to watch it</p></div>` : ""}`;
  // shift chart: x = game clock (P1 0-20 min, P2 20-40 min), bar height = length
  const H = 120, pad = 30, tW = W - pad - 4, maxL = Math.max(120, ...sh.map(s => s[3]));
  const gx = f => { const [t, k] = clockAt(f); return pad + tW * ((k - 1) * 1200 + t) / 2400; };
  let svg = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">`;
  for (let t = 0; t <= maxL; t += 60) { const y = H - 18 - (H - 30) * t / maxL; svg += `<line x1="${pad}" x2="${W}" y1="${y}" y2="${y}" stroke="#383838"/><text x="0" y="${y + 4}">${t / 60}:00</text>`; }
  svg += `<line x1="${pad + tW / 2}" x2="${pad + tW / 2}" y1="4" y2="${H - 18}" stroke="#6a6a6a" stroke-dasharray="4 3"/>`;
  svg += `<text x="${pad}" y="${H - 3}">P1</text><text x="${pad + tW / 2 + 4}" y="${H - 3}">P2</text>`;
  sh.forEach((s, i) => {
    const x0 = gx(s[1]), x1 = Math.max(x0 + 3, gx(s[2]) - 1), h = (H - 30) * s[3] / maxL;
    svg += `<rect class="sh" data-i="${i}" x="${x0}" y="${H - 18 - h}" width="${x1 - x0}" height="${h}" rx="2" fill="${UC.l}"><title>Shift ${i + 1}: ${fmt(s[3])} · ${s[4]} m</title></rect>`;
  });
  $("shiftChart").innerHTML = svg + "</svg>";
  for (const rc of $("shiftChart").querySelectorAll("rect.sh")) rc.onclick = () => jump(sh[+rc.dataset.i][1]);
  $("onlyBtn").onclick = () => { st.only = !st.only; renderPlayers(true); if (st.only) onlyShifts(true); };
  drawPace(true);
  // heatmap: 1 m cells on a shift with the clock running, smoothed, scaled to the 97th percentile
  const hc = $("heat"); sizeCanvas(hc, W, W / ASPECT);
  const g = drawRink(hc, false), ctx = hc.getContext("2d");
  let grid = new Float32Array(40 * 20);
  const pp = own(n), onShift = fr => sh.some(s => s[1] <= fr && fr < s[2]);
  if (pp) for (let i = 0; i < pp.f.length; i++) {
    const fr = pp.f[i] * D.step;
    if (!onShift(fr) || !running(fr)) continue;
    const x = Math.floor(pp.x[i] / 100), y = Math.floor(pp.y[i] / 100);
    if (x >= 0 && x < 40 && y >= 0 && y < 20) grid[y * 40 + x]++;
  }
  for (let it = 0; it < 2; it++) {
    const o = new Float32Array(grid.length);
    for (let y = 0; y < 20; y++) for (let x = 0; x < 40; x++) {
      let a = 0, w = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const X_ = x + dx, Y_ = y + dy;
        if (X_ < 0 || X_ >= 40 || Y_ < 0 || Y_ >= 20) continue;
        const k = (dx ? 1 : 2) * (dy ? 1 : 2); a += grid[Y_ * 40 + X_] * k; w += k;
      }
      o[y * 40 + x] = a / w;
    }
    grid = o;
  }
  const srt = Array.from(grid).filter(v => v > 0).sort((a, b) => a - b);
  const mx = srt.length ? srt[Math.floor(srt.length * .97)] : 1;
  const off = document.createElement("canvas"); off.width = 40; off.height = 20;
  const oc = off.getContext("2d"), img = oc.createImageData(40, 20);
  for (let y = 0; y < 20; y++) for (let x = 0; x < 40; x++) {
    const v = Math.min(1, grid[y * 40 + x] / mx), o = ((19 - y) * 40 + x) * 4;   // gray -> yellow
    img.data[o] = 60 + 182 * v; img.data[o + 1] = 72 + 121 * v; img.data[o + 2] = 84 - 6 * v;
    img.data[o + 3] = v < .04 ? 0 : 60 + 195 * Math.sqrt(v);
  }
  oc.putImageData(img, 0, 0);
  ctx.save(); ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
  ctx.beginPath(); ctx.roundRect(g.X(0), g.Y(20), 40 * g.s, 20 * g.s, 3 * g.s); ctx.clip();
  ctx.drawImage(off, g.X(0), g.Y(20), 40 * g.s, 20 * g.s); ctx.restore();
  if (shots.length) {
    const sc = $("pshots"); sizeCanvas(sc, W, W / ASPECT);
    const g2 = drawRink(sc, false);
    for (const e of shots) shotMark(sc.getContext("2d"), g2, e, false);
    sc.onclick = ev => {
      const [x, y] = canvasXY(sc, ev);
      let best = null;
      for (const e of shots) { const d = Math.hypot(g2.X(e.x) - x, g2.Y(e.y) - y); if (d < g2.s * 1.2 && (!best || d < best[0])) best = [d, e]; }
      if (best) jump(best[1].frame);
    };
  }
}

// ---------- strip under the video: score, clock, on-rink cards (shift time or speed)
const cells = t => [...t].map(ch => `<span class="dg${ch === ":" || ch === "." ? " c" : ""}">${ch}</span>`).join("");
function speedAt(p, f) {   // km/h over the last second (straight line between the samples)
  const q = f / D.step, k = Math.max(1, Math.round(D.fps / D.step));
  const a = posAt(p, q), b = posAt(p, q - k);
  return a && b ? Math.hypot(a[0] - b[0], a[1] - b[1]) / (k * D.step / D.fps) * 3.6 : null;
}
function chipModeUI() {
  $("chipMode").innerHTML = `<span class="lab">On the rink ·</span>
    <button class="cm${st.chip === "time" ? " on" : ""}" data-m="time">Shift time</button><button class="cm${st.chip === "speed" ? " on" : ""}" data-m="speed">Speed</button>`;
  for (const b of $("chipMode").querySelectorAll("button")) b.onclick = () => {
    st.chip = b.dataset.m; status.key = ""; chipModeUI();
    try { localStorage.setItem("fb_chip", st.chip); } catch (e) {}
  };
}
function status(f) {
  $("clk").textContent = clockText(f);
  let us = 0, th = 0;
  for (const e of D.events) if (e.type === "goal" && e.frame + 2 * D.fps <= f) { if (e.team === "own") us++; else th++; }
  $("sUs").textContent = us; $("sTh").textContent = th;
  const on = D.shifts.filter(s => s[1] <= f && f < s[2]).sort((a, b) => ((own(a[0]) || {}).goalie ? 1 : 0) - ((own(b[0]) || {}).goalie ? 1 : 0) || a[1] - b[1]);
  // shift time = playing time (running clock) since the player came on; speed = km/h now
  const val = s => st.chip === "speed" ? speedAt(own(s[0]) || {}, f) : runSec(s[1], f);
  const vals = on.map(val);
  const key = st.chip + on.map((s, i) => s[0] + ":" + (vals[i] == null ? "-" : st.chip === "speed" ? Math.round(vals[i] * 2) : Math.floor(vals[i]))).join(",") + st.sp + st.show.names;
  if (key !== status.key) {
    status.key = key;
    $("onrink").innerHTML = on.length ? on.map((s, i) => {
      const t = vals[i], gk = (own(s[0]) || {}).goalie;
      let cls, txt, bar;
      if (st.chip === "speed") {   // amber from 18 km/h, red from 24 km/h; bar up to 30 km/h
        cls = gk || t == null ? (gk ? " gk" : "") : t >= 24 ? " vlong" : t >= 18 ? " long" : "";
        txt = t == null ? "–" : cells(t.toFixed(1));
        bar = t == null ? 0 : Math.min(100, t / .3);
      } else {                     // amber from 1:00, red from 2:00 of playing time; bar up to 2:00
        cls = gk ? " gk" : t >= 120 ? " vlong" : t >= 60 ? " long" : "";
        txt = gk ? "Goalie" : cells(fmt(t));
        bar = gk ? 0 : Math.min(100, t / 1.2);
      }
      if (gk && st.chip === "time") txt = "Goalie";
      return `<div class="chip${cls}${s[0] === st.sp ? " sel" : ""}" data-n="${esc(s[0])}" title="${esc(pname(s[0], true))}"><div class="no">#${esc(s[0])}${gk ? " G" : ""}${st.chip === "speed" ? '<span class="u">km/h</span>' : ""}</div><div class="tm">${txt}</div>${bar ? `<i style="width:${bar}%"></i>` : ""}</div>`;
    }).join("") : '<span class="lab">–</span>';
    for (const c of $("onrink").children) if (c.dataset.n) c.onclick = () => { selectSP(st.sp === c.dataset.n ? "" : c.dataset.n); if (st.tab !== "shifts") setTab("shifts"); };
  }
  let k = -1;
  for (let i = 0; i < LIST.length; i++) if (LIST[i].frame - LEAD * D.fps <= f) k = i;
  if (k !== curIdx) {
    const ch = $("list").children;
    if (ch[curIdx]) ch[curIdx].classList.remove("cur");
    if (ch[k]) { ch[k].classList.add("cur"); if (st.tab === "events") ch[k].scrollIntoView({ block: "nearest" }); }
    curIdx = k;
  }
}

// ---------- YouTube time, extrapolated between its updates
let anchor = { raw: -1, t: 0, now: 0 };
function videoTime() {
  if (!ready) return 0;
  const raw = player.getCurrentTime(), now = performance.now();
  if (raw !== anchor.raw) anchor = { raw, t: raw, now };
  if (player.getPlayerState() !== YT.PlayerState.PLAYING) return raw;
  return Math.min(anchor.t + (now - anchor.now) / 1000 * player.getPlaybackRate(), raw + 0.6);
}
function loop() {
  if (D && !$("gameView").hidden) {
    NOW = v2f(videoTime() + st.sync);
    status(NOW);
    if (st.tab === "events") drawShotMap(NOW);
    if (st.tab === "shifts") { drawBoard(NOW); renderPlayers(false); drawPace(false); }
    if (st.only) onlyShifts(false);
    refreshStats(false);
  }
  requestAnimationFrame(loop);
}
// ---------- "only this player's shifts": skip the video between them
function onlyShifts(start) {
  if (!ready || !st.sp) return;
  const sh = D.shifts.filter(s => s[0] === st.sp), pad = 1.5 * D.fps;
  const cur = sh.findIndex(s => s[1] - pad <= NOW && NOW < s[2]);
  const info = $("onlyInfo");
  if (cur >= 0) {
    if (info) info.textContent = `shift ${cur + 1} of ${sh.length}`;
    if (start && player.getPlayerState() !== YT.PlayerState.PLAYING) player.playVideo();
    return;
  }
  if (!start && player.getPlayerState() !== YT.PlayerState.PLAYING) return;
  if (performance.now() - (onlyShifts.t || 0) < 1500) return;   // a seek is under way
  onlyShifts.t = performance.now();
  const next = sh.find(s => s[1] - pad > NOW) || (start ? sh[0] : null);
  if (next) { player.seekTo(Math.max(0, f2v(next[1]) - 1.5), true); player.playVideo(); }
  else { player.pauseVideo(); st.only = false; renderPlayers(true); }
}

// ---------- running pace of the selected player (m/min of playing time), up to NOW
const PACE = {};   // per player: distance and playing seconds per game-clock second
function paceBins(n) {
  if (PACE[D.game + n]) return PACE[D.game + n];
  const p = own(n), dist = new Float32Array(2400), on = new Float32Array(2400);
  const sh = D.shifts.filter(s => s[0] === n), dt = D.step / D.fps;
  if (p) for (let i = 1; i < p.f.length; i++) {
    if (p.f[i] - p.f[i - 1] !== 1) continue;
    const fr = p.f[i] * D.step;
    if (!sh.some(s => s[1] <= fr && fr < s[2]) || !running(fr)) continue;
    const d = Math.hypot(p.x[i] - p.x[i - 1], p.y[i] - p.y[i - 1]) / 100;
    if (d / dt > 11) continue;   // > 40 km/h: a jump, not running
    const [t, k] = clockAt(fr), g = Math.min(2399, (k - 1) * 1200 + Math.floor(t));
    dist[g] += d; on[g] += dt;
  }
  return (PACE[D.game + n] = { dist, on });
}
function drawPace(force) {   // the whole game's line; a ball + a line at the current moment
  const box = $("paceChart");
  if (!box || !st.sp) return;
  const [t0, k0] = clockAt(NOW), gnow = MOBILE ? 2399 : Math.min(2399, (k0 - 1) * 1200 + Math.floor(t0));
  if (!force && Math.abs(gnow - (drawPace.g ?? -9)) < 1 && drawPace.n === st.sp) return;
  drawPace.g = gnow; drawPace.n = st.sp;
  const { dist, on } = paceBins(st.sp);
  let gend = 2399;
  while (gend > 0 && !on[gend]) gend--;   // the player's last second on the rink
  const W = box.clientWidth || 300, H = 130, pad = 30, tW = W - pad - 4, top = 6, bot = H - 18;
  const avg = [], last = [];
  let cd = 0, co = 0;
  for (let g = 0; g <= gend; g++) {
    cd += dist[g]; co += on[g];
    if (co >= 30) avg.push([g, cd / co * 60]);
    let wd = 0, wo = 0;
    for (let j = Math.max(0, g - 59); j <= g; j++) { wd += dist[j]; wo += on[j]; }
    last.push([g, wo >= 20 && on[g] > 0 ? wd / wo * 60 : null]);
  }
  const vmax = Math.max(160, ...avg.map(v => v[1]), ...last.filter(v => v[1] != null).map(v => Math.min(260, v[1])));
  const X = g => pad + tW * g / 2400, Y = v => bot - (bot - top) * Math.min(v, vmax) / vmax;
  let svg = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">`;
  for (let v = 0; v <= vmax; v += 50) svg += `<line x1="${pad}" x2="${W}" y1="${Y(v)}" y2="${Y(v)}" stroke="#383838"/><text x="0" y="${Y(v) + 4}">${v}</text>`;
  svg += `<line x1="${X(1200)}" x2="${X(1200)}" y1="${top}" y2="${bot}" stroke="#6a6a6a" stroke-dasharray="4 3"/>`;
  svg += `<text x="${pad}" y="${H - 3}">P1</text><text x="${X(1200) + 4}" y="${H - 3}">P2</text><text x="${W - 40}" y="${H - 3}">m/min</text>`;
  let dLast = "", pen = false;
  for (const [g, v] of last) { if (v == null) { pen = false; continue; } dLast += (pen ? "L" : "M") + X(g).toFixed(1) + " " + Y(v).toFixed(1); pen = true; }
  svg += `<path d="${dLast}" fill="none" stroke="${UC.l}" stroke-width="1.2"/>`;
  if (avg.length) svg += `<path d="${avg.map(([g, v], i) => (i ? "L" : "M") + X(g).toFixed(1) + " " + Y(v).toFixed(1)).join("")}" fill="none" stroke="#f2c14e" stroke-width="2.5"/>`;
  if (!MOBILE) svg += `<line x1="${X(gnow)}" x2="${X(gnow)}" y1="${top}" y2="${bot}" stroke="#ececec" stroke-opacity=".35"/>`;
  const cur = avg.filter(([g]) => g <= gnow).pop();   // the average up to now
  if (cur) { const [g, v] = cur; svg += `<circle cx="${X(g)}" cy="${Y(v)}" r="4.5" fill="#f2c14e" stroke="#161616" stroke-width="1.5"/><text x="${Math.min(X(g) + 7, W - 34)}" y="${Y(v) - 7}" style="fill:#f2c14e;font-weight:700">${Math.round(v)}</text>`; }
  box.innerHTML = svg + "</svg>";
}

function makePlayer() {
  if (player) return;
  player = new YT.Player("yt", {
    videoId: D.youtube,
    playerVars: { rel: 0, playsinline: 1, modestbranding: 1, origin: location.origin },
    events: { onReady: () => { ready = true; } },
  });
}
window.onYouTubeIframeAPIReady = () => { if (D && !$("gameView").hidden) makePlayer(); };

// ---------- "until now": everything from events / shifts up to frame fmax
const evs = () => st.until ? D.events.filter(e => e.frame <= NOW) : D.events;
function runSec(a, b) {   // game-clock seconds in frames [a, b)
  let t = 0;
  for (const q of D.periods) for (const [r0, r1] of q.running) { const lo = Math.max(a, r0), hi = Math.min(b, r1); if (hi > lo) t += hi - lo; }
  return t / D.fps;
}
function shiftsUntil(fmax) {   // [player, start, end, video s, m, game s], the running one cut at fmax
  return D.shifts.filter(s => s[1] < fmax).map(s => {
    const e = Math.min(s[2], fmax), k = (e - s[1]) / Math.max(1, s[2] - s[1]);
    return [s[0], s[1], e, s[3] * k, s[4] * k, e === s[2] ? s[5] : runSec(s[1], e)];
  });
}
const median = a => { if (!a.length) return null; const b = a.slice().sort((x, y) => x - y), m = b.length >> 1; return b.length % 2 ? b[m] : (b[m - 1] + b[m]) / 2; };
function liveRows(fmax) {   // the player table up to fmax (tracking-only values: not available)
  const SH = shiftsUntil(fmax), E = D.events.filter(e => e.frame <= fmax);
  const shots = E.filter(e => e.type === "shot"), goals = E.filter(e => e.type === "goal");
  return D.own.filter(n => D.shifts.some(s => s[0] === n)).map(n => {
    const p = own(n) || {}, base = (D.stats.running || []).find(r => r.player === n) || {};
    const mine = SH.filter(s => s[0] === n), on = f => mine.some(s => s[1] <= f && f < s[2]);
    const f_ = shots.filter(e => e.team === "own" && on(e.frame)), a_ = shots.filter(e => e.team === "opp" && on(e.frame));
    const gOn = goals.filter(e => on(e.frame)), gf = gOn.filter(e => e.team === "own").length, ga = gOn.length - gf;
    const ogf = f_.filter(onGoal).length, oga = a_.filter(onGoal).length;
    const sh = shots.filter(e => e.team === "own" && e.shooter === n);
    const km = sum(mine, s => s[4]) / 1000, vmin = sum(mine, s => s[3]) / 60;
    const g = goals.filter(e => e.team === "own" && e.scorer === n).length, as = goals.filter(e => e.team === "own" && e.assist === n).length;
    return { num: n, name: p.name, line: base.line, pos: base.position, goalie: p.goalie,
      toi: sum(mine, s => s[5]) / 60, shifts: mine.length, shift: median(mine.map(s => s[5])),
      rest: median(mine.slice(1).map((s, i) => (s[1] - mine[i][2]) / D.fps)),
      km, mpm: vmin ? km * 1000 / vmin : null, vmax: null, hi: null, spr: null,
      g, a: as, pts: g + as, sh: sh.length, sog: sh.filter(onGoal).length, sogp: sh.length ? sh.filter(onGoal).length / sh.length : null,
      af: f_.length, aa: a_.length, ash: f_.length + a_.length ? f_.length / (f_.length + a_.length) : null,
      osh: ogf + oga ? ogf / (ogf + oga) : null, gf, ga, pm: gf - ga,
      pdo: ogf && oga ? gf / ogf + 1 - ga / oga : null, att: null };
  });
}
function untilSwitch(el) {
  el.innerHTML = `<button data-u="0" class="${st.until ? "" : "on"}">Whole game</button><button data-u="1" class="${st.until ? "on" : ""}">Until now</button>`;
  for (const b of el.children) b.onclick = () => { st.until = b.dataset.u === "1"; refreshStats(true); };
}
let statsAt = -1;
function refreshStats(force) {   // re-render what shows stats (live while "until now" is on)
  if (!force && (!st.until || Math.abs(NOW - statsAt) < D.fps)) return;
  statsAt = NOW;
  if (st.tab === "team" && !$("gameView").hidden) renderTeam();
  if (st.tab === "lines" && !$("gameView").hidden) renderLines();
  if (!$("overlay").hidden) { untilSwitch($("untilOv")); renderTable(); }
}

// ================= team tab =================
const onGoal = e => e.goal || e.outcome === "saved";
const pim = t => sum(evs().filter(e => e.type === "penalty" && e.team === t), e => e.minutes || 0);
function teamShots(t) {
  const S = evs().filter(e => e.type === "shot" && e.team === t);
  const d = S.filter(e => e.dist != null);
  return { S, n: S.length, on: S.filter(onGoal).length, g: S.filter(e => e.goal).length,
    wide: S.filter(e => e.outcome === "wide").length, blocked: S.filter(e => e.outcome === "blocked").length,
    slot: S.filter(e => e.slot).length, reb: S.filter(e => e.rebound).length,
    dist: d.length ? sum(d, e => e.dist) / d.length : null,
    p: [1, 2].map(k => S.filter(e => e.period === k).length),
    xg: sum(S, e => e[xgKey()] || 0), xgp: [1, 2].map(k => sum(S.filter(e => e.period === k), e => e[xgKey()] || 0)) };
}
const P100 = v => v == null ? "–" : Math.round(v * 100) + " %";
function cmpRow(k, a, b, f = String) {   // percentages: bars of 100 %; counts: the larger team = full bar
  const m = f === P100 ? 1 : Math.max(a ?? 0, b ?? 0) || 1;
  const w = v => v == null ? 0 : 100 * Math.min(1, v / m);
  return `<div class="v l">${a == null ? "–" : f(a)}</div>
    <div class="bar l"><i style="width:${w(a)}%;background:var(--us-l)"></i></div>
    <div class="k">${k}</div>
    <div class="bar"><i style="width:${w(b)}%;background:${D.ui_them}"></i></div>
    <div class="v">${b == null ? "–" : f(b)}</div>`;
}
const val = (v, k) => `<div><b>${v}</b><span>${k}</span></div>`;
function renderTeam() {
  const fmax = st.until ? NOW : Infinity;
  const A = teamShots("own"), B = teamShots("opp");
  const BT = D.ball ? ballCalc(fmax).T : null, sh2 = (a, b) => a + b ? a / (a + b) : null;
  const MW = $("teamBox").clientWidth - 24;
  const svA = B.on ? (B.on - B.g) / B.on : null, svB = A.on ? (A.on - A.g) / A.on : null;
  const rows = playerRows().filter(r => !r.goalie);
  const km = sum(rows, r => r.km || 0);
  const top = st.until ? null : rows.slice().sort((a, b) => (b.vmax || 0) - (a.vmax || 0))[0];
  const far = rows.slice().sort((a, b) => (b.km || 0) - (a.km || 0))[0];
  const shifts = shiftsUntil(fmax).filter(s => !(own(s[0]) || {}).goalie);
  const gk = D.own.filter(n => (own(n) || {}).goalie).map(n => {
    const on = shiftsUntil(fmax).filter(s => s[0] === n);
    const S = B.S.filter(e => on.some(s => s[1] <= e.frame && e.frame < s[2]) && onGoal(e));
    const sl = S.filter(e => e.slot), out = S.filter(e => !e.slot), sv = x => x.filter(e => !e.goal).length;
    return `<div class="blk"><div class="h"><b>${esc(pname(n, true))}</b><small>${fmt(sum(on, s => s[5]))} played</small></div>
      <div class="vals">${val(S.length, "Shots on goal")}${val(sv(S), "Saves")}${val(pct(sv(S), S.length), "Save %")}
      ${val(S.length - sv(S), "Goals against")}${val(sv(sl) + "/" + sl.length, "Slot saved")}${val(sv(out) + "/" + out.length, "Outside saved")}</div></div>`;
  }).join("");
  $("teamBox").innerHTML = `${MOBILE ? '<button class="btn solid" id="allBtnM">All player stats</button>' : ""}
    <div><div class="until" id="untilTeam"></div>${st.until ? `<div class="untilnote">Up to ${clockText(NOW)}, the moment the video shows</div>` : ""}</div>
    ${D.momentum ? `<div><h3>Momentum</h3>${momentumSVG(MW)}<div class="note">Who is pushing: shot attempts by their xG${D.momentum.ball ? " and controlled ball near the goal (the chance of a shot within 10 s)" : " (no ball data for this game: shots only)"}, the last ~1.5 min weigh most. Dots = goals. ${MOBILE ? "" : "Click to watch that moment."}</div></div>` : ""}
    <div><h3>Team comparison</h3><div class="cmp">
      <div class="v l" style="color:var(--us-t)">${esc(D.us)}</div><div></div><div></div><div></div><div class="v">${esc(D.them)}</div>
      ${cmpRow("Goals", A.g, B.g)}
      ${cmpRow("Shot attempts", A.n, B.n)}
      ${hasXG() ? cmpRow("Expected goals (xG)", A.xg, B.xg, XG2) + cmpRow("xG P1", A.xgp[0], B.xgp[0], XG2) + cmpRow("xG P2", A.xgp[1], B.xgp[1], XG2) : ""}
      ${cmpRow("Shots on goal", A.on, B.on)}
      ${cmpRow("On goal %", A.n ? A.on / A.n : null, B.n ? B.on / B.n : null, P100)}
      ${cmpRow("Shooting %", A.on ? A.g / A.on : null, B.on ? B.g / B.on : null, P100)}
      ${cmpRow("Save %", svA, svB, P100)}
      ${cmpRow("Blocked by opponent", A.blocked, B.blocked)}
      ${cmpRow("Wide", A.wide, B.wide)}
      ${cmpRow("Slot attempts", A.slot, B.slot)}
      ${cmpRow("Rebound shots", A.reb, B.reb)}
      ${cmpRow("Avg. shot distance", A.dist, B.dist, v => v.toFixed(1) + " m")}
      ${cmpRow("Penalty minutes", pim("own"), pim("opp"))}
      ${cmpRow("Attempts P1", A.p[0], B.p[0])}
      ${cmpRow("Attempts P2", A.p[1], B.p[1])}
      ${BT ? cmpRow("Possession", sh2(BT[0].poss, BT[1].poss), sh2(BT[1].poss, BT[0].poss), P100)
        + cmpRow("Possession P1", sh2(BT[0].pp[0], BT[1].pp[0]), sh2(BT[1].pp[0], BT[0].pp[0]), P100)
        + cmpRow("Possession P2", sh2(BT[0].pp[1], BT[1].pp[1]), sh2(BT[1].pp[1], BT[0].pp[1]), P100)
        + cmpRow("Passes completed", BT[0].comp, BT[1].comp)
        + cmpRow("Pass completion", BT[0].att ? BT[0].comp / BT[0].att : null, BT[1].att ? BT[1].comp / BT[1].att : null, P100)
        + cmpRow("Completion P1", BT[0].ap[0] ? BT[0].cp[0] / BT[0].ap[0] : null, BT[1].ap[0] ? BT[1].cp[0] / BT[1].ap[0] : null, P100)
        + cmpRow("Completion P2", BT[0].ap[1] ? BT[0].cp[1] / BT[0].ap[1] : null, BT[1].ap[1] ? BT[1].cp[1] / BT[1].ap[1] : null, P100)
        + cmpRow("Forward passes", BT[0].xy ? BT[0].fwd / BT[0].xy : null, BT[1].xy ? BT[1].fwd / BT[1].xy : null, P100) : ""}
    </div>${hasXG() && hasPro() ? `<div class="xgm"><span>Choose xG model</span>${segHTML("xgmSeg", [["league", "Wiener Liga"], ["pro", "Pro"]], v => v === st.xgm)}</div>` : ""}
    <div class="note">Shot attempts = every tagged shot (on goal, wide, blocked). Slot = the area right in front of the goal.${hasXG() ? " xG = expected goals: the chance of each attempt to become a goal from where it was taken, summed." : ""}${BT ? " Possession = share of the time a player controlled the ball. Pass completion = passes that reached a teammate. Forward passes = share of completed passes at least 3 m towards the opponent's goal." : ""}</div></div>
    ${ballSections()}
    <div><h3>${esc(D.us)} running</h3><div class="tiles">
      <div class="tile"><div class="n">${km.toFixed(1)} km</div><div class="d">Field players' distance</div></div>
      <div class="tile"><div class="n">${top ? top.vmax.toFixed(1) : "–"}</div><div class="d">Top speed km/h${top ? " · #" + esc(top.num) : ""}</div></div>
      <div class="tile"><div class="n">${far ? far.km.toFixed(2) : "–"}</div><div class="d">Most km${far ? " · #" + esc(far.num) : ""}</div></div>
      <div class="tile"><div class="n">${shifts.length}</div><div class="d">Shifts</div></div>
      <div class="tile"><div class="n">${shifts.length ? fmt(sum(shifts, s => s[3]) / shifts.length) : "–"}</div><div class="d">Avg. shift length</div></div>
      <div class="tile"><div class="n">${st.until ? "–" : sum(rows, r => r.spr || 0)}</div><div class="d">Sprints</div></div>
    </div>${st.until ? '<div class="note">Top speed and sprints: whole game only.</div>' : ""}</div>
    ${gk ? `<div><h3>Goalie</h3><div class="blocks">${gk}</div></div>` : ""}`;
  untilSwitch($("untilTeam"));
  if (D.momentum) bindMomentum(MW);
  if ($("xgmSeg")) for (const b of $("xgmSeg").children) b.onclick = () => {
    st.xgm = b.dataset.v; try { localStorage.setItem("fb_xgm", st.xgm); } catch (e) {} renderTeam(); };
  bindBallSections();
  if (MOBILE) $("allBtnM").onclick = () => $("allBtn").onclick();
}

// ================= ball data (optional: D.ball, D.momentum, shot xG) =================
// D.ball (web_export.ball_block): ctl [f0, f1, team 0/1, player], pas [kind p/t/l/o, from, team,
// f_from, to, f_to, launched, x0, y0, x1, y1], blk [frame, player, team], heat [frame, x dm, y dm, team].
// Every number is derived here (whole game or until now), counted as ball_stats.py does.
const hasXG = () => D.events.some(e => e.type === "shot" && e.xg != null);
// team comparison only: our league's recalibrated xG (default) or the raw F-liiga curve ("PRO")
st.xgm = "league";
try { st.xgm = localStorage.getItem("fb_xgm") || "league"; } catch (e) {}
const hasPro = () => D.events.some(e => e.type === "shot" && e.xg_pro != null);
const xgKey = () => st.xgm === "pro" && hasPro() ? "xg_pro" : "xg";
const XG2 = v => v == null ? "–" : v.toFixed(2);
const gainOf = r => r[7] == null ? null : (r[2] === 0 ? r[7] - r[9] : r[9] - r[7]);   // m towards the attacked goal
const FWD_C = () => UC.t, BACK_C = "#aaa6b0", MIN_GAIN = 3;
function ballCalc(fmax = Infinity, ST = null) {
  const B = D.ball, inS = f => !ST || ST.some(([a, b]) => a <= f && f < b);
  const ov = (f0, f1) => { if (!ST) return Math.max(0, f1 - f0); let t = 0;
    for (const [a, b] of ST) { const lo = Math.max(a, f0), hi = Math.min(b, f1); if (hi > lo) t += hi - lo; } return t; };
  const T = [0, 1].map(() => ({ poss: 0, pp: [0, 0], att: 0, comp: 0, ap: [0, 0], cp: [0, 0], fwd: 0, xy: 0 }));
  const PL = {}, pl = n => PL[n] = PL[n] || { poss: 0, att: 0, comp: 0, won: 0, lost: 0, blk: 0 };
  for (const [f0, f1, k, p] of B.ctl) {
    const fr = ov(f0, Math.min(f1, fmax)) / D.fps;
    if (fr <= 0) continue;
    T[k].poss += fr;
    const per = clockAt(f0)[1] - 1; if (per < 2) T[k].pp[per] += fr;
    if (k === 0) pl(p).poss += fr;
  }
  for (const r of B.pas) {
    const [kd, from, k, ff, to, , la, x0] = r;
    if (ff > fmax || !inS(ff)) continue;
    const per = clockAt(ff)[1] - 1, c = kd === "p" || kd === "t";
    if (la) {
      T[k].att++; if (per < 2) T[k].ap[per]++;
      if (c) { T[k].comp++; if (per < 2) T[k].cp[per]++; if (x0 != null) { T[k].xy++; if (gainOf(r) >= MIN_GAIN) T[k].fwd++; } }
      if (k === 0) { pl(from).att++; if (c) pl(from).comp++; }
    } else if (kd === "l" && k === 0) pl(from).lost++;   // taken off him, no pass
    if (kd === "l" && k === 1 && to) pl(to).won++;
  }
  for (const [f, p, k] of B.blk) if (k === 0 && f <= fmax && inS(f)) pl(p).blk++;
  return { T, PL };
}
function frameAt(k, t) {   // game-video frame where period k (1, 2) shows t s
  const q = D.periods[k - 1];
  if (!q || !q.running.length) return null;
  for (const [a, b, t0] of q.running) if (t >= t0 && t <= t0 + (b - a) / D.fps + .5) return Math.round(a + (t - t0) * D.fps);
  return t < q.running[0][2] ? q.running[0][0] : q.running[q.running.length - 1][1];
}

// ---------- momentum (momentum.py): our team above, the opponent below; goals marked; click = watch
function momentumSVG(W) {
  const M = D.momentum, H = 150, pad = 30, tW = W - pad - 4, mid = 75, amp = 58;
  const mx = Math.max(.05, ...M.p.flat().map(Math.abs));
  const gx = (k, t) => pad + tW * (k * 1200 + Math.min(t, 1200)) / 2400;
  let s = `<svg id="momSvg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" style="cursor:pointer">`;
  s += `<text x="0" y="${mid - amp + 10}" fill="var(--us-t)" style="font-weight:700">${esc(D.us)}</text><text x="0" y="${mid + amp}" fill="${D.ui_them}" style="font-weight:700">${esc(D.them)}</text>`;
  M.p.forEach((arr, k) => {
    if (!arr.length) return;
    const pts = arr.map((v, i) => [gx(k, (i + 1) * M.dt), v]);
    const area = f => `M${gx(k, 0).toFixed(1)},${mid} ` + pts.map(([x, v]) => `L${x.toFixed(1)},${(mid - amp * f(v) / mx).toFixed(1)}`).join(" ")
      + ` L${pts[pts.length - 1][0].toFixed(1)},${mid} Z`;
    s += `<path d="${area(v => Math.max(0, v))}" fill="var(--us-l)"/><path d="${area(v => Math.min(0, v))}" fill="${D.ui_them}" opacity=".85"/>`;
  });
  s += `<line x1="${pad}" x2="${W}" y1="${mid}" y2="${mid}" stroke="#6a6a6a"/>`;
  s += `<line x1="${pad + tW / 2}" x2="${pad + tW / 2}" y1="4" y2="${H - 16}" stroke="#6a6a6a" stroke-dasharray="4 3"/>`;
  s += `<text x="${pad}" y="${H - 2}">P1</text><text x="${pad + tW / 2 + 4}" y="${H - 2}">P2</text>`;
  for (const e of D.events) if (e.type === "goal") {
    const [t, k] = clockAt(e.frame), x = gx(k - 1, t), y = e.team === "own" ? mid - amp - 8 : mid + amp + 8;
    s += `<circle cx="${x.toFixed(1)}" cy="${y}" r="4.5" fill="var(--goal)"><title>Goal ${esc(teamName(e.team))} ${esc(e.score || "")}</title></circle>`;
  }
  if (st.until) { const [t, k] = clockAt(NOW), x = gx(k - 1, t); s += `<rect x="${x}" y="0" width="${Math.max(0, W - x)}" height="${H - 14}" fill="#161616" opacity=".75"/>`; }
  return s + "</svg>";
}
function bindMomentum(W) {
  const el = $("momSvg"); if (!el) return;
  const pad = 30, tW = W - pad - 4;
  el.onclick = ev => {
    const r = el.getBoundingClientRect(), x = (ev.clientX - r.left) * W / r.width;
    const T = Math.max(0, Math.min(2399, (x - pad) / tW * 2400)), k = T >= 1200 ? 2 : 1, f = frameAt(k, T - (k - 1) * 1200);
    if (f != null) jump(f + LEAD * D.fps);   // the moment itself, not 2 s before it
  };
}

// ---------- vertical rinks (pass map, possession): the attacked goal at the top for both teams
// (ours turned like the share cards: we attack x = 0 upwards, the opponent's rink turned by 180 degrees)
function vrink(c, flip, draw) {
  const S = c.width / 21.2, off = document.createElement("canvas");
  off.width = Math.round(41.2 * S); off.height = Math.round(21.2 * S);
  const g = drawRink(off, false);
  if (draw) draw(off.getContext("2d"), g);
  const ctx = c.getContext("2d");
  ctx.save();
  if (!flip) ctx.setTransform(0, 1, -1, 0, 21.2 * S, 0); else ctx.setTransform(0, -1, 1, 0, 0, 41.2 * S);
  ctx.drawImage(off, 0, 0); ctx.restore();
  // rink metres -> canvas px of the turned picture (for clicks)
  return { S, P: (x, y) => flip ? [(20.6 - y) * S, (40.6 - x) * S] : [(y + .6) * S, (x + .6) * S] };
}
function heatOn(ctx, g, pts) {   // controlled-ball density (1 m cells, smoothed), gray -> yellow
  let grid = new Float32Array(40 * 20);
  for (const [x, y] of pts) { const i = Math.floor(x), j = Math.floor(y); if (i >= 0 && i < 40 && j >= 0 && j < 20) grid[j * 40 + i]++; }
  for (let it = 0; it < 2; it++) {
    const o = new Float32Array(grid.length);
    for (let y = 0; y < 20; y++) for (let x = 0; x < 40; x++) {
      let a = 0, w = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const X_ = x + dx, Y_ = y + dy;
        if (X_ < 0 || X_ >= 40 || Y_ < 0 || Y_ >= 20) continue;
        const k = (dx ? 1 : 2) * (dy ? 1 : 2); a += grid[Y_ * 40 + X_] * k; w += k;
      }
      o[y * 40 + x] = a / w;
    }
    grid = o;
  }
  const srt = Array.from(grid).filter(v => v > 0).sort((a, b) => a - b);
  const mx = srt.length ? srt[Math.floor(srt.length * .97)] : 1;
  const off = document.createElement("canvas"); off.width = 40; off.height = 20;
  const oc = off.getContext("2d"), img = oc.createImageData(40, 20);
  for (let y = 0; y < 20; y++) for (let x = 0; x < 40; x++) {
    const v = Math.min(1, grid[y * 40 + x] / mx), o = ((19 - y) * 40 + x) * 4;
    img.data[o] = 60 + 182 * v; img.data[o + 1] = 72 + 121 * v; img.data[o + 2] = 84 - 6 * v;
    img.data[o + 3] = v < .04 ? 0 : 60 + 195 * Math.sqrt(v);
  }
  oc.putImageData(img, 0, 0);
  ctx.save(); ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
  ctx.beginPath(); ctx.roundRect(g.X(0), g.Y(20), 40 * g.s, 20 * g.s, 3 * g.s); ctx.clip();
  ctx.drawImage(off, g.X(0), g.Y(20), 40 * g.s, 20 * g.s); ctx.restore();
}
function arrowOn(ctx, g, r, col) {
  const s = g.s, x0 = g.X(r[7]), y0 = g.Y(r[8]), x1 = g.X(r[9]), y1 = g.Y(r[10]);
  const a = Math.atan2(y1 - y0, x1 - x0), hl = Math.max(4, s * .5), hw = hl * .42;
  ctx.strokeStyle = ctx.fillStyle = col; ctx.lineWidth = Math.max(1, s * .07);
  ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1 - Math.cos(a) * hl * .8, y1 - Math.sin(a) * hl * .8); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(x1, y1);
  ctx.lineTo(x1 - Math.cos(a) * hl + Math.sin(a) * hw, y1 - Math.sin(a) * hl - Math.cos(a) * hw);
  ctx.lineTo(x1 - Math.cos(a) * hl - Math.sin(a) * hw, y1 - Math.sin(a) * hl + Math.cos(a) * hw); ctx.closePath(); ctx.fill();
}
const PM = { team: "own", fwd: true, back: true, lo: -40, hi: 40, from: "", to: "" }, HM = { team: "own" };
const sideBySide = () => !MOBILE && $("teamBox").clientWidth >= 420;
function mapPasses(k) {   // completed passes of team k with positions, filtered (until now, categories, gain range)
  const fmax = st.until ? NOW : Infinity;
  return D.ball.pas.filter(r => r[2] === k && r[6] && (r[0] === "p" || r[0] === "t") && r[7] != null && r[3] <= fmax).filter(r => {
    const gn = gainOf(r), fw = gn >= MIN_GAIN;
    if (k === 0 && ((PM.from && r[1] !== PM.from) || (PM.to && r[4] !== PM.to))) return false;   // our passer / receiver
    return (fw ? PM.fwd : PM.back) && gn >= PM.lo && gn <= PM.hi;
  });
}
function rinkW() { const W = $("teamBox").clientWidth - 24; return sideBySide() ? Math.floor((W - 12) / 2) : Math.min(W, 340); }
function drawPassMaps() {
  const teams = sideBySide() ? [0, 1] : [PM.team === "own" ? 0 : 1], w = rinkW();
  for (const k of [0, 1]) {
    const c = $("pm" + k), info = $("pmi" + k);
    if (!c) continue;
    c.parentElement.hidden = !teams.includes(k);
    if (!teams.includes(k)) continue;
    sizeCanvas(c, w, w * 41.2 / 21.2);
    const L = mapPasses(k), fw = L.filter(r => gainOf(r) >= MIN_GAIN);
    const geo = vrink(c, k === 1, (ctx, g) => {
      for (const r of L) if (gainOf(r) < MIN_GAIN) arrowOn(ctx, g, r, BACK_C);
      for (const r of fw) arrowOn(ctx, g, r, FWD_C());
    });
    c.onclick = ev => {
      const [x, y] = canvasXY(c, ev);
      let best = null;
      for (const r of L) { const [px, py] = geo.P((r[7] + r[9]) / 2, (r[8] + r[10]) / 2), d = Math.hypot(px - x, py - y);
        if (d < geo.S * 1.5 && (!best || d < best[0])) best = [d, r]; }
      if (best) jump(best[1][3]);
    };
    info.innerHTML = `<b>${L.length}</b> passes · <b>${pct(fw.length, L.length)}</b> forward`;
  }
}
function drawPossHeat() {
  const teams = sideBySide() ? [0, 1] : [HM.team === "own" ? 0 : 1], w = rinkW(), fmax = st.until ? NOW : Infinity;
  for (const k of [0, 1]) {
    const c = $("hm" + k);
    if (!c) continue;
    c.parentElement.hidden = !teams.includes(k);
    if (!teams.includes(k)) continue;
    sizeCanvas(c, w, w * 41.2 / 21.2);
    const pts = D.ball.heat.filter(h => h[3] === k && h[0] <= fmax).map(h => [h[1] / 10, h[2] / 10]);
    vrink(c, k === 1, (ctx, g) => heatOn(ctx, g, pts));
  }
}
function segHTML(id, items, on) { return `<div class="seg" id="${id}">${items.map(([v, l]) => `<button data-v="${esc(v)}" class="${on(v) ? "on" : ""}">${esc(l)}</button>`).join("")}</div>`; }
function ballSections() {
  if (!D.ball) return "";
  const att = t => `<div class="vcap">↑ ${esc(t)} attacks</div>`;
  const pair = (id, info) => [0, 1].map(k => `<div class="vr"><canvas class="rink" id="${id}${k}"></canvas>${att(k ? D.them : D.us)}${info ? `<div class="vinfo" id="${info}${k}"></div>` : ""}</div>`).join("");
  return `<div><h3>Pass map</h3>
      ${sideBySide() ? "" : segHTML("pmTeam", [["own", D.us], ["opp", D.them]], v => v === PM.team)}
      ${segHTML("pmCat", [["fwd", "Forward"], ["back", "Sideways / back"]], v => PM[v])}
      <div class="gain"><span>Forward gain</span><input type="range" id="pmLo" min="-40" max="40" step="1" value="${PM.lo}">
        <input type="range" id="pmHi" min="-40" max="40" step="1" value="${PM.hi}"><b id="pmLab"></b></div>
      <div class="pmwho">${[["pmFrom", "from", "All " + D.us + " passers"], ["pmTo", "to", "All " + D.us + " receivers"]].map(([id, k, all]) => {
        const nums = [...new Set(D.ball.pas.filter(r => r[2] === 0 && r[6] && (r[0] === "p" || r[0] === "t")).map(r => k === "from" ? r[1] : r[4]).filter(Boolean))]
          .sort((a, b) => (+a || 999) - (+b || 999));
        if (PM[k] && !nums.includes(PM[k])) PM[k] = "";
        return `<select id="${id}"><option value="">${all}</option>${nums.map(n => `<option value="${esc(n)}"${n === PM[k] ? " selected" : ""}>${esc(pname(n, true))}</option>`).join("")}</select>`;
      }).join("")}</div>
      <div class="vpair">${pair("pm", "pmi")}</div>
      <div class="note">Completed passes, passer → receiver. <span style="color:${FWD_C()}">■</span> forward: at least ${MIN_GAIN} m closer to the opponent's goal; <span style="color:${BACK_C}">■</span> sideways or backwards. Forward gain: negative = backwards. ${MOBILE ? "" : "Click a pass to watch it."}</div></div>
    <div><h3>Possession</h3>
      ${sideBySide() ? "" : segHTML("hmTeam", [["own", D.us], ["opp", D.them]], v => v === HM.team)}
      <div class="vpair">${pair("hm", null)}</div>
      <div class="note">Where each team controlled the ball (clock running, ball in play).</div></div>`;
}
function bindBallSections() {
  if (!D.ball) return;
  const lab = () => { $("pmLab").textContent = `${PM.lo} to ${PM.hi} m`; };
  const seg = (id, f) => { const el = $(id); if (el) for (const b of el.children) b.onclick = () => f(b); };
  seg("pmTeam", b => { PM.team = b.dataset.v; for (const x of b.parentElement.children) x.classList.toggle("on", x === b); drawPassMaps(); });
  seg("hmTeam", b => { HM.team = b.dataset.v; for (const x of b.parentElement.children) x.classList.toggle("on", x === b); drawPossHeat(); });
  seg("pmCat", b => { PM[b.dataset.v] = !PM[b.dataset.v]; b.classList.toggle("on", PM[b.dataset.v]); drawPassMaps(); });
  $("pmFrom").onchange = e => { PM.from = e.target.value; drawPassMaps(); };
  $("pmTo").onchange = e => { PM.to = e.target.value; drawPassMaps(); };
  const lo = $("pmLo"), hi = $("pmHi");
  lo.oninput = () => { PM.lo = Math.min(+lo.value, PM.hi); lo.value = PM.lo; lab(); drawPassMaps(); };
  hi.oninput = () => { PM.hi = Math.max(+hi.value, PM.lo); hi.value = PM.hi; lab(); drawPassMaps(); };
  lab(); drawPassMaps(); drawPossHeat();
}

// ================= lines tab =================
// player values: every lineup player of the line (all their shifts); events: while at least
// 3 of its field players are on the rink ("together")
function lineDefs() {
  return (D.lines || []).filter(l => !l.extra).map(l => {
    const pl = [];
    for (const [k, v] of Object.entries(l.slots)) if (k !== "G") for (const n of v) pl.push({ n, pos: k, def: k === "LD" || k === "RD" });
    return { name: l.name, pl };
  }).filter(l => l.pl.length);
}
function lineStints(nums, fmax) {   // frame intervals with at least 3 of these players on the rink (all of them in a smaller line)
  const ev = [], need = Math.min(3, nums.length);
  for (const s of D.shifts) if (nums.includes(s[0]) && s[1] < fmax) ev.push([s[1], 1], [Math.min(s[2], fmax), -1]);
  ev.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const out = []; let n = 0, start = 0;
  for (const [f, d] of ev) { const was = n >= need; n += d; if (!was && n >= need) start = f; else if (was && n < need && f > start) out.push([start, f]); }
  return out;
}
const quant = (a, q) => { if (!a.length) return null; const b = a.slice().sort((x, y) => x - y), i = (b.length - 1) * q, lo = Math.floor(i);
  return b[lo] + (b[Math.min(lo + 1, b.length - 1)] - b[lo]) * (i - lo); };
const shiftStats = L => ({ n: L.length, mean: L.length ? sum(L) / L.length : null, med: quant(L, .5), p25: quant(L, .25), p75: quant(L, .75),
  max: L.length ? Math.max(...L) : null, over: L.length ? L.filter(x => x > 60).length / L.length : null });
const BINS = [0, 30, 45, 60, 75, 90, 120, Infinity], BIN_LAB = ["<30", "30–45", "45–60", "60–75", "75–90", "90–120", "120+"];
function histo(L) {   // shift length distribution (playing time): share per bin, over a minute in the warning colour
  const c = BIN_LAB.map((_, i) => L.filter(x => x >= BINS[i] && x < BINS[i + 1]).length), n = Math.max(1, L.length);
  const W = 420, H = 92, bw = W / c.length, top = 16, bh = H - top - 18, m = Math.max(...c, 1);
  return `<svg class="hist" viewBox="0 0 ${W} ${H}" role="img" aria-label="Shift length distribution">${c.map((k, i) => {
    const h = bh * k / m, x = i * bw + 3, y = top + bh - h;
    return `<rect x="${x}" y="${y}" width="${bw - 6}" height="${h}" fill="${BINS[i] >= 60 ? "var(--bad)" : "var(--us-l)"}" opacity="${BINS[i] >= 60 ? .8 : 1}"/>
      <text class="v" x="${x + (bw - 6) / 2}" y="${y - 3}" text-anchor="middle">${k ? Math.round(100 * k / n) + "%" : ""}</text>
      <text x="${x + (bw - 6) / 2}" y="${H - 4}" text-anchor="middle">${BIN_LAB[i]} s</text>`;
  }).join("")}</svg>`;
}
const fs_ = v => v == null ? "–" : fmt(v);
function renderLines() {
  const fmax = st.until ? NOW : Infinity;
  const SH = shiftsUntil(fmax).filter(s => s[2] > s[1]);
  const E = evs(), shots = E.filter(e => e.type === "shot"), goals = E.filter(e => e.type === "goal");
  const XGON = hasXG(), PLB = D.ball ? ballCalc(fmax).PL : null;
  const L = lineDefs().map(l => {
    const nums = l.pl.map(p => p.n), isDef = n => l.pl.some(p => p.n === n && p.def);
    const mine = SH.filter(s => nums.includes(s[0]));
    const rests = nums.flatMap(n => { const a = SH.filter(s => s[0] === n); return a.slice(1).map((s, i) => (s[1] - a[i][2]) / D.fps); });
    const ST = lineStints(nums, fmax), inS = f => ST.some(([a, b]) => a <= f && f < b);
    const t = sum(ST, ([a, b]) => runSec(a, b));
    const F = shots.filter(e => e.team === "own" && inS(e.frame)), A = shots.filter(e => e.team === "opp" && inS(e.frame));
    const gf = goals.filter(e => e.team === "own" && inS(e.frame)).length, ga = goals.filter(e => e.team === "opp" && inS(e.frame)).length;
    const vmin = sum(mine, s => s[3]) / 60, km = sum(mine, s => s[4]) / 1000;
    const players = l.pl.map(p => {
      const a = SH.filter(s => s[0] === p.n), sh = shots.filter(e => e.team === "own" && e.shooter === p.n);
      return { ...p, shifts: a.length, toi: sum(a, s => s[5]), mean: a.length ? sum(a, s => s[5]) / a.length : null, med: median(a.map(s => s[5])),
        km: sum(a, s => s[4]) / 1000, mpm: sum(a, s => s[3]) ? sum(a, s => s[4]) / (sum(a, s => s[3]) / 60) : null,
        g: goals.filter(e => e.team === "own" && e.scorer === p.n).length, a: goals.filter(e => e.team === "own" && e.assist === p.n).length, sh: sh.length };
    });
    const BL = D.ball ? ballCalc(fmax, ST).T : null, pb = nums.map(n => PLB[n] || {});
    const ball = BL ? { pos: BL[0].poss + BL[1].poss ? BL[0].poss / (BL[0].poss + BL[1].poss) : null,
      att: sum(pb, q => q.att || 0), comp: sum(pb, q => q.comp || 0), won: sum(pb, q => q.won || 0), lost: sum(pb, q => q.lost || 0) } : null;
    return { ...l, nums, ball, xF: sum(F, e => e.xg || 0), xA: sum(A, e => e.xg || 0), all: shiftStats(mine.map(s => s[5])), fw: shiftStats(mine.filter(s => !isDef(s[0])).map(s => s[5])),
      df: shiftStats(mine.filter(s => isDef(s[0])).map(s => s[5])), lens: mine.map(s => s[5]),
      rest: median(rests), toi: sum(mine, s => s[5]), km, mpm: vmin ? km * 1000 / vmin : null,
      t, stints: ST.length, stint: median(ST.map(([a, b]) => runSec(a, b)).filter(x => x > 0)),
      F: F.length, A: A.length, oF: F.filter(onGoal).length, oA: A.filter(onGoal).length, sF: F.filter(e => e.slot).length, sA: A.filter(e => e.slot).length,
      gf, ga, players, g: sum(players, p => p.g), pts: sum(players, p => p.g + p.a), shotsBy: sum(players, p => p.sh) };
  });
  // comparison: metric rows, one column per line; [label, value, format, higher is better (null: no highlight)]
  const R = [
    ["Time together", l => l.t, fs_, null], ["Times out together", l => l.stints, v => v, null], ["Median time out together", l => l.stint, fs_, null],
    ["Shifts (all players)", l => l.all.n, v => v, null], ["Avg. shift", l => l.all.mean, fs_, null], ["Median shift", l => l.all.med, fs_, null],
    ["Shifts over 1 min", l => l.all.over, P100, false], ["Median rest", l => l.rest, fs_, null],
    ["Attempts for : against", l => l.F + l.A ? l.F / (l.F + l.A) : null, (v, l) => `${l.F} : ${l.A}`, true],
    ["Attempts share", l => l.F + l.A ? l.F / (l.F + l.A) : null, P100, true],
    ["On goal for : against", l => l.oF + l.oA ? l.oF / (l.oF + l.oA) : null, (v, l) => `${l.oF} : ${l.oA}`, true],
    ["Slot attempts for : against", l => l.sF + l.sA ? l.sF / (l.sF + l.sA) : null, (v, l) => `${l.sF} : ${l.sA}`, true],
    ["Goals for : against", l => l.gf - l.ga, (v, l) => `${l.gf} : ${l.ga}`, true],
    ...(XGON ? [["xG for : against", l => l.xF + l.xA ? l.xF / (l.xF + l.xA) : null, (v, l) => `${l.xF.toFixed(2)} : ${l.xA.toFixed(2)}`, true],
      ["xG share", l => l.xF + l.xA ? l.xF / (l.xF + l.xA) : null, P100, true],
      ["xG for / 10 min", l => l.t ? 600 * l.xF / l.t : null, v => v.toFixed(2), true],
      ["xG against / 10 min", l => l.t ? 600 * l.xA / l.t : null, v => v.toFixed(2), false]] : []),
    ...(D.ball ? [["Possession share", l => l.ball.pos, P100, true],
      ["Passes completed / attempts (its players)", l => l.ball.att ? l.ball.comp / l.ball.att : null, (v, l) => `${l.ball.comp} / ${l.ball.att}`, true],
      ["Pass completion (its players)", l => l.ball.att ? l.ball.comp / l.ball.att : null, P100, true],
      ["Balls won : lost in possession", l => l.ball.won - l.ball.lost, (v, l) => `${l.ball.won} : ${l.ball.lost}`, true]] : []),
    ["Attempts for / 10 min", l => l.t ? 600 * l.F / l.t : null, v => v.toFixed(1), true],
    ["Attempts against / 10 min", l => l.t ? 600 * l.A / l.t : null, v => v.toFixed(1), false],
    ["Goals / points by its players", l => l.pts, (v, l) => `${l.g} / ${l.pts}`, true],
    ["Running pace (m/min)", l => l.mpm, v => Math.round(v), true], ["Distance (all players)", l => l.km, v => v.toFixed(1) + " km", null],
  ];
  const cmp = `<table class="lcmp"><thead><tr><th></th>${L.map(l => `<th>${esc(l.name)}</th>`).join("")}</tr></thead><tbody>${R.map(([lab, f, fm, hb]) => {
    const v = L.map(f), ok = v.filter(x => x != null && !isNaN(x));
    const best = hb == null || ok.length < 2 ? null : hb ? Math.max(...ok) : Math.min(...ok);
    return `<tr><td>${lab}</td>${L.map((l, i) => `<td class="${best != null && v[i] === best ? "hi" : ""}">${v[i] == null ? "–" : esc(fm(v[i], l))}</td>`).join("")}</tr>`;
  }).join("")}</tbody></table>`;
  const blocks = L.map(l => `<div class="blk"><div class="h"><b>${esc(l.name)}</b><small>${l.pl.map(p => esc(p.pos) + " #" + esc(p.n)).join(" · ")}</small></div>
    <div class="vals">${val(fs_(l.all.mean), "Avg. shift")}${val(fs_(l.all.med), "Median shift")}${val(l.all.n ? fs_(l.all.p25) + "–" + fs_(l.all.p75) : "–", "Middle half of shifts")}
      ${val(fs_(l.fw.mean) + " / " + fs_(l.df.mean), "Avg. shift forwards / defenders")}${val(fs_(l.all.max), "Longest shift")}${val(P100(l.all.over), "Over 1 min")}</div>
    ${histo(l.lens)}
    <div class="ltbl"><table><thead><tr><th>Player</th><th>Pos</th><th>Shifts</th><th>Played</th><th>Avg.</th><th>Med.</th><th>m/min</th><th>G</th><th>A</th>${D.ball ? "<th>Pass %</th>" : ""}</tr></thead>
      <tbody>${l.players.map(p => `<tr><td class="tl">${epn(p.n, true)}</td><td>${esc(p.pos)}</td><td>${p.shifts}</td><td>${fmt(p.toi)}</td><td>${fs_(p.mean)}</td><td>${fs_(p.med)}</td>
        <td>${p.mpm == null ? "–" : Math.round(p.mpm)}</td><td>${p.g}</td><td>${p.a}</td>${D.ball ? `<td>${PLB[p.n] ? pct(PLB[p.n].comp, PLB[p.n].att) : "–"}</td>` : ""}</tr>`).join("")}</tbody></table></div>
    <div class="note" style="margin-top:4px">Avg. / med. = shift length (playing time)</div></div>`).join("");
  $("linesBox").innerHTML = `
    <div><div class="until" id="untilLines"></div>${st.until ? `<div class="untilnote">Up to ${clockText(NOW)}, the moment the video shows</div>` : ""}</div>
    <div><h3>Line comparison</h3>${L.length ? cmp : '<div class="note">No lines in this game\'s lineup.</div>'}
      <div class="note">Shift values: all shifts of the line's lineup players (playing time; rest = video time between a player's shifts). Events (attempts, goals${XGON ? ", xG" : ""}${D.ball ? ", possession" : ""}) and "together": while at least 3 of the line's field players were on the rink (a line of fewer players: all of them).${D.ball ? " Passes and balls won / lost: by the line's lineup players." : ""} Best value in gold.</div></div>
    ${L.length ? `<div><h3>Lines</h3><div class="blocks">${blocks}</div>
      <div class="note">Distribution: share of the line's shifts per length; red = over a minute.</div></div>` : ""}`;
  untilSwitch($("untilLines"));
}

// ================= all player stats (overlay) =================
const COLS = [   // [key, header, group, format]
  ["num", "#", "", v => v], ["name", "Name", "", v => v || ""], ["line", "Line", "", v => lineName(v)], ["pos", "Pos", "", v => v || ""],
  ["toi", "Time played", "Time", v => v == null ? "–" : fmt(v * 60)], ["shifts", "Shifts", "Time", v => v ?? "–"],
  ["shift", "Med. shift", "Time", v => v == null ? "–" : fmt(v)], ["rest", "Med. rest", "Time", v => v == null ? "–" : fmt(v)],
  ["km", "Distance km", "Running", v => v?.toFixed(2) ?? "–"], ["mpm", "m/min", "Running", v => v == null ? "–" : Math.round(v)],
  ["vmax", "Top km/h", "Running", v => v?.toFixed(1) ?? "–"], ["hi", "High-int. m", "Running", v => v == null ? "–" : Math.round(v)],
  ["spr", "Sprints", "Running", v => v ?? "–"],
  ["g", "G", "Scoring", v => v], ["a", "A", "Scoring", v => v], ["pts", "Pts", "Scoring", v => v],
  ["sh", "Shots", "Shooting", v => v ?? 0], ["sog", "On goal", "Shooting", v => v ?? 0], ["sogp", "On goal %", "Shooting", P100],
  ["xg", "xG", "Shooting", XG2], ["gmx", "G − xG", "Shooting", v => v == null ? "–" : (v > 0 ? "+" : "") + v.toFixed(2)],
  ["af", "Att. for", "On the rink", v => v ?? "–"], ["aa", "Att. against", "On the rink", v => v ?? "–"],
  ["ash", "Att. share", "On the rink", P100], ["osh", "On goal share", "On the rink", P100],
  ["xgf", "xGF", "On the rink", XG2], ["xga", "xGA", "On the rink", XG2],
  ["gf", "GF", "On the rink", v => v ?? "–"], ["ga", "GA", "On the rink", v => v ?? "–"],
  ["pm", "+/-", "On the rink", v => v == null ? "–" : (v > 0 ? "+" : "") + v],
  ["pdo", "PDO", "On the rink", v => v == null ? "–" : (v * 100).toFixed(0)],
  ["att", "Attack share", "On the rink", P100],
  ["poss", "Possession", "Ball", v => v == null ? "–" : fmt(v)], ["patt", "Passes", "Ball", v => v ?? "–"],
  ["ppct", "Pass %", "Ball", P100], ["won", "Won", "Ball", v => v ?? "–"], ["lost", "Lost", "Ball", v => v ?? "–"],
  ["blk", "Blocks", "Ball", v => v ?? "–"],
];
const XG_COLS = new Set(["xg", "gmx", "xgf", "xga"]);
const cols = () => COLS.filter(c => (!XG_COLS.has(c[0]) || hasXG()) && (c[2] !== "Ball" || D.ball));   // only columns with data
const NO_BEST = new Set(["ga", "aa", "rest", "shift", "shifts", "xga", "lost"]);   // no "best" highlight
function addExtras(rows, fmax) {   // xG (shots by / on the rink) and ball numbers, when the game has them
  const XGON = hasXG(), PL = D.ball ? ballCalc(fmax).PL : null;
  const E = D.events.filter(e => e.type === "shot" && e.frame <= fmax), SH = shiftsUntil(fmax);
  for (const r of rows) {
    if (XGON) {
      const mine = SH.filter(s => s[0] === r.num), on = f => mine.some(s => s[1] <= f && f < s[2]);
      r.xg = sum(E.filter(e => e.team === "own" && e.shooter === r.num), e => e.xg || 0);
      r.gmx = r.g - r.xg;
      r.xgf = sum(E.filter(e => e.team === "own" && on(e.frame)), e => e.xg || 0);
      r.xga = sum(E.filter(e => e.team === "opp" && on(e.frame)), e => e.xg || 0);
    }
    if (PL) { const q = PL[r.num] || {}; Object.assign(r, { poss: q.poss || 0, patt: q.att || 0, ppct: q.att ? q.comp / q.att : null,
      won: q.won || 0, lost: q.lost || 0, blk: q.blk || 0 }); }
  }
  return rows;
}
let SORT = { k: "toi", dir: -1 };
function playerRows(live = st.until) {
  if (live) return addExtras(liveRows(NOW), NOW);
  const sk = Object.fromEntries((D.stats.running || []).map(r => [r.player, r]));
  const sh = Object.fromEntries((D.stats.shooting || []).map(r => [r.player, r]));
  const goals = D.events.filter(e => e.type === "goal" && e.team === "own");
  return addExtras(D.own.filter(n => sk[n] || sh[n]).map(n => {
    const a = sk[n] || {}, b = sh[n] || {}, p = own(n) || {};
    const g = goals.filter(e => e.scorer === n).length, as = goals.filter(e => e.assist === n).length;
    return { num: n, name: p.name, line: a.line ?? b.line, pos: a.position, goalie: p.goalie,
      toi: a.toi_game_min, shifts: a.shifts, shift: a.median_game_shift_s, rest: a.median_rest_s,
      km: a.distance_km, mpm: a.m_per_min, vmax: a.max_speed_kmh, hi: a.hi_dist_m, spr: a.sprints,
      g, a: as, pts: g + as, sh: b.shots, sog: b.on_goal, sogp: b.shots ? b.on_goal_pct : null,
      af: b.attempts_for, aa: b.attempts_against, ash: b.attempts_share, osh: b.on_goal_share,
      gf: a.goals_for, ga: a.goals_against, pm: a.plus_minus, pdo: b.pdo, att: a.attack_share };
  }), Infinity);
}
function renderTable() {
  const C = cols();
  const rows = playerRows().filter(r => !r.goalie);
  const k = SORT.k;
  rows.sort((a, b) => {
    const x = a[k], y = b[k];
    if (x == null && y == null) return 0; if (x == null) return 1; if (y == null) return -1;
    const nx = +x, ny = +y;
    return (isNaN(nx) || isNaN(ny) ? String(x).localeCompare(String(y)) : nx - ny) * SORT.dir;
  });
  const best = {};
  for (const [key, , grp] of C) if (grp && !NO_BEST.has(key)) {
    const v = rows.map(r => r[key]).filter(v => v != null && !isNaN(v));
    if (v.length) best[key] = Math.max(...v);
  }
  const groups = [];
  for (const c of C) { if (!groups.length || groups[groups.length - 1][0] !== c[2]) groups.push([c[2], 0]); groups[groups.length - 1][1]++; }
  $("ptbl").innerHTML = `<table><thead>
    <tr class="grp">${groups.map(([n, c]) => `<th colspan="${c}">${n}</th>`).join("")}</tr>
    <tr class="cols">${C.map(c => `<th data-k="${c[0]}" class="${c[0] === "name" ? "tl " : ""}${c[0] === k ? "sorted" : ""}">${c[1]}${c[0] === k ? (SORT.dir > 0 ? " ▲" : " ▼") : ""}</th>`).join("")}</tr></thead>
    <tbody>${rows.map(r => `<tr data-n="${esc(r.num)}" class="${r.num === st.sp ? "sel" : ""}">${C.map(c => {
      const v = r[c[0]];
      return `<td class="${c[0] === "name" ? "tl" : ""}${best[c[0]] != null && v === best[c[0]] && v > 0 ? " hi" : ""}">${esc(c[3](v))}</td>`;
    }).join("")}</tr>`).join("")}</tbody></table>`;
  for (const th of $("ptbl").querySelectorAll("th[data-k]")) th.onclick = () => {
    const key = th.dataset.k;
    SORT = { k: key, dir: SORT.k === key ? -SORT.dir : (["num", "name", "line", "pos"].includes(key) ? 1 : -1) };
    renderTable();
  };
  if (!MOBILE) for (const tr of $("ptbl").querySelectorAll("tbody tr")) tr.onclick = () => {   // pick a player: back to the shifts tab
    $("overlay").hidden = true; st.sp = tr.dataset.n; setTab("shifts");
  };
}
$("allBtn").onclick = () => { $("ovTitle").textContent = "All player stats · " + D.title + " " + D.score; $("overlay").hidden = false; refreshStats(true); };
$("ovClose").onclick = () => { $("overlay").hidden = true; };
$("overlay").onclick = e => { if (e.target === $("overlay")) $("overlay").hidden = true; };

async function reloadIndex() {
  GAMES = await (await fetch("data/games.json", { cache: "no-store" })).json();
  try { COMPS = await (await fetch("data/competitions.json", { cache: "no-store" })).json(); } catch (e) { COMPS = []; }
  SUMS = {};
}

// ================= season page (#season/<comp>) =================
let SSORT = { k: "pts", dir: -1 };
async function showSeason(id) {
  if (ready) player.pauseVideo();
  $("menuView").hidden = true; $("gameView").hidden = true; $("seasonView").hidden = false; $("backBtn").hidden = false;
  $("title").textContent = compName(id) + " · Season";
  document.title = compName(id) + " · Game Center";
  const games = GAMES.filter(q => q.comp === id);
  await Promise.all(games.filter(q => !SUMS[q.game]).map(async q => {
    SUMS[q.game] = await (await fetch("data/" + (q.summary || q.game + "_summary.json"))).json();
  }));
  renderSeason(games.map(q => SUMS[q.game]), id);
}
function seasonPlayers(sums) {   // season totals per PLAYER: matched by name (numbers can change
  const P_ = {};                 // between games and be reused); without a name by number
  // goalie games and field-player games apart: a player-goalie appears in both tables
  const key = (n, q) => (q.goalie ? "g" : "f") + (q.name ? "n:" + q.name.trim().toLowerCase().replace(/\s+/g, " ") : "#" + n);
  for (const g of sums) for (const [n, q] of Object.entries(g.players)) {
    const k_ = key(n, q);
    const t = P_[k_] = P_[k_] || { nums: {}, name: q.name, goalie: q.goalie, pos: {}, gp: 0 };
    t.nums[n] = (t.nums[n] || 0) + 1;
    t.name = t.name || q.name; t.goalie = t.goalie || q.goalie;
    if (q.position) t.pos[q.position] = (t.pos[q.position] || 0) + 1;
    t.gp++;
    for (const k of ["g", "a", "toi_game_min", "toi_min", "shifts", "distance_km", "hi_dist_m", "sprints", "goals_for", "goals_against",
      "plus_minus", "shots", "on_goal", "attempts_for", "attempts_against", "on_goal_for", "on_goal_against", "shift_game_s",
      "faced", "saves", "slot_faced", "slot_saves", "xg", "poss_s", "pass_att", "pass_comp", "pass_rec", "won", "lost"]) t[k] = (t[k] || 0) + (q[k] || 0);
    if (q.xg != null) { t.xg_gp = (t.xg_gp || 0) + 1; t.g_xg = (t.g_xg || 0) + (q.g || 0); }   // goals of the games with xG
    if (q.pass_att != null) t.ball_gp = (t.ball_gp || 0) + 1;
    if (q.pass_rec != null) t.rec_gp = (t.rec_gp || 0) + 1;
    t.vmax = Math.max(t.vmax || 0, q.max_speed_kmh || 0);
    t.lens = (t.lens || []).concat(q.shift_lens || []);
  }
  return Object.values(P_).map(t => ({ ...t,
    // all numbers of the season, the most used first ("7/17")
    num: Object.entries(t.nums).sort((a, b) => b[1] - a[1] || a[0] - b[0]).map(x => x[0]).join("/"),
    pos: Object.entries(t.pos).sort((a, b) => b[1] - a[1]).map(x => x[0])[0] || "",
    pts: t.g + t.a, tpg: t.toi_game_min / t.gp, kmg: t.distance_km / t.gp,
    mpm: t.toi_min ? t.distance_km * 1000 / t.toi_min : null, shift: t.shifts ? t.shift_game_s / t.shifts : null,
    sogp: t.shots ? t.on_goal / t.shots : null, ash: t.attempts_for + t.attempts_against ? t.attempts_for / (t.attempts_for + t.attempts_against) : null,
    osh: t.on_goal_for + t.on_goal_against ? t.on_goal_for / (t.on_goal_for + t.on_goal_against) : null,
    sprg: t.sprints / t.gp, svp: t.faced ? t.saves / t.faced : null,
    gpsog: t.on_goal ? t.g / t.on_goal : null, gpatt: t.shots ? t.g / t.shots : null,
    sogpg: t.on_goal / t.gp, ppg: (t.g + t.a) / t.gp,
    medsh: t.lens.length ? median(t.lens) : null, over1: t.lens.length ? t.lens.filter(x => x > 60).length / t.lens.length : null,
    xg: t.xg_gp ? t.xg : null, gmx: t.xg_gp ? t.g_xg - t.xg : null,
    ppct: t.pass_att ? t.pass_comp / t.pass_att : null, patt: t.ball_gp ? t.pass_att : null,
    prec: t.rec_gp ? t.pass_rec : null, poss: t.ball_gp ? t.poss_s : null, won: t.ball_gp ? t.won : null, lost: t.ball_gp ? t.lost : null,
    aa10: t.toi_game_min ? t.attempts_against / t.toi_game_min * 10 : null,
    af10: t.toi_game_min ? t.attempts_for / t.toi_game_min * 10 : null }));
}
const SCOLS = [   // season player table: [key, header, format]
  ["num", "#", v => v], ["name", "Name", v => v || ""], ["pos", "Pos", v => v], ["gp", "GP", v => v],
  ["g", "G", v => v], ["a", "A", v => v], ["pts", "Pts", v => v],
  ["shots", "Shots", v => v], ["on_goal", "On goal", v => v], ["sogp", "On goal %", P100],
  ["toi_game_min", "Time played", v => fmt(v * 60)], ["tpg", "Per game", v => fmt(v * 60)], ["shifts", "Shifts", v => v],
  ["shift", "Avg. shift", v => v == null ? "–" : fmt(v)], ["medsh", "Med. shift", v => v == null ? "–" : fmt(v)],
  ["over1", "Shifts > 1 min", P100],
  ["distance_km", "Distance km", v => v.toFixed(1)], ["kmg", "km / game", v => v.toFixed(2)], ["mpm", "m/min", v => v == null ? "–" : Math.round(v)],
  ["vmax", "Top km/h", v => v ? v.toFixed(1) : "–"], ["sprints", "Sprints", v => v],
  ["attempts_for", "Att. for", v => v], ["attempts_against", "Att. against", v => v], ["ash", "Att. share", P100], ["osh", "On goal share", P100],
  ["goals_for", "GF", v => v], ["goals_against", "GA", v => v], ["plus_minus", "+/-", v => (v > 0 ? "+" : "") + v],
  ["xg", "xG", v => v.toFixed(2)], ["gmx", "G − xG", v => (v > 0 ? "+" : "") + v.toFixed(2)],
  ["poss", "Possession", v => fmt(v)], ["patt", "Passes", v => v], ["ppct", "Pass %", P100], ["won", "Won", v => v], ["lost", "Lost", v => v],
];
function exclGames(id, set) {   // games left out of the season numbers (per competition-season, this browser)
  try { if (set) localStorage.setItem("fb_excl_" + id, JSON.stringify([...set])); return new Set(JSON.parse(localStorage.getItem("fb_excl_" + id) || "[]")); }
  catch (e) { return set || exclGames.mem[id] || new Set(); }
}
exclGames.mem = {};
function seasonShifts(sums) {   // shift lengths of field players over the selected games: all / forwards / defenders
  const all = [], fw = [], df = [], rest = [], per = [];
  let missing = 0;
  for (const g of sums) {
    const mine = [];
    for (const q of Object.values(g.players)) {
      if (q.goalie) continue;
      if (!q.shift_lens) { if (q.shifts) missing++; continue; }
      mine.push(...q.shift_lens); all.push(...q.shift_lens); rest.push(...(q.rest_s || []));
      if (["LW", "C", "RW"].includes(q.position)) fw.push(...q.shift_lens); else if (["LD", "RD"].includes(q.position)) df.push(...q.shift_lens);
    }
    per.push([g, shiftStats(mine)]);
  }
  return { all: shiftStats(all), fw: shiftStats(fw), df: shiftStats(df), lens: all, rest: median(rest), per, missing };
}
function renderSeason(ALL, id) {
  ALL.sort((a, b) => (a.date || "").localeCompare(b.date || ""));
  const EX = exclGames(id);
  const sums = ALL.filter(g => !EX.has(g.game));
  const tot = t => k => sum(sums, g => g.team[t][k] || 0);
  const O = tot("own"), T = tot("opp");
  const w = sums.filter(g => g.result === "W").length, d = sums.filter(g => g.result === "D").length, l = sums.filter(g => g.result === "L").length;
  const gf = sum(sums, g => +g.score.split(":")[0]), ga = sum(sums, g => +g.score.split(":")[1]);
  const pl = seasonPlayers(sums), fp = pl.filter(p => !p.goalie), gks = pl.filter(p => p.goalie);
  const minGp = Math.max(1, Math.ceil(sums.length / 2));
  const FWD = p => ["LW", "C", "RW"].includes(p.pos), DEF = p => ["LD", "RD"].includes(p.pos);
  const rank = (title, key, f = v => v, filt = () => true, asc = false) => {
    const r = fp.filter(p => p[key] != null && filt(p)).sort((a, b) => asc ? a[key] - b[key] : b[key] - a[key]).slice(0, 5);
    return `<div class="rank"><div class="lab">${title}</div><ol>${r.map(p => `<li><span>#${esc(p.num.split("/").join("/#"))} ${esc(p.name || "")}</span><b>${f(p[key])}</b></li>`).join("") || '<li><span class="note">–</span></li>'}</ol></div>`;
  };
  const minSog = 3, minAtt = 5, minPass = 20;
  const SS = seasonShifts(sums);
  const tile = (n, d_) => `<div class="tile"><div class="n">${n}</div><div class="d">${d_}</div></div>`;
  // xG / ball totals only over the games that have them
  const XS = sums.filter(g => g.team.own.xg != null), BS = sums.filter(g => g.team.ball);
  const bt = (t, k) => sum(BS, g => g.team[t][k] || 0), xt = t => sum(XS, g => g.team[t].xg || 0);
  const extraTiles = (XS.length ? tile(`${xt("own").toFixed(1)} : ${xt("opp").toFixed(1)}`, "Expected goals (xG)" + (XS.length < sums.length ? ` · ${XS.length} games` : ""))
      + tile(pct(xt("own"), xt("own") + xt("opp")), "xG share") : "")
    + (BS.length ? tile(pct(bt("own", "poss_s"), bt("own", "poss_s") + bt("opp", "poss_s")), "Possession" + (BS.length < sums.length ? ` · ${BS.length} games` : ""))
      + tile(`${pct(bt("own", "pass_comp"), bt("own", "pass_att"))} : ${pct(bt("opp", "pass_comp"), bt("opp", "pass_att"))}`, "Pass completion")
      + tile(`${pct(bt("own", "pass_fwd"), bt("own", "pass_xy"))} : ${pct(bt("opp", "pass_fwd"), bt("opp", "pass_xy"))}`, "Forward passes") : "");
  const scols = SCOLS.filter(c => (!["xg", "gmx"].includes(c[0]) || XS.length) && (!["poss", "patt", "ppct", "won", "lost"].includes(c[0]) || BS.length));
  $("seasonView").innerHTML = `
    <div class="box"><h3>Team</h3><div class="tiles wide">
      ${tile(sums.length, "Games")}${tile(`${w}-${d}-${l}`, "Won - drawn - lost")}${tile(`${gf} : ${ga}`, "Goals")}
      ${tile(`${O("attempts")} : ${T("attempts")}`, "Shot attempts")}${tile(`${O("on_goal")} : ${T("on_goal")}`, "Shots on goal")}
      ${tile(pct(O("attempts"), O("attempts") + T("attempts")), "Attempts share")}
      ${tile(pct(O("shot_goals"), O("on_goal")), "Shooting %")}${tile(pct(T("on_goal") - T("shot_goals"), T("on_goal")), "Save %")}
      ${tile(`${O("slot")} : ${T("slot")}`, "Slot attempts")}${tile(`${O("pim")} : ${T("pim")}`, "Penalty minutes")}
      ${extraTiles}
      ${tile(sum(fp, p => p.distance_km).toFixed(1) + " km", "Field players' distance")}${tile((sum(fp, p => p.distance_km) / Math.max(1, sums.length)).toFixed(1) + " km", "Distance per game")}
    </div></div>
    <div class="box"><h3>Shifts</h3>${SS.all.n ? `<div class="tiles wide">
      ${tile(SS.all.n, "Shifts (field players)")}${tile(fs_(SS.all.mean), "Avg. shift")}${tile(fs_(SS.all.med), "Median shift")}
      ${tile(fs_(SS.all.p25) + "–" + fs_(SS.all.p75), "Middle half of shifts")}${tile(P100(SS.all.over), "Shifts over 1 min")}${tile(fs_(SS.rest), "Median rest")}
      ${tile(fs_(SS.fw.mean) + " / " + fs_(SS.fw.med), "Forwards: avg. / median")}${tile(fs_(SS.df.mean) + " / " + fs_(SS.df.med), "Defenders: avg. / median")}
      ${tile(P100(SS.fw.over) + " / " + P100(SS.df.over), "Over 1 min: fwd / def")}</div>
      ${histo(SS.lens)}
      <div class="stbl" style="margin-top:10px"><table><thead><tr><th>Date</th><th class="tl">Game</th><th>Shifts</th><th>Avg. shift</th><th>Median</th><th>Middle half</th><th>Over 1 min</th><th>Longest</th></tr></thead>
        <tbody>${SS.per.map(([g, q]) => `<tr><td>${esc(g.date || "")}</td><td class="tl">${esc(g.title)}</td><td>${q.n}</td><td>${fs_(q.mean)}</td><td>${fs_(q.med)}</td>
          <td>${q.n ? fs_(q.p25) + "–" + fs_(q.p75) : "–"}</td><td>${P100(q.over)}</td><td>${fs_(q.max)}</td></tr>`).join("")}</tbody></table></div>`
      : '<div class="note">No shift lengths in the selected games.</div>'}
      <div class="note">Playing time of each shift (field players); rest = video time between a player's shifts. Distribution: red = over a minute.${SS.missing ? " Some games were uploaded before shift lengths were part of the file: upload their file again to include them." : ""}</div></div>
    <div class="box"><h3>Games</h3>
      <div class="selbar"><span class="note" style="margin:0;flex:1">${sums.length} of ${ALL.length} games selected: all numbers on this page use only the ticked games.</span>
        <button class="btn solid" id="selAll">Select all</button></div>
      <div class="stbl"><table>
      <thead><tr><th></th><th>Date</th><th class="tl">Game</th><th>Result</th><th>Attempts</th><th>On goal</th><th>Shooting %</th><th>Save %</th><th>PIM</th>${XS.length ? "<th>xG</th>" : ""}${BS.length ? "<th>Possession</th><th>Pass %</th>" : ""}</tr></thead>
      <tbody>${ALL.map(g => `<tr class="click${EX.has(g.game) ? " off" : ""}" data-g="${esc(g.game)}"><td><input type="checkbox" class="gsel" data-sel="${esc(g.game)}"${EX.has(g.game) ? "" : " checked"} title="Count this game"></td><td>${esc(g.date || "")}</td><td class="tl">${esc(g.title)}</td>
        <td><span class="res ${g.result}">${g.result}</span> ${esc(g.score)}</td><td>${g.team.own.attempts} : ${g.team.opp.attempts}</td>
        <td>${g.team.own.on_goal} : ${g.team.opp.on_goal}</td><td>${pct(g.team.own.shot_goals, g.team.own.on_goal)}</td>
        <td>${pct(g.team.opp.on_goal - g.team.opp.shot_goals, g.team.opp.on_goal)}</td><td>${g.team.own.pim} : ${g.team.opp.pim}</td>
        ${XS.length ? `<td>${g.team.own.xg != null ? g.team.own.xg.toFixed(1) + " : " + g.team.opp.xg.toFixed(1) : "–"}</td>` : ""}
        ${BS.length ? (g.team.ball ? `<td>${pct(g.team.own.poss_s, g.team.own.poss_s + g.team.opp.poss_s)}</td><td>${pct(g.team.own.pass_comp, g.team.own.pass_att)} : ${pct(g.team.opp.pass_comp, g.team.opp.pass_att)}</td>` : "<td>–</td><td>–</td>") : ""}</tr>`).join("")}</tbody></table></div></div>
    <div class="box"><h3>Rankings</h3><div class="ranks">
      ${rank("Points", "pts")}${rank("Goals", "g")}${rank("Assists", "a")}${rank("Shots on goal", "on_goal")}
      ${rank("+/-", "plus_minus", v => (v > 0 ? "+" : "") + v)}
      ${rank("Attempts share on the rink", "ash", P100, p => p.gp >= minGp)}
      ${rank("Time played per game", "tpg", v => fmt(v * 60))}${rank("Distance per game", "kmg", v => v.toFixed(2) + " km")}
      ${rank("Running pace", "mpm", v => Math.round(v) + " m/min", p => p.gp >= minGp)}
      ${rank("Top speed", "vmax", v => v.toFixed(1) + " km/h")}${rank("Sprints per game", "sprg", v => v.toFixed(1))}
      ${rank("Goals per shot on goal", "gpsog", P100, p => p.on_goal >= minSog)}
      ${rank("Goals per shot attempt", "gpatt", P100, p => p.shots >= minAtt)}
      ${XS.length ? rank("Expected goals (xG)", "xg", v => v.toFixed(2)) + rank("Goals above xG", "gmx", v => (v > 0 ? "+" : "") + v.toFixed(2)) : ""}
      ${BS.length ? rank("Passes", "patt") + rank("Passes received", "prec") + rank("Pass completion", "ppct", P100, p => p.patt >= minPass) + rank("Balls won", "won") : ""}
    </div><h3 style="margin-top:16px">Forwards</h3><div class="ranks">
      ${rank("Points per game", "ppg", v => v.toFixed(2), FWD)}
      ${rank("Shots on goal per game", "sogpg", v => v.toFixed(1), FWD)}
      ${rank("Attempts for / 10 min on the rink", "af10", v => v.toFixed(1), p => FWD(p) && p.gp >= minGp)}
      ${rank("Attempts share on the rink", "ash", P100, p => FWD(p) && p.gp >= minGp)}
      ${rank("Running pace", "mpm", v => Math.round(v) + " m/min", p => FWD(p) && p.gp >= minGp)}${rank("Distance per game", "kmg", v => v.toFixed(2) + " km", FWD)}
      ${rank("Top speed", "vmax", v => v.toFixed(1) + " km/h", FWD)}${rank("Sprints per game", "sprg", v => v.toFixed(1), FWD)}
    </div><h3 style="margin-top:16px">Defenders</h3><div class="ranks">
      ${rank("Fewest attempts against / 10 min", "aa10", v => v.toFixed(1), p => DEF(p) && p.gp >= minGp, true)}
      ${rank("Attempts share on the rink", "ash", P100, p => DEF(p) && p.gp >= minGp)}
      ${rank("+/-", "plus_minus", v => (v > 0 ? "+" : "") + v, DEF)}
      ${rank("Time played per game", "tpg", v => fmt(v * 60), DEF)}
      ${rank("Running pace", "mpm", v => Math.round(v) + " m/min", p => DEF(p) && p.gp >= minGp)}${rank("Distance per game", "kmg", v => v.toFixed(2) + " km", DEF)}
      ${rank("Top speed", "vmax", v => v.toFixed(1) + " km/h", DEF)}${rank("Sprints per game", "sprg", v => v.toFixed(1), DEF)}
    </div><div class="note">Shares, rates and pace: players with at least ${minGp} game${minGp > 1 ? "s" : ""}; goals per shot on goal: at least ${minSog} on goal, per attempt: at least ${minAtt} attempts. Forwards / defenders by their most played position. Players are matched by name across games; all their numbers of the season are shown.</div></div>
    <div class="box"><h3>Players</h3><div class="stbl" id="stbl"></div>
      <div class="note">Season totals. Time played in game clock time; distance, pace and speed from the tracking; "on the rink" values while the player was on the rink.${XS.length ? " xG: games with expected goals." : ""}${BS.length ? ` Possession, passes, balls won / lost: games with ball data; pass completion from ${minPass} passes.` : ""} Click a column to sort.</div></div>
    ${gks.length ? `<div class="box"><h3>Goalies</h3><div class="stbl"><table><thead><tr><th>#</th><th class="tl">Name</th><th>GP</th><th>Time played</th><th>Shots on goal</th><th>Saves</th><th>Save %</th><th>Slot saved</th><th>Outside saved</th></tr></thead>
      <tbody>${gks.map(p => `<tr><td>${esc(p.num)}</td><td class="tl">${esc(p.name || "")}</td><td>${p.gp}</td><td>${fmt(p.toi_game_min * 60)}</td><td>${p.faced}</td><td>${p.saves}</td>
        <td>${pct(p.saves, p.faced)}</td><td>${p.slot_saves}/${p.slot_faced}</td><td>${p.saves - p.slot_saves}/${p.faced - p.slot_faced}</td></tr>`).join("")}</tbody></table></div></div>` : ""}`;
  for (const tr of $("seasonView").querySelectorAll("tr[data-g]")) tr.onclick = () => { location.hash = tr.dataset.g; };
  for (const cb of $("seasonView").querySelectorAll("input[data-sel]")) {
    cb.onclick = e => e.stopPropagation();   // not the row's "open the game"
    cb.onchange = () => {
      const ex = exclGames(id);
      if (cb.checked) ex.delete(cb.dataset.sel); else ex.add(cb.dataset.sel);
      if (ex.size >= ALL.length) { cb.checked = true; return; }   // at least one game
      exclGames.mem[id] = ex; exclGames(id, ex); renderSeason(ALL, id);
    };
  }
  $("selAll").onclick = () => { exclGames.mem[id] = new Set(); exclGames(id, new Set()); renderSeason(ALL, id); };
  const table = () => {
    const k = SSORT.k;
    const rows = fp.slice().sort((a, b) => {
      const x = a[k], y = b[k];
      if (x == null && y == null) return 0; if (x == null) return 1; if (y == null) return -1;
      return (typeof x === "string" && isNaN(+x) ? x.localeCompare(y) : x - y) * SSORT.dir;
    });
    $("stbl").innerHTML = `<table><thead><tr>${scols.map(c => `<th data-k="${c[0]}" class="${c[0] === "name" ? "tl " : ""}${c[0] === k ? "sorted" : ""}">${c[1]}${c[0] === k ? (SSORT.dir > 0 ? " ▲" : " ▼") : ""}</th>`).join("")}</tr></thead>
      <tbody>${rows.map(r => `<tr>${scols.map(c => `<td class="${c[0] === "name" ? "tl" : ""}">${esc(r[c[0]] == null ? "–" : c[2](r[c[0]]))}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
    const w1 = Math.floor($("stbl").querySelector("th").getBoundingClientRect().width) - 1;   // name column sticks right of the # column (1 px overlap: no gap)
    for (const c of $("stbl").querySelectorAll("th:nth-child(2), td:nth-child(2)")) c.style.left = w1 + "px";
    for (const th of $("stbl").querySelectorAll("th")) th.onclick = () => {
      SSORT = { k: th.dataset.k, dir: SSORT.k === th.dataset.k ? -SSORT.dir : (["num", "name", "pos"].includes(th.dataset.k) ? 1 : -1) };
      table();
    };
  };
  table();
}

// ---------- Space = play / pause, whatever has the focus (capture phase; the keyup is
// swallowed too, so a focused button or toggle is not clicked; inside the YouTube
// player YouTube handles Space itself)
const typing = e => { const t = e.target; return t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName)) && t.type !== "checkbox"; };
function spaceKey(e) {
  if (e.code !== "Space" && e.key !== " ") return;
  if (typing(e)) return;   // spaces in a title / notes field
  if ($("gameView").hidden || !ready) return;
  e.preventDefault(); e.stopPropagation();
  if (e.type === "keydown" && !e.repeat)
    player.getPlayerState() === YT.PlayerState.PLAYING ? player.pauseVideo() : player.playVideo();
}
window.addEventListener("keydown", spaceKey, true);
window.addEventListener("keyup", spaceKey, true);

// ---------- loading
async function loadGame(g) {
  const meta = GAMES.find(q => q.game === g);
  D = await (await fetch("data/" + (meta.file || g + ".json"))).json();
  D.ui_them = uiColor(D.them_color); D.us = D.us || "Us"; setUs(D.us_color);
  prep();
  try { st.sync = parseFloat(localStorage.getItem("fb_sync_" + g)) || 0; } catch (e) { st.sync = 0; }
  setSync(st.sync);
  st.player = ""; st.sp = ""; st.only = false; st.pair = []; PM.from = PM.to = "";
  chipModeUI();
  buildControls(); renderList();
  if (player && ready) player.cueVideoById(D.youtube);
}
const MOBILE = /Mobi|Android|iPhone|iPod|iPad/i.test(navigator.userAgent) ||
  (matchMedia("(pointer: coarse)").matches && !matchMedia("(any-pointer: fine)").matches);
(async () => {
  if (MOBILE) {   // phones: stats only, the video opens on YouTube (new tab); stats only
    document.body.classList.add("mob");
    let gone = false;
    try { gone = sessionStorage.getItem("fb_mbanner") === "1"; } catch (e) {}
    $("mbanner").hidden = gone;
    $("mbClose").onclick = () => { $("mbanner").hidden = true; try { sessionStorage.setItem("fb_mbanner", "1"); } catch (e) {} };
  }
  try { await reloadIndex(); } catch (e) { GAMES = []; COMPS = []; }
  if (MOBILE) { await route(); return; }   // no player, no live loop
  const s = document.createElement("script");
  s.src = "https://www.youtube.com/iframe_api";
  document.head.appendChild(s);
  await route();
  requestAnimationFrame(loop);
})();
