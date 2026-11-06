// JEV-Arena live viewer: tabs, start/stop, SSE (polling fallback), canvas boards.
"use strict";
const C = { navy: "#1F3864", teal: "#0E8C8C", orange: "#D9731A", red: "#C0504D", grid: "#C9D3DF",
            stack: "#57698B", text: "#262626", muted: "#555", lightTeal: "#9FCFCE", pt: "#E3E8EF", panel: "#F5F7FA" };
const REASON = { executed: ["executed", "ok", C.teal], locked_before_answer: ["locked before answer", "bad", C.red],
  locked_during_input: ["locked during input", "bad", C.red],
  path_diverted: ["path diverted", "warn", C.orange], path_blocked: ["path blocked", "warn", C.orange],
  deadline_missed: ["deadline missed", "bad", C.red], invalid_option: ["invalid answer", "bad", C.red],
  ok: ["played", "ok", C.teal], no_answer: ["no answer", "bad", C.red], invalid: ["invalid answer", "bad", C.red] };
const $ = (id) => document.getElementById(id);
let activeGame = "tetris", lastSeq = -1, es = null, pollTimer = null;

const fmtMs = (ms) => ms == null ? "-" : (ms < 10 ? ms.toFixed(2) : Math.round(ms).toLocaleString()) + " ms";
// latency source label from the run's latency mode (not from skipped_call): every
// decision of a trace run carries a sampled latency, skipped or not.
const latTag = (d) => d.latency_mode === "trace" ? ` (trace, ${d.metric || "wall"}${d.skipped_call ? ", call skipped" : ""})`
  : (d.latency_mode === "live" ? " (live wall)" : "");
const fmtP = (p) => p == null ? "-" : p.toFixed(2);

function option(sel, value, text) { const o = document.createElement("option"); o.value = value; o.textContent = text; sel.appendChild(o); }

// ---------------------------------------------------------------- tabs
function selectTab(game, focus) {
  activeGame = game;
  for (const g of ["tetris", "backgammon"]) {
    const tab = $("tab-" + g), on = g === game;
    tab.setAttribute("aria-selected", String(on)); tab.tabIndex = on ? 0 : -1;
    $("panel-" + g).hidden = !on;
    if (on && focus) tab.focus();
  }
}
function initTabs() {
  const tabs = ["tetris", "backgammon"];
  for (const g of tabs) {
    const t = $("tab-" + g);
    t.addEventListener("click", () => selectTab(g, false));
    t.addEventListener("keydown", (e) => {
      const i = tabs.indexOf(g);
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault(); selectTab(tabs[(i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length], true);
      } else if (e.key === "Home") { e.preventDefault(); selectTab(tabs[0], true); }
      else if (e.key === "End") { e.preventDefault(); selectTab(tabs[tabs.length - 1], true); }
    });
  }
}

// ---------------------------------------------------------------- API
async function api(path, body) {
  const opt = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch(path, opt);
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}
function setStatus(text, error) { const s = $("status"); s.textContent = text; s.classList.toggle("error", !!error); }

async function loadConfig() {
  const cfg = await api("/api/config");
  $("loadavg").textContent = cfg.loadavg.map((x) => x.toFixed(0)).join(" / ");
  for (const e of cfg.tetris.engines) option($("t-engine"), e, e);
  for (const l of cfg.tetris.levels) option($("t-level"), l, String(l));
  $("t-level").value = "19";
  for (const e of cfg.backgammon.engines) option($("b-engine"), e, e);
  for (const m of cfg.backgammon.move_clocks) option($("b-clock"), m === null ? "none" : m, m === null ? "none" : m + " ms");
  $("b-clock").value = "1000";
  for (const sel of [$("t-latency"), $("b-latency")]) for (const m of cfg.latency_modes) option(sel, m, m === "live" ? "live (measured)" : "trace (E1)");
}

function startBody(game) {
  if (game === "tetris") return { game, engine: $("t-engine").value, level: +$("t-level").value, latency: $("t-latency").value,
    seed: +$("t-seed").value || 0, pace_ms: +$("t-pace").value || 0, jev_view: $("t-jev").checked };
  const clk = $("b-clock").value;
  return { game, engine: $("b-engine").value, latency: $("b-latency").value, move_time_ms: clk === "none" ? null : +clk,
    seed: +$("b-seed").value || 0, pace_ms: +$("b-pace").value || 0 };
}
function initForms() {
  for (const g of ["tetris", "backgammon"]) {
    const f = $("form-" + g);
    f.addEventListener("submit", async (e) => {
      e.preventDefault();
      try { await api("/api/start", startBody(g)); setStatus(`Starting ${g}...`); }
      catch (err) { setStatus("Could not start: " + err.message, true); }
    });
    f.querySelector("button.stop").addEventListener("click", async () => {
      try { await api("/api/stop", {}); } catch (err) { setStatus("Stop failed: " + err.message, true); }
    });
  }
}

// ---------------------------------------------------------------- frames
let lastStatusKey = "";
function onFrame(fr) {
  if (!fr || fr.seq === lastSeq) return;
  lastSeq = fr.seq;
  const key = fr.status + (fr.game || "") + (fr.error || "");
  if (key !== lastStatusKey) {                       // announce only status changes (aria-live)
    lastStatusKey = key;
    const msg = { idle: "Idle.", loading: `Loading ${fr.config?.engine} (${fr.game})...`, running: `Running ${fr.config?.engine} (${fr.game}).`,
      done: `Game over.`, stopped: "Stopped.", error: "Error: " + fr.error }[fr.status] || fr.status;
    setStatus(msg, fr.status === "error");
  }
  if (fr.game === "tetris" && fr.board) renderTetris(fr);
  if (fr.game === "backgammon" && fr.board) renderBackgammon(fr);
}
function connect() {
  if (window.EventSource && !new URLSearchParams(location.search).has("poll")) {   // ?poll=1 forces polling
    es = new EventSource("/api/stream");
    es.onmessage = (ev) => onFrame(JSON.parse(ev.data));
    es.onerror = () => { if (es.readyState === EventSource.CLOSED) { es = null; startPolling(); } };
  } else startPolling();
}
function startPolling() {
  if (pollTimer) return;
  pollTimer = setInterval(async () => { try { onFrame(await api("/api/state")); } catch (_) { /* server gone */ } }, 300);
}

function bars(ol, top, chosen, label) {
  ol.replaceChildren();
  for (const t of top) {
    const li = document.createElement("li");
    if (t.id === chosen) li.classList.add("chosen");
    const lab = document.createElement("span"); lab.className = "lab"; lab.textContent = label(t);
    const track = document.createElement("span"); track.className = "track";
    const fill = document.createElement("span"); fill.className = "fill"; fill.style.display = "block";
    fill.style.width = (100 * Math.min(1, t.p)).toFixed(1) + "%"; track.appendChild(fill);
    const val = document.createElement("span"); val.className = "val"; val.textContent = t.p.toFixed(2);
    li.append(lab, track, val); li.setAttribute("aria-label", `${label(t)}: ${t.p.toFixed(2)}${t.id === chosen ? " (chosen)" : ""}`);
    ol.appendChild(li);
  }
}
function meter(id, v) { $(id).style.width = (100 * Math.max(0, Math.min(1, v || 0))).toFixed(1) + "%"; }
function setReason(el, reason) {
  const r = REASON[reason] || [reason, "warn"]; el.textContent = r[0]; el.className = r[1];
}
function modelText(m) { return m ? `Model: ${m.run || "?"} gen ${m.gen} (sha256 ${String(m.sha256 || "").slice(0, 8)})` : ""; }

// ---------------------------------------------------------------- Tetris
function renderTetris(fr) {
  const b = fr.board, cv = $("t-canvas"), g = cv.getContext("2d");
  const cs = Math.floor(Math.min(cv.width / b.width, cv.height / b.height));
  g.fillStyle = "#fff"; g.fillRect(0, 0, cv.width, cv.height);
  g.strokeStyle = C.grid; g.lineWidth = 0.5;
  for (let x = 0; x <= b.width; x++) { g.beginPath(); g.moveTo(x * cs, 0); g.lineTo(x * cs, b.height * cs); g.stroke(); }
  for (let y = 0; y <= b.height; y++) { g.beginPath(); g.moveTo(0, y * cs); g.lineTo(b.width * cs, y * cs); g.stroke(); }
  const cell = (c, y, col) => { g.fillStyle = col; g.fillRect(c * cs + 1, (b.height - 1 - y) * cs + 1, cs - 2, cs - 2); };
  b.rows.forEach((m, y) => { for (let c = 0; c < b.width; c++) if ((m >> c) & 1) cell(c, y, C.stack); });
  const rc = (REASON[fr.decision.reason] || [0, 0, C.orange])[2];
  for (const [c, y] of b.cells) if (y >= 0 && y < b.height) cell(c, y, rc);
  const t = fr.totals, d = fr.decision;
  $("t-lines").textContent = t.lines; $("t-pieces").textContent = t.pieces;
  $("t-lat").textContent = fmtMs(d.latency_ms) + latTag(d);
  setReason($("t-reason"), t.topped_out && fr.status === "done" ? "topped out" : d.reason);
  if (t.topped_out && fr.status === "done") $("t-reason").className = "bad";
  $("t-lock").textContent = fmtMs(d.time_to_lock_ms);
  $("t-router").textContent = fr.router ? `${fr.router.escalated ? "escalated" : "System One"} · ${(100 * fr.router.escalation_rate).toFixed(0)}% esc.` : "-";
  const j = fr.jev;
  $("t-model").textContent = modelText(fr.model);
  if (j) {
    $("t-conf").textContent = fmtP(j.confidence); meter("t-conf-m", j.confidence);
    $("t-danger").textContent = fmtP(j.danger); meter("t-danger-m", j.danger ?? 0);
    if (j.health) {
      const best = Object.entries(j.health).sort((a, b) => b[1] - a[1])[0];
      $("t-health").textContent = `${best[0]} (${j.health_score.toFixed(1)}/4)`;
    }
    bars($("t-probs"), j.top, j.choice, (x) => x.label.replace(/^. rotation (\d), leftmost column (\d+)$/, "rot $1, col $2"));
  }
  spark($("t-spark"), fr.latency_hist, d.time_to_lock_ms);
}
function spark(cv, xs, limit) {
  const g = cv.getContext("2d"), w = cv.width, h = cv.height, pad = 4;
  g.clearRect(0, 0, w, h);
  if (!xs || !xs.length) return;
  const lo = Math.log10(0.1), hi = Math.log10(Math.max(10000, ...xs));
  const y = (v) => h - pad - (h - 2 * pad) * (Math.log10(Math.max(v, 0.1)) - lo) / (hi - lo);
  if (limit) { g.strokeStyle = C.red; g.setLineDash([4, 3]); g.beginPath(); g.moveTo(0, y(limit)); g.lineTo(w, y(limit)); g.stroke(); g.setLineDash([]); }
  g.strokeStyle = C.navy; g.lineWidth = 2; g.beginPath();
  xs.forEach((v, i) => { const x = pad + (w - 2 * pad) * i / Math.max(1, xs.length - 1); i ? g.lineTo(x, y(v)) : g.moveTo(x, y(v)); });
  g.stroke();
  g.fillStyle = C.muted; g.font = "11px sans-serif";
  g.fillText("dashed: time to lock", w - 120, 12);
  g.fillStyle = C.muted; g.textAlign = "left";
  for (const [v, t] of [[1, "1 ms"], [100, "100 ms"], [10000, "10 s"]]) { g.fillText(t, pad, y(v) - 3); g.strokeStyle = C.grid; g.lineWidth = 0.5; g.beginPath(); g.moveTo(0, y(v)); g.lineTo(w, y(v)); g.stroke(); }
  cv.setAttribute("aria-label", `Decision latency history, last ${xs.length} decisions, latest ${fmtMs(xs[xs.length - 1])}`);
}

// ---------------------------------------------------------------- Backgammon
function renderBackgammon(fr) {
  const cv = $("b-canvas"), g = cv.getContext("2d"), W = cv.width, H = cv.height;
  const bar = 40, off = 44, pw = (W - bar - off - 10) / 12, top = 22, bot = H - 22, ph = (bot - top) * 0.42, r = Math.min(pw * 0.45, 17);
  g.fillStyle = "#fff"; g.fillRect(0, 0, W, H);
  g.fillStyle = C.panel; g.fillRect(0, top, 12 * pw + bar, bot - top);
  g.fillStyle = C.pt; g.fillRect(6 * pw, top, bar, bot - top);
  g.strokeStyle = C.muted; g.strokeRect(0, top, 12 * pw + bar, bot - top); g.strokeRect(12 * pw + bar + 10, top, off - 10, bot - top);
  const px = (pt) => { const isTop = pt >= 13, col = isTop ? pt - 13 : 12 - pt; return [col * pw + pw / 2 + (col >= 6 ? bar : 0), isTop]; };
  g.font = "11px sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
  const disc = (x, y, col) => { g.beginPath(); g.arc(x, y, r, 0, 2 * Math.PI); g.fillStyle = col; g.fill(); g.strokeStyle = "#fff"; g.lineWidth = 1.5; g.stroke(); };
  for (let pt = 1; pt <= 24; pt++) {
    const [x, isTop] = px(pt), base = isTop ? top : bot, tip = isTop ? top + ph : bot - ph;
    g.beginPath(); g.moveTo(x - pw / 2, base); g.lineTo(x + pw / 2, base); g.lineTo(x, tip); g.closePath();
    g.fillStyle = pt % 2 ? C.lightTeal : C.pt; g.fill();
    g.fillStyle = C.muted; g.fillText(String(pt), x, isTop ? top - 10 : bot + 10);
    const n = fr.board.points[pt - 1];
    if (!n) continue;
    const col = n > 0 ? C.navy : C.orange, k = Math.abs(n);
    for (let i = 0; i < Math.min(k, 5); i++) disc(x, isTop ? top + r + 2 + 2 * r * i : bot - r - 2 - 2 * r * i, col);
    if (k > 5) { g.fillStyle = "#fff"; g.font = "bold 12px sans-serif"; g.fillText(String(k), x, isTop ? top + r + 2 + 8 * r : bot - r - 2 - 8 * r); g.font = "11px sans-serif"; }
  }
  const bx = 6 * pw + bar / 2;
  for (let i = 0; i < fr.board.bar[0]; i++) disc(bx, (top + bot) / 2 + 2 * r * (i + 1), C.navy);
  for (let i = 0; i < fr.board.bar[1]; i++) disc(bx, (top + bot) / 2 - 2 * r * (i + 1), C.orange);
  const ox = 12 * pw + bar + 10 + (off - 10) / 2;
  for (let i = 0; i < fr.board.off[0]; i++) { g.fillStyle = C.navy; g.fillRect(ox - 12, bot - 6 - 7 * i, 24, 5); }
  for (let i = 0; i < fr.board.off[1]; i++) { g.fillStyle = C.orange; g.fillRect(ox - 12, top + 1 + 7 * i, 24, 5); }
  const dx = fr.to_move === 0 ? 9.5 * pw + bar : 3 * pw;
  fr.dice.forEach((d, i) => {
    const x = dx - 20 + 40 * i, y = (top + bot) / 2;
    g.fillStyle = "#fff"; g.fillRect(x - 14, y - 14, 28, 28); g.strokeStyle = fr.to_move === 0 ? C.navy : C.orange; g.lineWidth = 2; g.strokeRect(x - 14, y - 14, 28, 28);
    g.fillStyle = C.text; g.font = "bold 15px sans-serif"; g.fillText(String(d), x, y); g.font = "11px sans-serif";
  });
  const d = fr.decision;
  cv.setAttribute("aria-label", `Backgammon board, turn ${fr.turn}, ${fr.to_move === 0 ? "navy" : "orange"} rolled ${fr.dice.join("-")} and played ${d.move}`);
  $("b-turn").textContent = fr.turn; $("b-pips").textContent = fr.board.pips.join("-");
  $("b-move").textContent = `${fr.to_move === 0 ? "navy" : "orange"}: ${d.move}`;
  $("b-lat").textContent = fmtMs(d.latency_ms) + latTag(d); setReason($("b-reason"), d.reason);
  $("b-result").textContent = fr.result ? (fr.result.winner === null ? "turn limit" : `${fr.result.winner === 0 ? "navy" : "orange"} wins ${fr.result.points} pt`) : "-";
  $("b-model").textContent = modelText(fr.engine);
  const j = fr.jev;
  if (j) {
    $("b-conf").textContent = fmtP(j.confidence); meter("b-conf-m", j.confidence);
    $("b-win").textContent = fmtP(j.win); meter("b-win-m", j.win);
    bars($("b-probs"), j.top, j.choice, (x) => x.label);
  }
}

// ---------------------------------------------------------------- boot
document.addEventListener("DOMContentLoaded", async () => {
  initTabs(); initForms();
  if (location.hash === "#backgammon") selectTab("backgammon", false);
  try { await loadConfig(); } catch (e) { setStatus("Could not load config: " + e.message, true); }
  connect();
});
