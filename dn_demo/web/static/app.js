// DroneNation demo GCS front end (no build step, no external libraries).
"use strict";
const $ = (id) => document.getElementById(id);
let S = null;                 // latest state pushed by the server
let scene = null, sceneKey = "";
let wm = null, wmVersion = -1, wmImg = null;
let trail = [], lastTrailT = 0;
const keys = new Set();

// ------------------------------------------------------------------ helpers
async function post(url, body) {
  try {
    const r = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body || {})});
    const j = await r.json().catch(() => ({}));
    if (!r.ok) toast(`${url}: ${j.detail || r.status}`);
    return j;
  } catch (e) { toast(`${url}: ${e}`); }
}
function toast(msg) { console.warn(msg); const el = $("gcsevents"); if (el) { el.innerHTML = `<div class="ERROR">${esc(msg)}</div>` + el.innerHTML; } }
function esc(s) { return String(s).replace(/[&<>]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;"}[c])); }
function fmt(v, d = 2) { return v === null || v === undefined || Number.isNaN(v) ? "--" : Number(v).toFixed(d); }
function tstr(t) { return new Date(t * 1000).toLocaleTimeString(); }
function pill(el, text, cls) { el.textContent = text; el.className = "pill " + (cls || ""); }
function kv(table, rows) { table.innerHTML = rows.map(([k, v]) => `<tr><td>${esc(k)}</td><td>${v}</td></tr>`).join(""); }
function autoCmd(cmd) { return post("/api/autonomy", cmd); }
function spawn() { return (S && S.session && S.session.spawn) ? S.session.spawn : [0, 0, 0]; }

// ------------------------------------------------------------------ websocket
function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.onmessage = (ev) => { S = JSON.parse(ev.data); render(); };
  ws.onclose = () => { pill($("h-link"), "web: reconnecting", "bad"); setTimeout(connect, 1000); };
  window._ws = ws;
}
connect();

// ------------------------------------------------------------------ sticks (keyboard + gamepad)
let sticks = {x: 0, y: 0, z: 0.5, r: 0}, stickSource = "none";
document.addEventListener("keydown", (e) => {
  if (!$("kb-enable").checked || e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  keys.add(e.key.toLowerCase()); if (["arrowup", "arrowdown"].includes(e.key.toLowerCase())) e.preventDefault();
});
document.addEventListener("keyup", (e) => keys.delete(e.key.toLowerCase()));
window.addEventListener("blur", () => keys.clear());
function readSticks() {
  let s = null;
  if ($("gp-enable").checked && navigator.getGamepads) {
    const gp = [...navigator.getGamepads()].find((g) => g && g.connected);
    $("gp-name").textContent = gp ? gp.id.slice(0, 40) : "no gamepad";
    if (gp && gp.axes.length >= 4) {
      const dz = (v) => (Math.abs(v) < 0.08 ? 0 : v);
      // mode 2: left stick = throttle (up) / yaw, right stick = pitch (up = forward) / roll
      s = {x: -dz(gp.axes[3]), y: dz(gp.axes[2]), z: 0.5 - 0.5 * dz(gp.axes[1]), r: dz(gp.axes[0])};
      stickSource = "gamepad";
    }
  }
  if (!s && $("kb-enable").checked) {
    const f = keys.has("shift") ? 1.0 : 0.75, k = (a) => keys.has(a);
    s = {x: (k("w") ? f : 0) - (k("s") ? f : 0), y: (k("d") ? f : 0) - (k("a") ? f : 0),
         z: 0.5 + ((k("r") || k("arrowup")) ? 0.35 : 0) - ((k("f") || k("arrowdown")) ? 0.35 : 0),
         r: (k("e") ? f : 0) - (k("q") ? f : 0)};
    stickSource = "keyboard";
  }
  return s;
}
setInterval(() => {
  const s = readSticks();
  if (s) { sticks = s; if (window._ws && window._ws.readyState === 1) window._ws.send(JSON.stringify({type: "sticks", ...s})); }
  else { sticks = {x: 0, y: 0, z: 0.5, r: 0}; stickSource = "none"; }
  drawStick($("stick-left"), sticks.r, -(sticks.z - 0.5) * 2, "thr/yaw");
  drawStick($("stick-right"), sticks.y, -sticks.x, "pitch/roll");
}, 50);
function drawStick(c, x, y, label) {
  const g = c.getContext("2d"), w = c.width, h = c.height;
  g.clearRect(0, 0, w, h); g.strokeStyle = "#3a4250"; g.strokeRect(8, 8, w - 16, h - 16);
  g.beginPath(); g.moveTo(w / 2, 8); g.lineTo(w / 2, h - 8); g.moveTo(8, h / 2); g.lineTo(w - 8, h / 2); g.stroke();
  g.fillStyle = stickSource === "none" ? "#555" : "#4ea1ff";
  g.beginPath(); g.arc(w / 2 + x * (w / 2 - 12), h / 2 + y * (h / 2 - 12), 7, 0, 7); g.fill();
  g.fillStyle = "#8a94a3"; g.font = "10px sans-serif"; g.fillText(label, 10, h - 2);
}

// ------------------------------------------------------------------ buttons
document.querySelectorAll("[data-gcs]").forEach((b) => b.onclick = () => post(`/api/gcs/${b.dataset.gcs}`));
document.querySelectorAll("[data-mode]").forEach((b) => b.onclick = () => post("/api/gcs/mode", {mode: b.dataset.mode}));
$("btn-force-disarm").onclick = () => { if (confirm("Force disarm? The drone falls if airborne.")) post("/api/gcs/disarm", {force: true}); };
$("btn-takeoff").onclick = () => post("/api/gcs/takeoff", {alt: parseFloat($("tko-alt").value)});
$("btn-arm-takeoff").onclick = () => post("/api/gcs/arm_takeoff", {alt: parseFloat($("tko-alt").value)});
$("btn-profile").onclick = () => post("/api/gcs/profile");
$("btn-engage").onclick = () => autoCmd({op: "engage"});
$("btn-disengage").onclick = () => autoCmd({op: "disengage"});
$("btn-auto-start").onclick = () => { if (confirm("Let the bridge request offboard, ARM and take off by itself?")) autoCmd({op: "start"}); };
document.querySelectorAll("[data-beh]").forEach((b) => b.onclick = () => autoCmd({op: "set_behaviour", name: b.dataset.beh}));
$("btn-reset-map").onclick = () => autoCmd({op: "reset_map"});
$("btn-avoid").onclick = () => { const v = $("avoidance").value; if (v) autoCmd({op: "set_avoidance", id: v}); };
$("btn-refresh-mod").onclick = () => autoCmd({op: "refresh_modules"});
$("btn-clear-trail").onclick = () => { trail = []; };
document.querySelectorAll("[data-cam]").forEach((b) => b.onclick = () => post("/api/sim/camera", {mode: b.dataset.cam}));
$("btn-scene").onclick = () => {
  const seed = $("scene-seed").value;
  if (confirm(`Restart Isaac Sim + PX4 with scene ${seed || "(random)"}? The drone is reset.`))
    post("/api/scene", {seed: seed || null, split: $("scene-split").value}).then((r) => r && r.ok && (trail = []));
};
$("btn-scene-random").onclick = () => { if (confirm("Restart the simulator with a random scene?")) post("/api/scene", {seed: null, split: $("scene-split").value}).then(() => (trail = [])); };
$("btn-log").onclick = async () => { const r = await (await fetch(`/api/logs/${$("log-name").value}?n=80`)).json(); $("log").textContent = r.text || "(empty)"; };
$("btn-insp").onclick = async () => {
  const d = await (await fetch("/api/gcs/inspector")).json(), f = $("insp-filter").value.toUpperCase();
  $("inspector").textContent = Object.entries(d).filter(([k]) => !f || k.includes(f)).map(([k, v]) => `${k} ${JSON.stringify(v)}`).join("\n");
};
$("btn-restart-node").onclick = () => post(`/api/procs/${$("log-name").value}/restart`).then((r) => r && !r.ok && toast(r.error));
$("btn-shutdown").onclick = () => { if (confirm("Stop the whole demo (sim, PX4, nodes, this server)?")) post("/api/shutdown"); };
document.querySelectorAll(".tabs button").forEach((b) => b.onclick = () => {
  document.querySelectorAll(".tabs button, .tab").forEach((x) => x.classList.remove("active"));
  b.classList.add("active"); $(b.dataset.tab).classList.add("active");
  if (b.dataset.tab === "tab-progress") loadRuns();
});

// ------------------------------------------------------------------ render state
let lastModules = "";
function render() {
  const g = S.gcs, a = S.autonomy || {}, au = a.autonomy, ex = a.executive, lc = S.launcher;
  if (g) {
    pill($("h-link"), g.connected ? `PX4 link ok (${fmt(g.heartbeat_age, 1)} s)` : "PX4 link: none", g.connected ? "ok" : "bad");
    pill($("h-arm"), g.armed ? "ARMED" : "disarmed", g.armed ? "warn" : "");
    pill($("h-mode"), g.mode, g.mode === "Offboard" ? "auto" : "");
    pill($("h-land"), g.landed_state || "--");
    pill($("h-bat"), `bat ${fmt(g.battery_v, 1)} V ${g.battery_pct ?? "--"}%`, g.battery_pct !== null && g.battery_pct < 25 ? "bad" : "");
    pill($("h-gps"), `gps fix ${g.gps_fix ?? "-"} sats ${g.satellites ?? "-"}`);
    document.querySelectorAll("[data-mode]").forEach((b) => b.classList.toggle("active", b.dataset.mode === g.mode));
    const p = g.position_enu, v = g.velocity_enu;
    kv($("telemetry"), [
      ["mode / status", `${g.mode} / ${g.system_status}`],
      ["position (local ENU)", p ? `${fmt(p[0])}, ${fmt(p[1])}, ${fmt(p[2])} m` : "--"],
      ["velocity", v ? `${fmt(v[0])}, ${fmt(v[1])}, ${fmt(v[2])} m/s (|v|=${fmt(Math.hypot(v[0], v[1]))})` : "--"],
      ["roll / pitch", `${fmt(g.roll * 57.3, 1)}° / ${fmt(g.pitch * 57.3, 1)}°`],
      ["heading", `${fmt(g.heading_deg, 0)}°`],
      ["alt rel / AMSL", `${fmt(g.alt_rel)} / ${fmt(g.alt_amsl, 1)} m`],
      ["sticks", `x ${fmt(g.sticks.x)} y ${fmt(g.sticks.y)} z ${fmt(g.sticks.z)} r ${fmt(g.sticks.r)} (${stickSource})`],
    ]);
    $("statustext").innerHTML = g.status_text.slice().reverse().map((s) => `<div class="${s.severity}">${tstr(s.t)} [${s.severity}] ${esc(s.text)}</div>`).join("");
    $("gcsevents").innerHTML = [...g.events.map((e) => ({t: e.t, s: esc(e.text)})), ...g.acks.map((k) => ({t: k.t, s: `ack ${k.command}: <b>${k.result}</b>`}))]
      .sort((x, y) => y.t - x.t).map((e) => `<div>${tstr(e.t)} ${e.s}</div>`).join("");
    if (p && S.t - lastTrailT > 0.2) { const o = spawn(); trail.push([p[0] + o[0], p[1] + o[1]]); lastTrailT = S.t; if (trail.length > 3000) trail.shift(); }
  } else pill($("h-link"), "GCS link disabled (--no-gcs)", "warn");
  if (lc) {
    pill($("h-sim"), `sim: ${lc.state}` + (S.session ? ` · seed ${S.session.seed} (${S.session.split})` : ""), lc.state === "running" ? "ok" : "warn");
    kv($("procs"), Object.entries(lc.procs).map(([n, p]) => [n, `${p.running ? "running" : "exited " + p.returncode} · pid ${p.pid} · ${fmt(p.uptime, 0)} s`]));
  }
  if (S.session) $("scene-info").innerHTML = `current: seed <b>${S.session.seed}</b> split <b>${S.session.split}</b> · ${S.session.ready ? "ready" : "starting"} · PX4 local origin (scene frame) ${S.session.spawn ? S.session.spawn.map((x) => fmt(x)).join(", ") : "--"}`;
  // autonomy
  if (!a.available) { $("auto-avail").textContent = "Autonomy console unavailable (no ROS 2 in the web server)."; }
  else $("auto-avail").textContent = au ? "" : "No status from the autonomy node yet.";
  if (ex) {
    pill($("h-exec"), `autonomy: ${ex.mode}${ex.engaged ? " (engaged)" : ""}`, ex.mode === "mission" ? "auto" : (ex.mode === "standby" ? "ok" : ""));
    kv($("exec"), [["executive", `<b>${ex.mode}</b> · PX4 nav ${ex.nav_state}`], ["streaming setpoints", ex.streaming ? "yes" : "no"],
      ["estimate / setpoint age", `${fmt(ex.estimate_age, 2)} / ${fmt(ex.setpoint_age, 2)} s`]]);
  } else { pill($("h-exec"), "autonomy: --"); kv($("exec"), [["executive", "no status"]]); }
  if (au) {
    document.querySelectorAll("[data-beh]").forEach((b) => b.classList.toggle("active", b.dataset.beh === au.behaviour));
    $("avoid-state").innerHTML = `active: <b>${esc(au.avoidance)}</b>` + (au.avoidance_path ? `<br><span class="muted">${esc(au.avoidance_path)}</span>` : "") +
      (au.loading ? `<br>loading <b>${esc(au.loading)}</b> ...` : "") + (au.avoidance_error ? `<br><span style="color:#ff7b72">${esc(au.avoidance_error)}</span>` : "");
    kv($("autostatus"), [["behaviour", au.behaviour + (au.candidate_kind ? ` (${au.candidate_kind})` : "")],
      ["v_cmd", au.v_cmd ? au.v_cmd.map((x) => fmt(x)).join(", ") : "--"], ["policy action", au.action ? au.action.map((x) => fmt(x)).join(", ") : "--"],
      ["known area", `${fmt(au.known_area_m2, 0)} m²`], ["candidates / plan", `${au.n_candidates} / ${fmt(au.plan_ms, 0)} ms`],
      ["step / depth msgs", `${fmt(au.step_ms, 1)} ms / ${au.n_depth}`]]);
    $("autoevents").innerHTML = (au.events || []).slice().reverse().map((e) => `<div>${tstr(e.t)} ${esc(e.text)}</div>`).join("") +
      (ex ? (ex.events || []).slice().reverse().map((e) => `<div class="muted">[exec] ${esc(e.text)}</div>`).join("") : "");
    const mk = JSON.stringify(au.modules || []);
    if (mk !== lastModules) {
      lastModules = mk; const sel = $("avoidance"), keep = sel.value;
      sel.innerHTML = (au.modules || []).map((m) => `<option value="${esc(m.id)}">${esc(m.kind === "policy" && m.run ? `[${m.run_state}] ${m.label}` : m.label)}</option>`).join("");
      if (keep) sel.value = keep;
    }
    [...$("avoidance").options].forEach((o) => o.style.fontWeight = o.value === au.avoidance ? "700" : "400");
  }
  if (a.map_version !== undefined && a.map_version !== wmVersion) fetchWorldModel(a.map_version);
  const key = S.session ? `${S.session.session}:${S.session.ready}` : "";
  if (key && key !== sceneKey) { sceneKey = key; fetch("/api/scene").then((r) => r.json()).then((d) => { scene = d; trail = []; }); }
  drawMap();
}

async function fetchWorldModel(v) {
  wmVersion = v;
  const r = await (await fetch("/api/autonomy/map")).json();
  if (!r.map) return;
  wm = r.map; const raw = atob(wm.data), W = wm.width, H = wm.height;
  const c = document.createElement("canvas"); c.width = W; c.height = H;
  const g = c.getContext("2d"), img = g.createImageData(W, H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const v8 = raw.charCodeAt(y * W + x), val = v8 > 127 ? v8 - 256 : v8, i = ((H - 1 - y) * W + x) * 4;   // flip y (canvas y down)
    if (val >= 50) { img.data.set([255, 90, 70, 200], i); } else if (val === 0) { img.data.set([80, 200, 120, 55], i); } else img.data.set([0, 0, 0, 0], i);
  }
  g.putImageData(img, 0, 0); wmImg = c;
}

// ------------------------------------------------------------------ map
const mapEl = $("map");
let view = null;
function computeView() {
  const W = mapEl.clientWidth, H = mapEl.clientHeight;
  if (mapEl.width !== W) mapEl.width = W; if (mapEl.height !== H) mapEl.height = H;
  let x0 = -10, y0 = -10, x1 = 10, y1 = 10;
  if (scene && scene.extent) [x0, y0, x1, y1] = scene.extent;
  const m = 1.0, s = Math.min(W / (x1 - x0 + 2 * m), H / (y1 - y0 + 2 * m));
  const ox = (W - s * (x1 - x0)) / 2 - s * x0, oy = (H + s * (y1 - y0)) / 2 + s * y0;
  view = {s, ox, oy, W, H};
}
const X = (x) => view.ox + view.s * x, Y = (y) => view.oy - view.s * y;
function drawMap() {
  computeView();
  const g = mapEl.getContext("2d");
  g.clearRect(0, 0, view.W, view.H);
  const o = spawn();
  if (scene && scene.extent && $("lay-scene").checked) {
    const [x0, y0, x1, y1] = scene.extent;
    g.fillStyle = "#1b1f26"; g.fillRect(X(x0), Y(y1), view.s * (x1 - x0), view.s * (y1 - y0));
    for (const f of scene.furniture) {
      const low = f.z1 < 0.95; g.fillStyle = low ? "rgba(120,140,170,0.35)" : "rgba(150,160,190,0.75)";
      g.fillRect(X(f.x0), Y(f.y1), view.s * (f.x1 - f.x0), view.s * (f.y1 - f.y0));
    }
    g.fillStyle = "#59606c";
    for (const w of scene.walls) g.fillRect(X(w.x0), Y(w.y1), Math.max(1, view.s * (w.x1 - w.x0)), Math.max(1, view.s * (w.y1 - w.y0)));
    if ($("lay-bears").checked) for (const b of scene.objects) { g.fillStyle = "#e3a14f"; g.beginPath(); g.arc(X(b.position[0]), Y(b.position[1]), 4, 0, 7); g.fill(); }
  }
  // grid 1 m
  g.strokeStyle = "rgba(255,255,255,0.04)"; g.beginPath();
  for (let x = -40; x <= 60; x++) { g.moveTo(X(x), 0); g.lineTo(X(x), view.H); } for (let y = -40; y <= 60; y++) { g.moveTo(0, Y(y)); g.lineTo(view.W, Y(y)); } g.stroke();
  if (wm && wmImg && $("lay-wm").checked) {
    g.imageSmoothingEnabled = false;
    const x0 = wm.origin[0] + o[0], y0 = wm.origin[1] + o[1], w = wm.width * wm.resolution, h = wm.height * wm.resolution;
    g.drawImage(wmImg, X(x0), Y(y0 + h), view.s * w, view.s * h);
  }
  // trail
  g.strokeStyle = "rgba(78,161,255,0.6)"; g.lineWidth = 1.5; g.beginPath();
  trail.forEach((p, i) => (i ? g.lineTo(X(p[0]), Y(p[1])) : g.moveTo(X(p[0]), Y(p[1])))); g.stroke(); g.lineWidth = 1;
  // autonomy overlays (local frame -> scene frame)
  const au = S && S.autonomy && S.autonomy.autonomy;
  if (au) {
    const L = (p) => [p[0] + o[0], p[1] + o[1]];
    if (au.path && au.path.length > 1) { g.strokeStyle = "#b583ff"; g.setLineDash([5, 4]); g.beginPath(); au.path.forEach((p, i) => { const q = L(p); i ? g.lineTo(X(q[0]), Y(q[1])) : g.moveTo(X(q[0]), Y(q[1])); }); g.stroke(); g.setLineDash([]); }
    if (au.subgoal) { const q = L(au.subgoal); g.fillStyle = "#7ee0ff"; g.beginPath(); g.arc(X(q[0]), Y(q[1]), 4, 0, 7); g.fill(); }
    if (au.goal) { const q = L(au.goal); g.strokeStyle = "#ff5ce1"; g.lineWidth = 2; g.beginPath(); g.moveTo(X(q[0]) - 6, Y(q[1]) - 6); g.lineTo(X(q[0]) + 6, Y(q[1]) + 6); g.moveTo(X(q[0]) + 6, Y(q[1]) - 6); g.lineTo(X(q[0]) - 6, Y(q[1]) + 6); g.stroke(); g.lineWidth = 1; }
    if (au.behaviour === "hold" && au.hold_point) { const q = L(au.hold_point); g.strokeStyle = "#7ee0ff"; g.strokeRect(X(q[0]) - 5, Y(q[1]) - 5, 10, 10); }
  }
  // ground truth
  if (S && S.gt && $("lay-gt").checked) { g.strokeStyle = "#fff"; g.beginPath(); g.arc(X(S.gt.p[0]), Y(S.gt.p[1]), 9, 0, 7); g.stroke(); }
  // PX4 estimate
  const gc = S && S.gcs;
  if (gc && gc.position_enu) {
    const x = gc.position_enu[0] + o[0], y = gc.position_enu[1] + o[1], yaw = gc.yaw_enu, r = 11;
    g.fillStyle = gc.mode === "Offboard" ? "#b583ff" : "#4ea1ff"; g.beginPath();
    g.moveTo(X(x) + r * Math.cos(yaw), Y(y) - r * Math.sin(yaw));
    g.lineTo(X(x) + r * Math.cos(yaw + 2.5), Y(y) - r * Math.sin(yaw + 2.5));
    g.lineTo(X(x) + r * Math.cos(yaw - 2.5), Y(y) - r * Math.sin(yaw - 2.5)); g.closePath(); g.fill();
    $("map-info").textContent = `scene frame · drone at ${fmt(x, 1)}, ${fmt(y, 1)} · alt ${fmt(gc.position_enu[2])} m`;
  }
}
mapEl.addEventListener("click", (e) => {
  if (!view || $("click-mode").value !== "goto") return;
  const rect = mapEl.getBoundingClientRect(), px = e.clientX - rect.left, py = e.clientY - rect.top;
  const x = (px - view.ox) / view.s, y = (view.oy - py) / view.s, o = spawn();
  autoCmd({op: "goto", x: x - o[0], y: y - o[1]});
});

// ------------------------------------------------------------------ training progress
async function loadRuns() {
  const runs = await (await fetch("/api/runs")).json();
  $("runs").innerHTML = "<tr><th>task</th><th>run</th><th>state</th><th>iter</th><th>stage</th><th>best</th><th>ckpt</th><th>exports</th><th>updated</th></tr>" +
    (runs.length ? runs.map((r) => `<tr data-task="${esc(r.task)}" data-id="${esc(r.id)}"><td>${esc(r.task)}</td><td>${esc(r.name)}<br><span class="muted">${esc(r.id)}</span></td>
      <td class="state-${r.state}">${r.state}</td><td>${r.iteration ?? ""}</td><td>${esc(r.stage ?? "")}</td>
      <td>${r.best && r.best.metric ? `${esc(r.best.metric)}=${fmt(r.best.value, 3)}` : ""}</td><td>${r.n_checkpoints}</td><td>${r.exports.length}</td>
      <td>${r.updated ? esc(String(r.updated).slice(0, 19)) : ""}</td></tr>`).join("") : `<tr><td colspan="9" class="muted">no runs yet</td></tr>`);
  document.querySelectorAll("#runs tr[data-id]").forEach((tr) => tr.onclick = () => loadRun(tr.dataset.task, tr.dataset.id));
  const rep = await (await fetch("/api/reports")).json();
  $("reports").innerHTML = !rep.length ? "" : "<h3>Other reports (tier2 / baselines / eval)</h3>" + rep.map((r) => `<details><summary>${esc(r.file)}</summary><pre>${esc(JSON.stringify(r.content, null, 1))}</pre></details>`).join("");
}
let chartRun = null;
async function loadRun(task, id) {
  const d = await (await fetch(`/api/runs/${encodeURIComponent(task)}/${encodeURIComponent(id)}`)).json();
  chartRun = d;
  const pref = d.metric_keys.filter((k) => /success|collision|reward|return/i.test(k)).slice(0, 3);
  $("run-detail").innerHTML = `<h3>${esc(d.name)} <small>${esc(d.task)}/${esc(d.id)} · ${d.n_rows} rows · state ${esc(d.status.state || "?")}</small></h3>
    <div class="chips small">${d.metric_keys.map((k) => `<label><input type="checkbox" value="${esc(k)}" ${pref.includes(k) ? "checked" : ""}> ${esc(k)}</label>`).join("")}</div>
    <canvas class="chart" id="chart"></canvas>
    <div class="row">${d.exports.map((p) => `<button data-use="policy:${esc(p)}">use ${esc(p.split("/").pop())} as avoidance</button>`).join("")}
      <button data-use="policy:${esc(d.id)}:best">use best of this run</button><button data-use="policy:${esc(d.id)}:latest">follow latest of this run</button></div>
    <details><summary>stages (${d.stages.length})</summary><pre>${esc(JSON.stringify(d.stages, null, 1))}</pre></details>
    <details><summary>checkpoints (${d.checkpoints.length})</summary><pre>${esc(d.checkpoints.map((c) => c.file).join("\n"))}</pre></details>
    ${d.reports.map((r) => `<details><summary>report ${esc(r.file)}</summary><pre>${esc(JSON.stringify(r.content, null, 1))}</pre></details>`).join("")}
    <details><summary>status / meta</summary><pre>${esc(JSON.stringify({status: d.status, meta: d.meta}, null, 1))}</pre></details>`;
  document.querySelectorAll(".chips input").forEach((c) => c.onchange = drawChart);
  document.querySelectorAll("[data-use]").forEach((b) => b.onclick = () => autoCmd({op: "set_avoidance", id: b.dataset.use}));
  drawChart();
}
function drawChart() {
  const c = $("chart"); if (!c || !chartRun) return;
  c.width = c.clientWidth; c.height = c.clientHeight;
  const g = c.getContext("2d"), keysSel = [...document.querySelectorAll(".chips input:checked")].map((x) => x.value);
  const cols = ["#4ea1ff", "#3fb950", "#f85149", "#d29922", "#b583ff", "#7ee0ff", "#ff9bce"];
  g.clearRect(0, 0, c.width, c.height);
  const pad = 36; let sx = [Infinity, -Infinity];
  keysSel.forEach((k) => chartRun.series[k].forEach(([s]) => { sx[0] = Math.min(sx[0], s); sx[1] = Math.max(sx[1], s); }));
  if (!isFinite(sx[0])) return; if (sx[1] === sx[0]) sx[1] += 1;
  keysSel.forEach((k, i) => {
    const pts = chartRun.series[k]; let lo = Math.min(...pts.map((p) => p[1])), hi = Math.max(...pts.map((p) => p[1])); if (hi === lo) { hi += 1; lo -= 1; }
    g.strokeStyle = cols[i % cols.length]; g.beginPath();
    pts.forEach(([s, v], j) => { const x = pad + (c.width - 2 * pad) * (s - sx[0]) / (sx[1] - sx[0]), y = c.height - pad - (c.height - 2 * pad) * (v - lo) / (hi - lo); j ? g.lineTo(x, y) : g.moveTo(x, y); });
    g.stroke(); g.fillStyle = cols[i % cols.length]; g.font = "11px sans-serif";
    g.fillText(`${k}  [${fmt(lo, 3)} .. ${fmt(hi, 3)}]  last ${fmt(pts[pts.length - 1][1], 3)}`, pad, 14 + 13 * i);
  });
  g.fillStyle = "#8a94a3"; g.fillText(`step ${sx[0]} .. ${sx[1]} (each curve scaled to its own range)`, pad, c.height - 8);
}
window.addEventListener("resize", () => { drawMap(); drawChart(); });
setInterval(() => { if ($("tab-progress").classList.contains("active")) loadRuns(); }, 30000);
