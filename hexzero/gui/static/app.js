/* HexAlphaZero GUI application. */
(() => {
"use strict";

const { moveName, boardFromMoves } = window.hexUtil;
const { lineChart, barChart, fmt } = window.charts;
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = v => (v === null || v === undefined) ? "-" : (100 * v).toFixed(1) + "%";
const elo = v => (v === null || v === undefined || !isFinite(v)) ? "-" : (v >= 0 ? "+" : "") + Math.round(v);
const simsLabel = (spec, sims) => spec === "random" ? "" : ` (${sims} sims)`;
const sleep = ms => new Promise(r => setTimeout(r, ms));

// ------------------------------------------------------------------ API
async function request(method, url, body) {
  const res = await fetch(url, {
    method, headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  let data = null;
  try { data = await res.json(); } catch { /* empty */ }
  if (!res.ok) {
    let detail = data && data.detail;
    if (Array.isArray(detail)) detail = detail.map(d => `${(d.loc || []).slice(1).join(".")}: ${d.msg}`).join("; ");
    throw new Error(detail || `${res.status} ${res.statusText}`);
  }
  return data;
}
const api = {
  get: url => request("GET", url), post: (url, body) => request("POST", url, body || {}),
  put: (url, body) => request("PUT", url, body || {}), del: url => request("DELETE", url),
};

function toast(msg, isError = false) {
  const t = $("toast");
  t.textContent = msg;
  t.className = "show" + (isError ? " error" : "");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => { t.className = ""; }, isError ? 6000 : 3000);
}

function setMsg(id, text, kind = "") { const el = $(id); el.textContent = text; el.className = "msg " + kind; }

function timeAgo(ts) {
  if (!ts) return "-";
  const s = Date.now() / 1000 - ts;
  if (s < 60) return `${Math.round(s)}s ago`;
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${(s / 3600).toFixed(1)} h ago`;
  return new Date(ts * 1000).toLocaleString();
}
function duration(sec) {
  if (!isFinite(sec) || sec <= 0) return "-";
  if (sec < 90) return `${Math.round(sec)} s`;
  if (sec < 5400) return `${Math.round(sec / 60)} min`;
  return `${(sec / 3600).toFixed(1)} h`;
}
function stat(k, v) { return `<div class="stat"><div class="k">${esc(k)}</div><div class="v">${v}</div></div>`; }

// ------------------------------------------------------------------ shared data
const store = { checkpoints: [], runs: [], templates: [], devices: ["cpu"] };
const hours = h => !isFinite(h) ? "-" : h < 1 / 60 ? "< 1 min" : h < 1 ? `${Math.round(h * 60)} min`
  : h < 48 ? `${h.toFixed(1)} h` : `${(h / 24).toFixed(1)} days`;
const approx = h => (isFinite(h) && h >= 1 / 60 ? "~" : "") + hours(h);

async function refreshCheckpoints() {
  try { store.checkpoints = await api.get("/api/checkpoints"); } catch (e) { return; }
  for (const sel of document.querySelectorAll(".player-select, .net-select")) {
    const prev = sel.value;
    const opts = store.checkpoints.filter(c => !c.error).map(c =>
      `<option value="${esc(c.path)}" data-size="${c.board_size}">${esc(c.label)} (${c.board_size}x${c.board_size}, it ${c.iteration ?? "?"})</option>`);
    if (sel.classList.contains("player-select") || sel.dataset.rollout !== undefined) {
      opts.push('<option value="rollout">MCTS with random rollouts</option>');
    }
    if (sel.classList.contains("player-select")) opts.push('<option value="random">Random mover</option>');
    sel.innerHTML = opts.join("");
    if ([...sel.options].some(o => o.value === prev)) sel.value = prev;
  }
}

function checkpointSize(path) {
  const c = store.checkpoints.find(c => c.path === path);
  return c ? c.board_size : null;
}

const clampSize = v => Math.max(3, Math.min(19, Math.round(+v) || 7));

/** Make a player select usable on a `size` board: keep its network if it was trained on that size,
 *  otherwise switch to the best network of that size, or to the rollout MCTS if there is none
 *  (and the select offers it). Returns a note for the user when it had to switch, else null. */
function fitAgent(sel, size) {
  const cur = checkpointSize(sel.value);
  if (!cur || cur === size) return null;
  const nets = store.checkpoints.filter(c => !c.error && c.board_size === size);
  const pick = nets.find(c => c.name === "best") || nets[0];
  if (pick) sel.value = pick.path;
  else if ([...sel.options].some(o => o.value === "rollout")) sel.value = "rollout";
  else return null;
  const label = sel.options[sel.selectedIndex].textContent;
  return pick ? `switched to ${label}, trained on ${size}x${size}`
    : `no network was trained on ${size}x${size}: using ${label}`;
}

const sentence = notes => notes.length ? notes.join("; ").replace(/^./, c => c.toUpperCase()) + "." : "";

function runState(r) {
  let s = r.status.state;
  if (s === "unknown") s = (r.iterations && r.completed >= r.iterations) ? "finished" : "idle";
  return s;
}

// ------------------------------------------------------------------ router
const views = {};
let currentView = null;
function route() {
  const name = (location.hash || "#overview").slice(1).split("?")[0];
  const view = views[name] ? name : "overview";
  if (currentView && views[currentView].leave) views[currentView].leave();
  document.querySelectorAll(".view").forEach(v => v.classList.toggle("active", v.id === "view-" + view));
  document.querySelectorAll("#sidebar a").forEach(a => a.classList.toggle("active", a.dataset.view === view));
  currentView = view;
  if (views[view].enter) views[view].enter(new URLSearchParams((location.hash.split("?")[1]) || ""));
}

class Poller {
  constructor(fn, ms) { this.fn = fn; this.ms = ms; this.timer = null; this.busy = false; }
  start() { this.stop(); const tick = async () => { if (!this.busy) { this.busy = true; try { await this.fn(); } finally { this.busy = false; } } }; tick(); this.timer = setInterval(tick, this.ms); }
  stop() { if (this.timer) clearInterval(this.timer); this.timer = null; }
}

// =================================================================== OVERVIEW
views.overview = (() => {
  const poll = new Poller(async () => {
    try {
      const [runs, jobs] = await Promise.all([api.get("/api/runs"), api.get("/api/jobs")]);
      store.runs = runs;
      $("ov-runs").innerHTML = runs.length ? runs.map(r => {
        const s = runState(r), ev = r.last_eval || {};
        const prog = r.iterations ? Math.min(1, r.completed / r.iterations) : 0;
        return `<div class="item" data-run="${esc(r.name)}"><div style="flex:1">
          <div class="row spread"><span class="title">${esc(r.name)}</span><span class="pill ${s}">${s}${r.status.phase ? " - " + esc(r.status.phase) : ""}</span></div>
          <div class="sub">${r.board_size}x${r.board_size} - iteration ${r.completed}/${r.iterations}${r.last["train/loss"] !== null && r.last["train/loss"] !== undefined ? " - loss " + fmt(r.last["train/loss"]) : ""}
          ${ev["eval/vs_rollout_score"] !== undefined ? " - vs rollout " + pct(ev["eval/vs_rollout_score"]) : ""} - updated ${timeAgo(r.status.updated || r.modified)}</div>
          <div class="progress" style="margin:6px 0 0"><div style="width:${100 * prog}%"></div></div></div></div>`;
      }).join("") : '<div class="empty">No runs yet. New here? <a href="#templates?wizard">Create a template with the wizard</a>, then start it on the Training page.</div>';
      $("ov-runs").querySelectorAll(".item").forEach(el => el.onclick = () => { location.hash = "#training?run=" + encodeURIComponent(el.dataset.run); });
      $("ov-jobs").innerHTML = jobs.length ? jobs.slice(0, 8).map(jobSummaryHtml).join("") : '<div class="empty">No matches or tournaments yet.</div>';
      $("ov-jobs").querySelectorAll(".item").forEach(el => el.onclick = () => { location.hash = "#arena"; });
    } catch (e) { /* server restarting */ }
  }, 4000);
  return {
    enter() {
      poll.start();
      refreshCheckpoints().then(() => {
        const rows = store.checkpoints.map(c => `<tr><td>${esc(c.label)}</td><td class="num">${c.board_size ?? "-"}</td><td class="num">${c.iteration ?? "-"}</td>
          <td>${c.model ? `${c.model.blocks} x ${c.model.channels}` : "-"}</td><td>${timeAgo(c.modified)}</td>
          <td><button class="small" data-play="${esc(c.path)}">Play</button></td></tr>`).join("");
        $("ov-ckpts").innerHTML = store.checkpoints.length
          ? `<table><tr><th>Network</th><th class="num">Board</th><th class="num">Iteration</th><th>Blocks x channels</th><th>Saved</th><th></th></tr>${rows}</table>`
          : '<div class="empty">No checkpoints yet.</div>';
        $("ov-ckpts").querySelectorAll("button[data-play]").forEach(b => b.onclick = () => { location.hash = "#play?agent=" + encodeURIComponent(b.dataset.play); });
      });
    },
    leave() { poll.stop(); },
  };
})();

function jobSummaryHtml(j) {
  const r = j.result || {};
  let sub = "";
  if (j.kind === "match") {
    sub = `${esc(j.params.label_a)} vs ${esc(j.params.label_b)}: ${r.wins ?? 0}-${r.losses ?? 0}` +
      (r.games ? ` (score ${pct(r.score)}, Elo ${elo(r.elo)})` : "");
  } else {
    sub = (r.ratings || []).slice(0, 3).map(x => `${esc(x.player)} ${x.elo >= 0 ? "+" : ""}${Math.round(x.elo)}`).join(", ") || esc(j.message);
  }
  return `<div class="item"><div style="flex:1"><div class="row spread"><span class="title">${j.kind}</span>
    <span class="pill ${j.state === "running" ? "running" : j.state === "error" ? "error" : j.state === "stopped" ? "stopped" : "finished"}">${j.state} ${j.state === "running" ? Math.round(100 * j.progress) + "%" : ""}</span></div>
    <div class="sub">${sub}${j.state === "error" ? " - " + esc(j.message) : ""}</div></div></div>`;
}

// =================================================================== TEMPLATES
views.templates = (() => {
  let schema = null, list = [], selected = null, mode = "detail", learning = null, liveTimer = null, liveToken = 0;
  let editor = null;  // { name, isNew, values, original, description, adaptive, tab, showAll, text }
  let wiz = null;     // { step, answers, result }
  const getv = (obj, key) => key.split(".").reduce((o, k) => (o == null ? undefined : o[k]), obj);
  const setv = (obj, key, v) => { const p = key.split("."); let o = obj; for (const k of p.slice(0, -1)) o = o[k]; o[p[p.length - 1]] = v; };
  const clone = o => JSON.parse(JSON.stringify(o));
  const show = v => typeof v === "number" ? (Number.isInteger(v) ? v.toLocaleString() : String(+v.toPrecision(4))) : esc(String(v));
  const fixText = fix => Object.entries(fix || {}).map(([k, v]) => `${k} = ${show(v)}`).join(", ");
  const SIZE_TEXT = {
    5: "Learned in minutes; good to see AlphaZero work end to end.",
    7: "Recommended start. Strong play within an hour or two on a modern CPU or Mac.",
    9: "Much deeper game. Needs a GPU or a long time on a CPU (many hours).",
    11: "Classic tournament size. GPU and a day or more.",
    13: "Very demanding: a strong GPU and several days.",
  };

  async function loadSchema() { if (!schema) schema = await api.get("/api/templates/schema"); }
  const current = () => list.find(t => t.name === selected);
  function uniqueName(base) {
    const clean = String(base).replace(/[^A-Za-z0-9_-]/g, "-").replace(/^[-_]+/, "").slice(0, 34) || "template";
    let name = clean, i = 2;
    while (list.some(t => t.name === name)) name = `${clean}-${i++}`;
    return name;
  }

  // ------------------------------------------------------------ list + learning panel
  async function refresh() {
    let d;
    try { d = await api.get("/api/templates"); } catch (e) { $("tp-list").innerHTML = `<div class="empty">${esc(e.message)}</div>`; return; }
    list = d.templates; store.templates = list;
    if (d.adapted_now && d.adapted_now.length) toast(`${d.adapted_now.length} template setting(s) adapted from what was learned (see the change history)`);
    if (!selected || !list.some(t => t.name === selected)) selected = (list.find(t => t.name === "hex7") || list[0] || {}).name;
    renderList();
    if (mode === "detail") renderDetail();
  }

  function pills(t) {
    const p = [];
    if (t.base) p.push('<span class="pill base" title="ships with HexAlphaZero; read-only">base</span>');
    if (t.legacy) p.push('<span class="pill" title="stored in the old configs/ folder; copy it to edit">old folder</span>');
    if (t.adaptive) p.push('<span class="pill adaptive" title="the software may apply certain findings to this template">adaptive</span>');
    if (t.in_use_by && t.in_use_by.length) p.push(`<span class="pill inuse" title="used by ${esc(t.in_use_by.join(", "))}">in use</span>`);
    const warn = (t.checks || []).filter(c => c.severity === "warning").length;
    if (warn) p.push(`<span class="pill warning">${warn} warning${warn > 1 ? "s" : ""}</span>`);
    if (t.error) p.push('<span class="pill error">error</span>');
    return `<span class="pills">${p.join("")}</span>`;
  }

  function renderList() {
    $("tp-list").innerHTML = list.map(t => {
      const v = t.values;
      const sub = t.error ? `<span class="msg error">${esc(t.error)}</span>`
        : `${v.game.board_size}x${v.game.board_size} - net ${v.model.blocks}x${v.model.channels} - ${v.mcts.num_simulations} sims - ${v.train.iterations} iterations - ${approx(t.estimate.total_hours)}`;
      return `<div class="item ${t.name === selected && mode === "detail" ? "selected" : ""}" data-name="${esc(t.name)}"><div style="flex:1;min-width:0">
        <div class="row spread"><span class="title">${esc(t.name)}</span>${pills(t)}</div><div class="sub">${sub}</div></div></div>`;
    }).join("") || '<div class="empty">No templates yet.</div>';
    $("tp-list").querySelectorAll(".item").forEach(el => el.onclick = () => {
      if (mode !== "detail" && !confirm("Discard the unsaved template?")) return;
      selected = el.dataset.name; mode = "detail"; renderList(); renderDetail();
    });
  }

  async function refreshLearning() {
    try { learning = await api.get("/api/learning"); } catch (e) { $("tp-learn-summary").textContent = e.message; return; }
    const sp = learning.speed, measured = [];
    if (sp.selfplay.source === "measured") measured.push(`self-play with worker processes (${sp.selfplay.samples} run(s))`);
    for (const [dev, m] of Object.entries(sp.inprocess)) measured.push(`in-process self-play on ${esc(dev)} (${m.samples} iterations)`);
    for (const [dev, m] of Object.entries(sp.train)) if (m.samples) measured.push(`training steps on ${esc(dev)} (${m.samples} iterations)`);
    if (sp.eval_cost.samples) measured.push(`evaluation cost (${sp.eval_cost.samples} run(s))`);
    const sizes = Object.keys(sp.length_ratio.by_size);
    if (sizes.length) measured.push(`game length on ${sizes.map(n => n + "x" + n).join(", ")}`);
    $("tp-learn-summary").innerHTML = `Learned from <b>${learning.runs_analysed}</b> run(s) with <b>${learning.iterations_analysed.toLocaleString()}</b> iterations
      (this computer: ${esc(learning.machine)}). ${measured.length ? "Measured here: " + measured.join(", ") + "." : "Nothing measured yet: estimates use defaults from a reference machine."}`;
    $("tp-auto").checked = !!learning.settings.auto_adapt;
    $("tp-insights").innerHTML = learning.insights.length ? learning.insights.map(i => `<div class="insight">
        <span class="pill ${i.confidence}">${i.confidence}</span><div class="title">${esc(i.title)}</div><div class="detail">${esc(i.detail)}</div></div>`).join("")
      : '<div class="empty">No findings yet. Every finished iteration adds evidence: train a few runs and the software starts to learn.</div>';
    const changes = learning.changes || [];
    $("tp-changes").innerHTML = changes.length ? changes.map(c => `<div class="insight">
        <div class="row spread"><span><b>${esc(c.template)}</b> <span class="muted small-text">${new Date(c.time * 1000).toLocaleString()} - ${esc(c.source)}</span></span>
        ${c.reverted ? '<span class="pill">reverted</span>' : `<button class="small" data-revert="${esc(c.id)}">Revert</button>`}</div>
        <div class="detail">${Object.keys(c.after).map(k => `<code>${esc(k)}</code> ${show(c.before[k])} &rarr; ${show(c.after[k])}`).join(", ")}${c.reason ? " - " + esc(c.reason) : ""}</div></div>`).join("")
      : '<div class="empty">No changes yet.</div>';
    $("tp-changes").querySelectorAll("button[data-revert]").forEach(b => b.onclick = async () => {
      try { const r = await api.post(`/api/learning/revert/${encodeURIComponent(b.dataset.revert)}`); toast(Object.keys(r.restored).length ? "Change reverted" : "Marked as reverted (the values had been changed since)"); }
      catch (e) { return toast(e.message, true); }
      await refresh(); refreshLearning();
    });
    if (learning.adapted_now && learning.adapted_now.length) refresh();
  }

  // ------------------------------------------------------------ estimate + checks blocks
  function estimateHtml(e) {
    if (!e) return "";
    const parts = [["self-play", e.selfplay_s, "var(--o)"], ["training", e.train_s, "var(--x)"],
      ["evaluation", e.eval_amortised_s, "var(--warn)"], ["overhead", e.overhead_s, "var(--muted)"]];
    const total = parts.reduce((a, p) => a + p[1], 0) || 1;
    return `<div class="stats">
        ${stat("Per iteration", duration(e.iteration_s))}${stat("Total", approx(e.total_hours))}
        ${stat("Likely range", `${hours(e.range_hours[0])} - ${hours(e.range_hours[1])}`)}${stat("Basis", esc(e.confidence))}
        ${stat("Samples / iteration", Math.round(e.samples_per_iteration).toLocaleString())}${stat("Training steps", e.steps_per_iteration.toLocaleString())}
        ${stat("Self-play", e.workers ? `${e.workers} CPU workers` : `in-process (${esc(e.device)})`)}${stat("Training device", esc(e.device))}
      </div>
      <div class="bar-split">${parts.map(p => `<div style="width:${100 * p[1] / total}%;background:${p[2]}" title="${p[0]}: ${duration(p[1])}"></div>`).join("")}</div>
      <div class="legend-row">${parts.map(p => `<span><i style="background:${p[2]}"></i>${p[0]} ${duration(p[1])}</span>`).join("")}</div>
      ${e.notes.map(n => `<p class="muted small-text">${esc(n)}</p>`).join("")}`;
  }

  function checksHtml(checks, canApply) {
    if (!checks || !checks.length) return '<div class="empty">No problems found.</div>';
    return checks.map((c, i) => `<div class="check-item"><span class="pill ${c.severity}">${c.severity === "learned" ? "learned (" + esc(c.source) + ")" : c.severity}</span>
      <div class="text">${esc(c.message)}${c.fix ? `<div class="fix">suggested: ${esc(fixText(c.fix))}</div>` : ""}</div>
      ${c.fix && canApply ? `<button class="small" data-fix="${i}">Apply</button>` : ""}</div>`).join("");
  }

  // ------------------------------------------------------------ detail
  function renderDetail() {
    const t = current();
    if (!t) { $("tp-main").innerHTML = '<div class="card"><div class="empty">Select a template or create a new one.</div></div>'; return; }
    const inUse = t.in_use_by && t.in_use_by.length;
    const delTitle = t.base ? "base templates cannot be deleted" : inUse ? `in use by ${t.in_use_by.join(", ")}` : "delete this template";
    let html = `<div class="card"><div class="row spread"><div><h1 style="font-size:20px">${esc(t.name)}</h1>${pills(t)}</div>
      <div class="row">${t.error ? "" : '<button class="primary" id="td-train">Train with this template</button>'}
        ${!t.read_only && !t.error ? '<button id="td-edit">Edit</button>' : ""}${t.error ? "" : '<button id="td-copy">Copy</button>'}
        <button class="danger" id="td-delete" ${t.deletable ? "" : "disabled"} title="${esc(delTitle)}">Delete</button></div></div>
      <div class="row" id="td-copy-row" hidden style="margin-top:10px"><input id="td-copy-name" style="max-width:260px" placeholder="name of the copy">
        <button class="primary" id="td-copy-ok">Create copy</button><button id="td-copy-cancel">Cancel</button></div>
      <p>${esc(t.description || "")}</p>
      ${t.read_only ? `<p class="muted small-text">${t.base ? "Base template: read-only so it stays a reliable reference. Copy it to change values." : "In the old configs/ folder: copy it to edit it."}</p>` : ""}
      ${inUse ? `<p class="muted small-text">Used by the running run(s) ${esc(t.in_use_by.join(", "))}: it cannot be deleted or adapted until they end. Changes do not affect a running run.</p>` : ""}
      ${t.copied_from ? `<p class="muted small-text">Copied from ${esc(t.copied_from)}${t.created ? " on " + esc(t.created) : ""}.</p>` : ""}
      ${t.error ? `<p class="msg error">${esc(t.error)}</p>` : ""}</div>`;
    if (!t.error) {
      html += `<div class="card"><h2>Estimated time on this computer</h2>${estimateHtml(t.estimate)}</div>
        <div class="card"><h2>Checks and suggestions</h2><div id="td-checks">${checksHtml(t.checks, !t.read_only && !inUse)}</div>
        ${t.read_only && t.checks.some(c => c.fix) ? '<p class="muted small-text">Copy the template to apply suggestions.</p>' : ""}</div>
        <div class="card"><h2>Settings</h2>${settingsHtml(t.values)}</div>`;
      if (t.adaptations && t.adaptations.length) {
        html += `<div class="card"><h2>Changes to this template</h2>${t.adaptations.slice().reverse().map(c => `<div class="small-text" style="margin-bottom:6px">
          ${new Date(c.time * 1000).toLocaleString()} - ${esc(c.source)}${c.reverted ? " (reverted)" : ""}: ${Object.keys(c.after).map(k => `<code>${esc(k)}</code> ${show(c.before[k])} &rarr; ${show(c.after[k])}`).join(", ")}</div>`).join("")}</div>`;
      }
    }
    $("tp-main").innerHTML = html;
    const on = (id, fn) => { const el = $(id); if (el) el.onclick = fn; };
    on("td-train", () => { location.hash = "#training?template=" + encodeURIComponent(t.name); });
    on("td-edit", () => openEditor(t, false));
    on("td-copy", () => { $("td-copy-row").hidden = false; $("td-copy-name").value = uniqueName(t.name + "-copy"); $("td-copy-name").select(); });
    on("td-copy-cancel", () => { $("td-copy-row").hidden = true; });
    on("td-copy-ok", async () => {
      try { const r = await api.post(`/api/templates/${encodeURIComponent(t.name)}/copy`, { new_name: $("td-copy-name").value.trim() }); selected = r.name; toast(`Copied to "${r.name}"`); }
      catch (e) { return toast(e.message, true); }
      refresh();
    });
    on("td-delete", async () => {
      if (!confirm(`Delete template "${t.name}"? The file templates/${t.name}.toml is removed. Runs started from it are not affected.`)) return;
      try { await api.del(`/api/templates/${encodeURIComponent(t.name)}`); toast(`Template "${t.name}" deleted`); selected = null; }
      catch (e) { return toast(e.message, true); }
      refresh();
    });
    $("tp-main").querySelectorAll("button[data-fix]").forEach(b => b.onclick = async () => {
      const c = t.checks[+b.dataset.fix];
      try { await api.post(`/api/templates/${encodeURIComponent(t.name)}/apply`, { changes: c.fix, reason: c.message.slice(0, 200), insight: c.severity === "learned" ? c.id : null }); toast("Applied: " + fixText(c.fix)); }
      catch (e) { return toast(e.message, true); }
      await refresh(); refreshLearning();
    });
  }

  function settingsHtml(values) {
    if (!schema) return "";
    const rows = schema.fields.filter(f => f.level === "basic");
    const defaults = Object.fromEntries(schema.fields.map(f => [f.key, f.default]));
    const changed = schema.fields.filter(f => f.level !== "basic" && getv(values, f.key) !== defaults[f.key]);
    return `<div class="kv">${rows.map(f => `<span class="k" title="${esc(f.help)}">${esc(f.label)}</span><span>${show(getv(values, f.key))}</span>`).join("")}</div>
      ${changed.length ? `<details style="margin-top:10px"><summary class="muted small-text">${changed.length} advanced setting(s) differ from the defaults</summary>
        <div class="kv" style="margin-top:8px">${changed.map(f => `<span class="k" title="${esc(f.help)}">${esc(f.label)}</span><span>${show(getv(values, f.key))} <span class="muted small-text">(default ${show(defaults[f.key])})</span></span>`).join("")}</div></details>` : ""}`;
  }

  // ------------------------------------------------------------ editor
  function schemaDefaults() {
    const out = {};
    for (const f of schema.fields) {
      const p = f.key.split("."); let o = out;
      for (const k of p.slice(0, -1)) o = o[k] = o[k] || {};
      o[p[p.length - 1]] = f.default;
    }
    return out;
  }

  function openEditor(t, isNew, values, extra = {}) {
    values = values || (t && t.values) || schemaDefaults();
    editor = {
      name: isNew ? uniqueName(extra.name || (t ? t.name + "-copy" : "my-template")) : t.name, isNew,
      values: clone(values), original: clone(values),
      description: extra.description !== undefined ? extra.description : (t && !t.base ? t.description || "" : ""),
      adaptive: t && !isNew ? !!t.adaptive : true, tab: "form", showAll: false, text: t && !isNew ? t.text : "", wizard: extra.wizard || null,
    };
    if (isNew) editor.values.run_name = editor.name;
    mode = "editor"; renderList(); renderEditor();
  }

  function fieldHtml(f) {
    const v = getv(editor.values, f.key), id = "tpf-" + f.key.replace(/\./g, "-");
    const changed = v !== getv(editor.original, f.key) ? "changed" : "";
    let input;
    if (f.type === "bool") input = `<input type="checkbox" id="${id}" data-key="${f.key}" ${v ? "checked" : ""}>`;
    else if (f.type === "choice") input = `<select id="${id}" data-key="${f.key}">${f.choices.map(c => `<option ${c === v ? "selected" : ""}>${esc(c)}</option>`).join("")}</select>`;
    else if (f.type === "int" || f.type === "float") input = `<input type="number" id="${id}" data-key="${f.key}" value="${esc(v)}" ${f.min !== undefined ? `min="${f.min}"` : ""} ${f.max !== undefined ? `max="${f.max}"` : ""} step="${f.step !== undefined ? f.step : (f.type === "int" ? 1 : "any")}">`;
    else input = `<input id="${id}" data-key="${f.key}" value="${esc(v)}">`;
    return `<label class="${changed}" for="${id}"><span>${esc(f.label)}${f.unit ? ` <span class="muted">(${esc(f.unit)})</span>` : ""}</span>${input}<div class="field-help">${esc(f.help)}</div></label>`;
  }

  function renderEditor() {
    const e = editor;
    const sections = [...new Set(schema.fields.map(f => f.section))];
    const formHtml = sections.map(sec => {
      const fields = schema.fields.filter(f => f.section === sec && (e.showAll || f.level === "basic") && !(f.key === "run_name" && e.isNew));
      if (!fields.length) return "";
      return `<fieldset><legend>${esc(fields[0].section_label)}</legend><div class="field-grid">${fields.map(fieldHtml).join("")}</div></fieldset>`;
    }).join("");
    const advanced = schema.fields.filter(f => f.level !== "basic").length;
    $("tp-main").innerHTML = `<div class="card">
        <div class="row spread"><h1 style="font-size:20px">${e.isNew ? "New template" : "Edit " + esc(e.name)}</h1>
          <div class="row"><button class="primary" id="te-save">${e.isNew ? "Create template" : "Save"}</button><button id="te-cancel">Cancel</button></div></div>
        <div class="msg" id="te-msg"></div>
        ${e.isNew ? `<label>Name <span class="muted">(letters, digits, - and _; also the default run name)</span><input id="te-name" value="${esc(e.name)}"></label>` : ""}
        <label>Description<textarea id="te-desc" rows="2" style="font-family:inherit;font-size:13px">${esc(e.description)}</textarea></label>
        <label class="check"><input type="checkbox" id="te-adaptive" ${e.adaptive ? "checked" : ""}> Adaptive: the software may change values here when its evidence is certain (logged, can be reverted)</label>
      </div>
      <div class="card">
        <div class="tabs"><button id="te-tab-form" class="${e.tab === "form" ? "active" : ""}">Form</button>
          ${e.isNew ? "" : `<button id="te-tab-toml" class="${e.tab === "toml" ? "active" : ""}">TOML file</button>`}
          <span style="flex:1"></span>${e.tab === "form" ? `<button id="te-all">${e.showAll ? "Show basic settings only" : `Show all settings (+${advanced})`}</button>` : ""}</div>
        ${e.tab === "form" ? formHtml : `<p class="muted small-text">The file as stored in templates/${esc(e.name)}.toml. It is checked before saving; comments are kept.</p>
          <textarea id="te-text" rows="28">${esc(e.text)}</textarea>`}
      </div>
      <div class="card" id="te-live-card"><h2>Estimate and checks (updates while you edit)</h2><div id="te-live"></div></div>`;
    $("te-save").onclick = save;
    $("te-cancel").onclick = () => { editor = null; mode = "detail"; renderList(); renderDetail(); };
    $("te-desc").oninput = ev => { e.description = ev.target.value; };
    $("te-adaptive").onchange = ev => { e.adaptive = ev.target.checked; };
    if (e.isNew) $("te-name").oninput = ev => { e.name = ev.target.value.trim(); setv(e.values, "run_name", e.name); };
    $("te-tab-form").onclick = () => { e.tab = "form"; renderEditor(); };
    if ($("te-tab-toml")) $("te-tab-toml").onclick = () => { e.tab = "toml"; renderEditor(); };
    if ($("te-all")) $("te-all").onclick = () => { e.showAll = !e.showAll; renderEditor(); };
    if ($("te-text")) { $("te-text").oninput = ev => { e.text = ev.target.value; }; $("te-live-card").hidden = true; }
    $("tp-main").querySelectorAll("[data-key]").forEach(el => {
      const f = schema.fields.find(x => x.key === el.dataset.key);
      el.addEventListener(el.type === "checkbox" || el.tagName === "SELECT" ? "change" : "input", () => {
        let v = el.type === "checkbox" ? el.checked : el.value;
        if (f.type === "int") v = el.value === "" ? NaN : parseInt(el.value, 10);
        if (f.type === "float") v = el.value === "" ? NaN : parseFloat(el.value);
        setv(e.values, f.key, (typeof v === "number" && !isFinite(v)) ? el.value : v);
        el.closest("label").classList.toggle("changed", getv(e.values, f.key) !== getv(e.original, f.key));
        scheduleLive();
      });
    });
    if (e.tab === "form") scheduleLive(0);
  }

  function scheduleLive(ms = 350) {
    clearTimeout(liveTimer);
    liveTimer = setTimeout(async () => {
      const token = ++liveToken;
      let r;
      try { r = await api.post("/api/templates/evaluate", { values: editor.values }); } catch (err) { r = { error: err.message }; }
      if (token !== liveToken || !editor || !$("te-live")) return;
      if (r.error) { $("te-live").innerHTML = `<p class="msg error">${esc(r.error)}</p>`; return; }
      $("te-live").innerHTML = estimateHtml(r.estimate) + `<h2 style="margin-top:14px">Checks</h2>` + checksHtml(r.checks, true);
      $("te-live").querySelectorAll("button[data-fix]").forEach(b => b.onclick = () => {
        for (const [k, v] of Object.entries(r.checks[+b.dataset.fix].fix)) setv(editor.values, k, v);
        renderEditor();
      });
    }, ms);
  }

  async function save() {
    const e = editor;
    $("te-save").disabled = true;
    try {
      let r;
      if (e.isNew) r = await api.post("/api/templates", { name: e.name, values: e.values, description: e.description, adaptive: e.adaptive, wizard: e.wizard });
      else if (e.tab === "toml") r = await api.put(`/api/templates/${encodeURIComponent(e.name)}`, { text: e.text });
      else r = await api.put(`/api/templates/${encodeURIComponent(e.name)}`, { values: e.values, description: e.description, adaptive: e.adaptive });
      toast(`Template "${r.name}" saved`);
      selected = r.name; editor = null; mode = "detail";
      await refresh();
    } catch (err) { setMsg("te-msg", err.message, "error"); }
    finally { if ($("te-save")) $("te-save").disabled = false; }
  }

  // ------------------------------------------------------------ wizard
  function openWizard() {
    wiz = { step: 0, answers: { goal: "casual", board_size: 7, hours: 2, device: "auto" }, result: null };
    mode = "wizard"; renderList(); renderWizard();
  }

  function renderWizard() {
    const a = wiz.answers, hw = (learning && learning.hardware) || {};
    const steps = ["Goal", "Board size", "Time and hardware", "Review"];
    let body = "";
    if (wiz.step === 0) {
      const extra = {
        test: "Runs a few tiny iterations. Use it to check that your installation and computer work.",
        casual: "A smaller network that learns quickly. Good for a first real agent.",
        strong: "The full network for the board size. Uses all the time you give it.",
      };
      body = `<p>What do you want to achieve? The wizard chooses all technical settings for you and explains each of them.</p>
        <div class="choice-grid">${Object.entries(schema.goals).map(([k, text]) => `<button class="choice ${a.goal === k ? "active" : ""}" data-goal="${k}">
          <b>${esc(text.split(":")[0].split(" (")[0])}</b><span>${esc(extra[k])}</span></button>`).join("")}</div>`;
    } else if (wiz.step === 1) {
      body = `<p>Which board size? Larger boards are harder and need much more computation.</p>
        <div class="choice-grid">${[5, 7, 9, 11, 13].map(n => `<button class="choice ${a.board_size === n ? "active" : ""}" data-size="${n}"><b>${n}x${n}</b><span>${SIZE_TEXT[n]}</span></button>`).join("")}</div>
        <label style="max-width:220px">Other size (3 to 19)<input type="number" id="wz-size" min="3" max="19" value="${a.board_size}"></label>
        ${a.board_size >= 9 && !hw.cuda && !hw.mps ? '<p class="msg error">No GPU found on this computer: 7x7 is a much better choice.</p>' : ""}`;
    } else if (wiz.step === 2) {
      const devs = ["auto", ...store.devices];
      body = `<p>How much time can the computer train? The wizard fits the number of iterations to this budget, using the speed it measured on this computer.
        You can stop and resume training at any time.</p>
        <div class="row" style="margin-bottom:10px">${[[0.25, "15 min"], [1, "1 h"], [2, "2 h"], [4, "4 h"], [8, "8 h"], [24, "1 day"], [72, "3 days"]].map(([h, l]) =>
          `<button class="small ${+a.hours === h ? "primary" : ""}" data-hours="${h}">${l}</button>`).join("")}</div>
        <label style="max-width:220px">Hours<input type="number" id="wz-hours" min="0.05" step="0.25" value="${a.hours}"></label>
        <label style="max-width:320px">Training device<select id="wz-device">${devs.map(d => `<option ${d === a.device ? "selected" : ""}>${d}</option>`).join("")}</select></label>
        <p class="muted small-text">This computer: ${hw.cpus || "?"} CPU cores${hw.mps ? ", Apple GPU (mps)" : ""}${hw.cuda ? ", NVIDIA GPU " + esc(hw.cuda_name || "") : ""}.
          'auto' trains on the GPU if there is one; self-play runs on ${hw.cuda ? "the GPU" : (hw.auto_workers || "several") + " CPU worker processes"}.
          ${learning && learning.insights.some(i => i.kind === "train-device" && i.confidence === "certain") ? "The software measured which device trains faster here and uses it." : ""}</p>`;
    } else {
      const r = wiz.result;
      if (!r) body = '<div class="empty">Calculating...</div>';
      else body = `<div class="form-grid"><label>Name<input id="wz-name" value="${esc(r.name)}"></label>
          <label>Description<input id="wz-desc" value="${esc(r.description)}"></label></div>
        ${r.notes.map(n => `<p>${esc(n)}</p>`).join("")}
        <h2>Expected time</h2>${estimateHtml(r.estimate)}
        ${r.learned.length ? `<h2 style="margin-top:14px">Applied from what the software learned</h2><ul class="why">${r.learned.map(l => `<li><b>${esc(l.title)}</b>: ${esc(fixText(l.changes))}<br><span class="muted small-text">${esc(l.detail)}</span></li>`).join("")}</ul>` : ""}
        <h2 style="margin-top:14px">Why these settings</h2><ul class="why">${Object.entries(r.why).map(([k, text]) => `<li><code>${esc(k)} = ${show(getv(r.values, k))}</code> ${esc(text)}</li>`).join("")}</ul>
        <h2 style="margin-top:14px">Checks</h2>${checksHtml(r.checks, false)}
        <p class="muted small-text">All other values use proven defaults. "Adjust in the editor" shows every setting with an explanation.</p>`;
    }
    $("tp-main").innerHTML = `<div class="card">
      <div class="row spread"><h1 style="font-size:20px">Template wizard</h1><button id="wz-cancel">Cancel</button></div>
      <div class="steps">${steps.map((s, i) => `<span class="${i === wiz.step ? "active" : ""}">${i + 1}. ${s}</span>`).join("")}</div>
      ${body}<div class="msg" id="wz-msg"></div>
      <div class="row" style="margin-top:14px">${wiz.step > 0 ? '<button id="wz-back">Back</button>' : ""}
        ${wiz.step < 3 ? '<button class="primary" id="wz-next">Next</button>'
          : wiz.result ? '<button class="primary" id="wz-create">Create template</button><button id="wz-create-train">Create and start training</button><button id="wz-edit">Adjust in the editor</button>' : ""}</div></div>`;
    const on = (id, fn) => { const el = $(id); if (el) el.onclick = fn; };
    on("wz-cancel", () => { wiz = null; mode = "detail"; renderList(); renderDetail(); });
    on("wz-back", () => { wiz.step--; renderWizard(); });
    on("wz-next", async () => {
      if (wiz.step === 1) a.board_size = clampSize($("wz-size").value);
      if (wiz.step === 2) { a.hours = Math.max(0.05, +$("wz-hours").value || 2); a.device = $("wz-device").value; }
      wiz.step++;
      if (wiz.step === 3) { wiz.result = null; renderWizard(); await generate(); }
      else renderWizard();
    });
    $("tp-main").querySelectorAll("[data-goal]").forEach(b => b.onclick = () => { a.goal = b.dataset.goal; renderWizard(); });
    $("tp-main").querySelectorAll("[data-size]").forEach(b => b.onclick = () => { a.board_size = +b.dataset.size; renderWizard(); });
    $("tp-main").querySelectorAll("[data-hours]").forEach(b => b.onclick = () => { a.hours = +b.dataset.hours; renderWizard(); });
    const finish = async train => {
      const r = wiz.result, name = $("wz-name").value.trim();
      const values = clone(r.values); values.run_name = name;
      try { await api.post("/api/templates", { name, values, description: $("wz-desc").value, adaptive: true, wizard: a }); }
      catch (e) { return setMsg("wz-msg", e.message, "error"); }
      toast(`Template "${name}" created`);
      selected = name; wiz = null; mode = "detail";
      await refresh();
      if (train) location.hash = "#training?template=" + encodeURIComponent(name);
    };
    on("wz-create", () => finish(false));
    on("wz-create-train", () => finish(true));
    on("wz-edit", () => {
      const r = wiz.result;
      openEditor(null, true, r.values, { name: $("wz-name").value.trim(), description: $("wz-desc").value, wizard: a });
    });
  }

  async function generate() {
    try {
      const r = await api.post("/api/templates/wizard", wiz.answers);
      r.name = uniqueName(r.name);
      r.values.run_name = r.name;
      if (wiz && wiz.step === 3) { wiz.result = r; renderWizard(); }
    } catch (e) { setMsg("wz-msg", e.message, "error"); }
  }

  // keep "in use", estimates and findings current while the page is open (not while editing)
  const poll = new Poller(async () => {
    const copying = $("td-copy-row") && !$("td-copy-row").hidden;
    if (mode === "detail" && !copying && !document.hidden) { await refresh(); await refreshLearning(); }
  }, 15000);
  let initialised = false, startTimer = null;
  return {
    leave() { clearTimeout(startTimer); poll.stop(); },
    async enter(params) {
      clearTimeout(startTimer); poll.stop();
      if (!initialised) {
        initialised = true;
        $("tp-wizard").onclick = () => { if (mode === "detail" || confirm("Discard the unsaved template?")) openWizard(); };
        $("tp-new").onclick = () => {
          if (mode !== "detail" && !confirm("Discard the unsaved template?")) return;
          const base = list.find(t => t.name === "hex7" && !t.error) || list.find(t => !t.error);
          openEditor(base, true, base ? base.values : null, { name: "my-template", description: "" });
        };
        $("tp-auto").onchange = async ev => {
          try { await api.post("/api/learning/settings", { auto_adapt: ev.target.checked }); toast(ev.target.checked ? "Automatic adaptation on" : "Automatic adaptation off"); }
          catch (e) { toast(e.message, true); }
          refreshLearning();
        };
      }
      await loadSchema();
      if (params.get("name")) { selected = params.get("name"); mode = "detail"; editor = null; wiz = null; }
      if (params.has("wizard")) { await Promise.all([refresh(), refreshLearning()]); poll.start(); return openWizard(); }
      await Promise.all([refresh(), refreshLearning()]);
      startTimer = setTimeout(() => poll.start(), 15000);  // the first refresh just happened
    },
  };
})();

// =================================================================== TRAINING
views.training = (() => {
  let selected = null, lastMetricsLen = -1, logPoll, runPoll, monitorDeviceRun = null;
  const fieldMap = [
    ["tr-size", "game", "board_size"], ["tr-iters", "train", "iterations"], ["tr-blocks", "model", "blocks"],
    ["tr-channels", "model", "channels"], ["tr-sims", "mcts", "num_simulations"], ["tr-fast", "mcts", "fast_simulations"],
    ["tr-games", "selfplay", "games_per_iteration"], ["tr-workers", "selfplay", "num_workers"], ["tr-eval", "eval", "every"],
  ];
  const architecture = ["tr-size", "tr-blocks", "tr-channels"];

  function fillFrom(values) {
    for (const [id, sec, key] of fieldMap) $(id).value = values[sec][key];
    $("tr-device").value = values.device || "auto";
  }

  async function loadTemplates(wanted) {
    try { store.templates = (await api.get("/api/templates")).templates; } catch (e) { return setMsg("tr-msg", e.message, "error"); }
    const sel = $("tr-template"), prev = sel.value;
    const ok = store.templates.filter(c => !c.error);
    sel.innerHTML = ok.map(c => `<option value="${esc(c.path)}">${esc(c.name)}${c.base ? " (base)" : ""}</option>`).join("");
    const pick = ok.find(c => c.name === wanted) || ok.find(c => c.path === prev) || ok.find(c => c.name === "hex7") || ok[0];
    if (!pick) return;
    sel.value = pick.path;
    if (pick.path !== prev || wanted) { $("tr-resume").checked = false; syncResume(); applyTemplate(); }
    else showTemplateInfo();
  }
  function showTemplateInfo() {
    const c = store.templates.find(c => c.path === $("tr-template").value);
    $("tr-template-info").innerHTML = c ? `${esc(c.description || "")} ${c.estimate ? `<b>${approx(c.estimate.total_hours)}</b> on this computer (${esc(c.estimate.confidence)}).` : ""}
      <a href="#templates?name=${encodeURIComponent(c.name)}">Details</a>` : "";
  }
  function applyTemplate() {
    const c = store.templates.find(c => c.path === $("tr-template").value);
    if (!c) return;
    fillFrom(c.values);
    if (!$("tr-resume").checked) $("tr-name").value = c.values.run_name;
    $("tr-overrides").value = "";
    showTemplateInfo();
  }
  function syncResume() {
    for (const id of architecture) $(id).disabled = $("tr-resume").checked;
  }

  async function start() {
    const name = $("tr-name").value.trim();
    if (!name) return setMsg("tr-msg", "enter a run name", "error");
    const resume = $("tr-resume").checked;
    const overrides = [];
    for (const [id, sec, key] of fieldMap) {
      if (resume && architecture.includes(id)) continue;  // the network shape of a run cannot change
      if ($(id).value !== "") overrides.push(`${sec}.${key}=${$(id).value}`);
    }
    overrides.push(`device=${$("tr-device").value}`);
    overrides.push(...$("tr-overrides").value.split("\n").map(s => s.trim()).filter(Boolean));
    try {
      $("tr-start").disabled = true;
      const r = await api.post("/api/train/start", { config: $("tr-template").value, run_name: name, resume, overrides });
      setMsg("tr-msg", `started (pid ${r.pid})`, "ok");
      toast(`Training "${name}" started`);
      select(name);
    } catch (e) { setMsg("tr-msg", e.message, "error"); }
    finally { $("tr-start").disabled = false; }
  }

  async function refreshRuns() {
    try { store.runs = await api.get("/api/runs"); } catch { return; }
    $("tr-runs").innerHTML = store.runs.length ? store.runs.map(r => {
      const s = runState(r), busy = s === "running" || s === "active";
      return `<div class="item ${r.name === selected ? "selected" : ""}" data-run="${esc(r.name)}"><div style="flex:1">
        <div class="row spread"><span class="title">${esc(r.name)}</span><span class="pill ${s}">${s}</span></div>
        <div class="sub">${r.board_size}x${r.board_size} - ${r.completed}/${r.iterations} iterations</div></div>
        ${busy ? "" : `<button class="small" data-resume="${esc(r.name)}">Resume</button>`}</div>`;
    }).join("") : '<div class="empty">No runs yet.</div>';
    $("tr-runs").querySelectorAll(".item").forEach(el => el.onclick = ev => {
      if (ev.target.dataset.resume) return;
      select(el.dataset.run);
    });
    $("tr-runs").querySelectorAll("button[data-resume]").forEach(b => b.onclick = async () => {
      let d;
      try { d = await api.get("/api/runs/" + encodeURIComponent(b.dataset.resume)); } catch (e) { return toast(e.message, true); }
      $("tr-name").value = b.dataset.resume;
      $("tr-resume").checked = true;
      syncResume();
      fillFrom(d.config);
      const done = d.metrics.length ? d.metrics[d.metrics.length - 1].iteration + 1 : 0;
      if (done >= d.config.train.iterations) $("tr-iters").value = d.config.train.iterations + 50;
      setMsg("tr-msg", "The run continues with its own stored settings; the fields above override them. " +
        "Adjust iterations (or other settings) and press Start to resume.");
    });
  }

  function select(name) {
    selected = name; lastMetricsLen = -1;
    $("mon-title").textContent = name;
    $("mon-log").textContent = "";
    refreshRuns(); updateMonitor(); updateLog();
  }

  function renderCharts(metrics) {
    const series = (key, name, opt = {}) => ({ name, points: metrics.filter(m => m[key] !== undefined).map(m => [m.iteration, m[key]]), ...opt });
    const g = $("mon-charts");
    const defs = [
      ["Loss", [series("train/policy_loss", "policy"), series("train/value_loss", "value")]],
      ["Evaluation score", [series("eval/vs_best_score", "vs previous best"), series("eval/vs_rollout_score", "vs MCTS rollout")], { yMin: 0, yMax: 1, refLines: [{ y: 0.5 }] }],
      ["Policy entropy / KL", [series("train/policy_entropy", "entropy"), series("train/policy_kl", "KL to target")]],
      ["Self-play game length", [series("selfplay/avg_game_length", "moves")]],
      ["First-player win rate", [series("selfplay/first_player_winrate", "X wins")], { yMin: 0, yMax: 1, refLines: [{ y: 0.5 }] }],
      ["Self-play speed", [series("selfplay/moves_per_sec", "moves / s")]],
      ["Iteration time (s)", [series("iteration_seconds", "total"), series("selfplay/seconds", "self-play"), series("train/seconds", "training")]],
      ["Learning rate", [series("train/lr", "lr")]],
    ];
    g.innerHTML = defs.map((_, i) => `<div class="card"><div class="chart" id="mc-${i}"></div></div>`).join("");
    defs.forEach(([title, s, o], i) => lineChart(`mc-${i}`, s, { title, xLabel: "iteration", ...(o || {}) }));
  }

  async function updateMonitor() {
    if (!selected) return;
    const name = selected;
    let d;
    try { d = await api.get("/api/runs/" + encodeURIComponent(name)); } catch (e) { if (name === selected) $("mon-status").textContent = e.message; return; }
    if (name !== selected) return;  // another run was selected meanwhile
    const st = d.status || {}, metrics = d.metrics, last = metrics[metrics.length - 1] || {};
    const total = d.config.train.iterations, done = last.iteration !== undefined ? last.iteration + 1 : 0;
    const state = runState({ status: st, completed: done, iterations: total });
    const recent = metrics.slice(-5).map(m => m.iteration_seconds).filter(Boolean);
    const avg = recent.length ? recent.reduce((a, b) => a + b, 0) / recent.length : NaN;
    const running = state === "running";
    const phaseFor = running && st.phase_started ? ` for ${duration(Math.max(1, Date.now() / 1000 - st.phase_started))}` : "";
    const notes = {
      interrupted: "the training process is gone (crashed, killed outside the GUI, or the computer restarted). Resume to continue from the last checkpoint.",
      error: esc(st.error || "the run failed; see the log below"),
      stopped: st.killed ? "killed; resume to continue from the last checkpoint" : "",
    };
    $("mon-status").innerHTML = `<span class="pill ${state}">${state}</span> ${running && st.phase ? "phase: <b>" + esc(st.phase) + "</b>" + phaseFor : ""}
      ${running && st.phase !== "launching" ? ` - iteration ${Math.min(total, (st.iteration ?? done) + 1)} of ${total} - ETA ${duration(avg * (total - done))}` : ""}
      ${running && st.stop_requested && !d.pending_device ? " - <b>stops after this iteration</b>" : ""} ${notes[state] ? " - " + notes[state] : ""}
      ${st.legacy && state === "active" ? " - started by an older HexAlphaZero version: monitoring only (update and resume it to control it here)" : ""}`;
    $("mon-bar").style.width = `${100 * Math.min(1, done / total)}%`;
    const evals = metrics.filter(m => m["eval/vs_best_score"] !== undefined), ev = evals[evals.length - 1] || {};
    $("mon-stats").innerHTML = [
      stat("Iteration", `${done} / ${total}`), stat("Board", `${d.config.game.board_size}x${d.config.game.board_size}`),
      stat("Network", `${d.config.model.blocks}x${d.config.model.channels}`), stat("Avg iteration", duration(avg)),
      stat("Device", running && st.device ? esc(st.device) + (st.selfplay_workers ? ` <span class="muted">+ ${st.selfplay_workers} CPU self-play workers</span>` : "")
        : esc(d.config.device || "auto")),
      stat("Policy loss", fmt(last["train/policy_loss"])), stat("Value loss", fmt(last["train/value_loss"])),
      stat("vs best", pct(ev["eval/vs_best_score"])), stat("vs rollout", pct(ev["eval/vs_rollout_score"])),
      stat("Buffer", last["buffer/size"] !== undefined ? last["buffer/size"].toLocaleString() : "-"),
      stat("Moves / s", fmt(last["selfplay/moves_per_sec"])),
    ].join("");
    $("mon-stop").disabled = !running || st.stop_requested;
    $("mon-kill").disabled = !running;
    const canSwitch = running && st.phase !== "launching" && !d.pending_device;
    $("mon-device").disabled = $("mon-switch").disabled = !canSwitch;
    if (name !== monitorDeviceRun || !canSwitch) {  // do not overwrite a choice the user is making
      monitorDeviceRun = name;
      $("mon-device").value = d.pending_device || (st.device || d.config.device || "auto").split(":")[0];
    }
    if (d.pending_device) $("mon-status").innerHTML += ` - <b>continues on ${esc(d.pending_device)} after this iteration</b>`;
    if (metrics.length !== lastMetricsLen) { lastMetricsLen = metrics.length; renderCharts(metrics); }
  }

  async function updateLog() {
    if (!selected) return;
    const name = selected;
    try {
      const { lines } = await api.get(`/api/runs/${encodeURIComponent(name)}/log?lines=300`);
      if (name !== selected) return;
      const el = $("mon-log");
      el.textContent = lines.join("\n");
      if ($("mon-follow").checked) el.scrollTop = el.scrollHeight;
    } catch { /* ignore */ }
  }

  runPoll = new Poller(async () => { await refreshRuns(); await updateMonitor(); }, 3000);
  logPoll = new Poller(updateLog, 3000);
  let initialised = false;

  return {
    async enter(params) {
      if (!initialised) {
        initialised = true;
        $("tr-template").onchange = applyTemplate;
        $("tr-resume").onchange = syncResume;
        $("tr-start").onclick = start;
        $("mon-stop").onclick = async () => {
          try { await api.post(`/api/train/${encodeURIComponent(selected)}/stop`, { force: false }); toast("The run stops after the current iteration."); }
          catch (e) { toast(e.message, true); }
          refreshRuns(); updateMonitor();
        };
        $("mon-switch").onclick = async () => {
          const name = selected, device = $("mon-device").value;
          if (!confirm(`Continue "${name}" on ${device}? The run finishes its current iteration, stops and resumes on ${device} (keep the GUI open until then).`)) return;
          try { await api.post(`/api/train/${encodeURIComponent(name)}/device`, { device }); toast(`"${name}" continues on ${device} after this iteration.`); }
          catch (e) { toast(e.message, true); }
          updateMonitor();
        };
        $("mon-kill").onclick = async () => {
          const name = selected;
          if (!confirm(`Kill "${name}" immediately? Progress of the current iteration is lost; you can resume from the last checkpoint.`)) return;
          $("mon-kill").disabled = true;
          try {
            const r = await api.post(`/api/train/${encodeURIComponent(name)}/stop`, { force: true });
            toast(r.killed ? `Training process ${r.killed} and its workers killed.` : "The process had already ended; the run is marked as stopped.");
          } catch (e) { toast(e.message, true); }
          refreshRuns(); updateMonitor(); updateLog();
        };
      }
      await loadTemplates(params.get("template"));
      await refreshRuns();
      const want = params.get("run") || selected || (store.runs[0] && store.runs[0].name);
      if (params.get("template")) setMsg("tr-msg", `Template "${params.get("template")}" loaded: check the run name and press Start training.`, "ok");
      if (want) select(want);
      runPoll.start(); logPoll.start();
    },
    leave() { runPoll.stop(); logPoll.stop(); },
  };
})();

// =================================================================== PLAY
views.play = (() => {
  const g = { size: 7, moves: [], mode: "human-x", agents: ["", ""], sims: 400, over: false, values: {}, analysis: null, token: 0, paused: false };
  let board, initialised = false;

  const board_ = () => boardFromMoves(g.moves, g.size);
  const toPlay = () => (g.moves.length % 2 === 0 ? 1 : -1);
  const winner = () => {
    const b = board_();
    for (const p of [1, -1]) if (window.hexUtil.winningChain(b, g.size, p).length) return p;
    return 0;
  };
  const humanColour = () => g.mode === "human-x" ? 1 : g.mode === "human-o" ? -1 : g.mode === "hvh" ? toPlay() : 0;
  const agentFor = p => g.mode === "ava" ? g.agents[p === 1 ? 0 : 1] : g.agents[0];
  const isHumanTurn = () => !g.over && humanColour() === toPlay();

  function render() {
    const w = winner();
    g.over = w !== 0;
    const a = g.analysis && g.analysis.ply === g.moves.length ? g.analysis.data : null;
    const showHeat = $("pl-heat").checked && a && a.visits && !g.over;
    board.render({
      board: board_(), last: g.moves[g.moves.length - 1], winner: w, clickable: isHumanTurn(),
      heat: showHeat ? normalise(a.visits) : null,
      labels: showHeat ? a.visits.map(v => v >= 0.03 ? Math.round(100 * v) + "" : "") : null,
      pv: showHeat ? (a.pv || []).slice(0, 6) : [], toPlay: toPlay(),
    });
    const turn = $("pl-turn");
    if (w) turn.innerHTML = `<span class="${w === 1 ? "x" : "o"}">${w === 1 ? "X" : "O"} wins</span> after ${g.moves.length} moves`;
    else turn.innerHTML = `<span class="${toPlay() === 1 ? "x" : "o"}">${toPlay() === 1 ? "X" : "O"}</span> to move${isHumanTurn() ? " (you)" : g.mode === "hvh" ? "" : " (agent thinking...)"}`;
    // eval bar: probability that X wins
    const vx = latestValueX();
    $("pl-evalbar").style.width = vx === null ? "50%" : `${50 * (vx + 1)}%`;
    $("pl-evaltext").textContent = vx === null ? "" : `X ${(50 * (vx + 1)).toFixed(0)}% - O ${(50 * (1 - vx)).toFixed(0)}%`;
    $("pl-moves").innerHTML = g.moves.map((m, i) => `<span class="${i % 2 ? "o" : "x"}">${i + 1}.${moveName(m, g.size)}</span>`).join("");
    const pts = Object.entries(g.values).map(([k, v]) => [+k, (v + 1) / 2]).sort((a, b) => a[0] - b[0]);
    lineChart("pl-wpchart", [{ name: "P(X wins)", points: pts, color: "#e5484d" }], { yMin: 0, yMax: 1, refLines: [{ y: 0.5 }], xLabel: "move", height: 170 });
    $("pl-auto").hidden = g.mode !== "ava" || g.over;
    $("pl-auto").textContent = g.paused ? "Resume" : "Pause";
    const shown = a || (g.lastSearch && g.lastSearch.ply < g.moves.length && !g.over ? g.lastSearch : null);
    renderInfo(a || (shown && shown.data), a ? "" : shown ? `Search before move ${shown.ply + 1} (${moveName(g.moves[shown.ply], g.size)} was played):` : "");
  }

  function latestValueX() {
    if (winner()) return winner();
    const keys = Object.keys(g.values).map(Number).filter(k => k <= g.moves.length);
    if (!keys.length) return null;
    return g.values[Math.max(...keys)];
  }

  function renderInfo(a, caption = "") {
    const el = $("pl-info");
    if (!a || a.value === undefined || a.value === null) { el.innerHTML = '<div class="muted">No analysis for this position yet.</div>'; return; }
    const side = a.to_play === 1 ? "X" : "O";
    el.innerHTML = `${caption ? `<div class="muted">${esc(caption)}</div>` : ""}<div><span class="big">${(50 * (a.value + 1)).toFixed(1)}%</span> <span class="muted">win probability for ${side} (${a.simulations || 0} simulations, ${fmt(a.seconds || 0)} s)</span></div>
      ${a.top ? `<table><tr><th>Move</th><th class="num">Visits</th><th class="num">Prior</th><th class="num">Win %</th></tr>${a.top.slice(0, 6).map(t =>
        `<tr><td>${moveName(t.move, g.size)}</td><td class="num">${pct(t.share)}</td><td class="num">${pct(t.prior)}</td><td class="num">${t.q === null ? "-" : (50 * (t.q + 1)).toFixed(1)}</td></tr>`).join("")}</table>` : ""}
      ${a.pv && a.pv.length ? `<div class="muted" style="margin-top:6px">Expected line: ${a.pv.map(m => moveName(m, g.size)).join(" ")}</div>` : ""}`;
  }

  async function analyse(player, sims) {
    const token = g.token, ply = g.moves.length;
    const data = await api.post("/api/analyse", { player, size: g.size, moves: g.moves, simulations: sims });
    if (token !== g.token || ply !== g.moves.length) return null;  // stale
    g.analysis = g.lastSearch = { ply, data };
    if (data.value !== null && data.value !== undefined) g.values[ply] = data.value * data.to_play;
    return data;
  }

  async function afterMove() {
    render();
    if (g.over) { toast(`${winner() === 1 ? "X" : "O"} wins`); return; }
    if (isHumanTurn()) {
      if ($("pl-heat").checked && g.agents[0]) {
        try { await analyse(g.agents[0], g.sims); render(); } catch (e) { setMsg("pl-msg", e.message, "error"); }
      }
      return;
    }
    if (g.mode === "hvh") return;
    if (g.mode === "ava" && g.paused) return;
    const token = g.token;
    try {
      const player = agentFor(toPlay());
      const a = await analyse(player, g.sims);
      if (!a || token !== g.token) return;
      if (g.mode === "ava") await sleep(250);
      if (token !== g.token || (g.mode === "ava" && g.paused)) return;
      g.moves.push(a.best);
      afterMove();
    } catch (e) { setMsg("pl-msg", e.message, "error"); }
  }

  function newGame() {
    g.token++;
    // The board size is the user's choice; networks only play the size they were trained on.
    g.size = clampSize($("pl-size").value);
    $("pl-size").value = g.size;
    g.moves = []; g.values = {}; g.analysis = null; g.lastSearch = null; g.over = false; g.paused = false;
    if (board.size !== g.size) board.setSize(g.size);
    syncSettings();
    afterMove();
  }

  /** Apply mode, agents and simulations to the current game (they can change mid-game). */
  function syncSettings() {
    g.mode = $("pl-mode").value;
    const selects = g.mode === "ava" ? [$("pl-agent-a"), $("pl-agent-b")] : [$("pl-agent-a")];
    const switched = selects.map(sel => fitAgent(sel, g.size)).filter(Boolean);
    g.agents = [$("pl-agent-a").value, $("pl-agent-b").value];
    g.sims = Math.max(0, +$("pl-sims").value || 0);
    setMsg("pl-msg", sentence([...new Set(switched)]));
  }

  function onClick(idx) {
    if (!isHumanTurn() || board_()[idx] !== 0) return;
    g.token++;
    g.moves.push(idx);
    afterMove();
  }

  function undo() {
    g.token++;
    if (!g.moves.length) return;
    g.moves.pop();
    if (g.mode !== "hvh" && g.mode !== "ava" && g.moves.length && !isHumanTurn()) g.moves.pop();
    for (const k of Object.keys(g.values)) if (+k > g.moves.length) delete g.values[k];
    g.over = false; g.analysis = null;
    if (g.mode === "ava") g.paused = true;
    afterMove();
  }

  async function hint() {
    if (g.over) return;
    const player = agentFor(toPlay()) || g.agents[0];
    try {
      const a = await analyse(player, g.sims);
      if (a) { $("pl-heat").checked = true; render(); toast(`Suggested move: ${moveName(a.best, g.size)}`); }
    } catch (e) { setMsg("pl-msg", e.message, "error"); }
  }

  async function save() {
    const labelOf = p => (store.checkpoints.find(c => c.path === p) || {}).label || p;
    const players = g.mode === "human-x" ? ["you", labelOf(g.agents[0])] : g.mode === "human-o" ? [labelOf(g.agents[0]), "you"]
      : g.mode === "ava" ? g.agents.map(labelOf) : ["human", "human"];
    try {
      const r = await api.post("/api/games/save", { title: `${players[0]} vs ${players[1]}`, size: g.size, moves: g.moves, winner: winner(), players });
      toast("Saved to " + r.path);
    } catch (e) { toast(e.message, true); }
  }

  function normalise(arr) { const m = Math.max(...arr, 1e-9); return arr.map(v => v / m); }

  return {
    enter(params) {
      if (!initialised) {
        initialised = true;
        board = new HexBoard("pl-board", g.size, { onClick });
        $("pl-new").onclick = newGame;
        $("pl-undo").onclick = undo;
        $("pl-hint").onclick = hint;
        $("pl-save").onclick = save;
        $("pl-auto").onclick = () => { g.paused = !g.paused; g.token++; afterMove(); };
        $("pl-heat").onchange = () => { if ($("pl-heat").checked && isHumanTurn()) afterMove(); else render(); };
        $("pl-coords").onchange = () => board.setCoords($("pl-coords").checked);
        $("pl-mode").onchange = () => {
          const ava = $("pl-mode").value === "ava";
          $("pl-agent-b-wrap").hidden = !ava;
          $("pl-agent-a-wrap").firstChild.textContent = ava ? "Agent X" : $("pl-mode").value === "hvh" ? "Analysis engine" : "Agent";
          continueGame();  // e.g. let two agents finish a game you started
        };
        // Choosing a network for another board size starts a game on its size; choosing a size picks
        // fitting players (fitAgent). Anything else applies to the running game.
        const continueGame = () => { g.token++; g.paused = false; syncSettings(); afterMove(); };
        $("pl-agent-a").onchange = $("pl-agent-b").onchange = ev => {
          const s = checkpointSize(ev.target.value);
          if (s && s !== g.size) { $("pl-size").value = s; newGame(); } else continueGame();
        };
        $("pl-size").onchange = newGame;
        $("pl-sims").onchange = () => { g.sims = Math.max(0, +$("pl-sims").value || 0); };
      }
      refreshCheckpoints().then(() => {
        const want = params.get("agent");
        if (want) {
          $("pl-agent-a").value = want; $("pl-mode").value = "human-x";
          $("pl-agent-b-wrap").hidden = true; $("pl-agent-a-wrap").firstChild.textContent = "Agent";
          $("pl-size").value = checkpointSize(want) || $("pl-size").value;
          newGame();
        }
        else if (!g.moves.length) { const s = checkpointSize($("pl-agent-a").value); if (s) { $("pl-size").value = s; } newGame(); }
        else render();
      });
    },
    leave() { if (g.mode === "ava") { g.paused = true; g.token++; } },
  };
})();

// =================================================================== ARENA
views.arena = (() => {
  let initialised = false;
  const poll = new Poller(renderJobs, 2000);

  async function renderJobs() {
    let jobs;
    try { jobs = await api.get("/api/jobs"); } catch { return; }
    const el = $("ar-jobs");
    if (!jobs.length) { el.innerHTML = '<div class="empty">No jobs yet.</div>'; return; }
    el.innerHTML = jobs.map(j => {
      const r = j.result || {};
      let body = "";
      if (j.kind === "match") {
        body = `<div class="sub">${esc(j.params.label_a)}${simsLabel(j.params.a, j.params.sims_a)} vs ${esc(j.params.label_b)}${simsLabel(j.params.b, j.params.sims_b)}, ${j.params.size}x${j.params.size}</div>
          ${r.games ? `<div style="margin-top:6px"><b>${r.wins} - ${r.losses}</b> - score ${pct(r.score)} - Elo ${elo(r.elo)}
          <span class="muted">95% [${elo(r.elo_low)}, ${elo(r.elo_high)}]</span> - A won ${r.wins_as_first}/${r.games_as_first} as X</div>` : ""}`;
      } else {
        body = `<div class="sub">${j.params.labels.length} players, ${j.params.games_per_pair} games per pair, ${j.params.sims} sims ${j.message ? "- now: " + esc(j.message) : ""}</div>
          <div class="chart" id="tour-${j.id}"></div>`;
      }
      return `<div class="card" style="margin:0"><div class="row spread"><span class="title">${j.kind} <span class="muted">#${j.id}</span></span>
        <div class="row"><span class="pill ${j.state === "running" ? "running" : j.state === "error" ? "error" : j.state === "stopped" ? "stopped" : "finished"}">${j.state}</span>
        ${j.state === "running" ? `<button class="small warn" data-stop="${j.id}">Stop</button>` : ""}
        ${r.file ? `<button class="small" data-review="${esc(r.file)}">Review games</button>` : ""}</div></div>
        <div class="progress" style="margin:8px 0"><div style="width:${100 * j.progress}%"></div></div>${body}
        ${j.state === "error" ? `<div class="msg error">${esc(j.message)}</div>` : ""}</div>`;
    }).join("");
    jobs.filter(j => j.kind === "tournament" && j.result && j.result.ratings).forEach(j => {
      barChart(`tour-${j.id}`, j.result.ratings.map(x => ({ label: x.player, value: x.elo })), { format: v => (v >= 0 ? "+" : "") + Math.round(v) });
    });
    el.querySelectorAll("button[data-stop]").forEach(b => b.onclick = () => api.post(`/api/jobs/${b.dataset.stop}/stop`).then(renderJobs));
    el.querySelectorAll("button[data-review]").forEach(b => b.onclick = () => { location.hash = "#games?file=" + encodeURIComponent(b.dataset.review); });
  }

  function sizeFromPlayers(paths, inputId) {
    const s = paths.map(checkpointSize).filter(Boolean);
    if (s.length) $(inputId).value = s[0];
  }

  return {
    enter() {
      if (!initialised) {
        initialised = true;
        $("ar-a").onchange = $("ar-b").onchange = () => sizeFromPlayers([$("ar-a").value, $("ar-b").value], "ar-size");
        $("ar-start").onclick = async () => {
          try {
            await api.post("/api/jobs/match", {
              a: $("ar-a").value, b: $("ar-b").value, size: +$("ar-size").value, games: +$("ar-games").value,
              sims_a: +$("ar-sa").value, sims_b: +$("ar-sb").value, opening_moves: +$("ar-open").value, seed: Date.now() % 100000,
            });
            setMsg("ar-msg", "match started", "ok"); renderJobs();
          } catch (e) { setMsg("ar-msg", e.message, "error"); }
        };
        $("to-start").onclick = async () => {
          const players = [...document.querySelectorAll("#to-players input:checked")].map(i => i.value);
          try {
            await api.post("/api/jobs/tournament", {
              players, size: +$("to-size").value, games_per_pair: +$("to-games").value, sims: +$("to-sims").value,
              opening_moves: +$("to-open").value, seed: Date.now() % 100000,
            });
            setMsg("to-msg", "tournament started", "ok"); renderJobs();
          } catch (e) { setMsg("to-msg", e.message, "error"); }
        };
      }
      refreshCheckpoints().then(() => {
        if ($("ar-b").value === $("ar-a").value) $("ar-b").value = "rollout";
        sizeFromPlayers([$("ar-a").value, $("ar-b").value], "ar-size");
        const opts = store.checkpoints.filter(c => !c.error).map(c => [c.path, `${c.label} (${c.board_size}x${c.board_size})`]);
        opts.push(["rollout", "MCTS rollout"], ["random", "Random"]);
        const checked = new Set([...document.querySelectorAll("#to-players input:checked")].map(i => i.value));
        $("to-players").innerHTML = opts.map(([v, l]) => `<label class="check"><input type="checkbox" value="${esc(v)}" ${checked.has(v) ? "checked" : ""}> ${esc(l)}</label>`).join("");
        // the board size follows the ticked networks
        $("to-players").onchange = () => sizeFromPlayers([...document.querySelectorAll("#to-players input:checked")].map(i => i.value), "to-size");
      });
      poll.start();
    },
    leave() { poll.stop(); },
  };
})();

// =================================================================== GAME REVIEW
views.games = (() => {
  const r = { file: null, data: null, game: null, ply: 0, cache: {}, playing: null, values: {} };
  let board, initialised = false;

  async function loadLibrary() {
    let items;
    try { items = await api.get("/api/games"); } catch (e) { return; }
    const f = $("gv-filter").value;
    items = items.filter(i => !f || i.kind === f);
    $("gv-files").innerHTML = items.length ? items.map(i => `<div class="item ${i.path === r.file ? "selected" : ""}" data-path="${esc(i.path)}"><div>
      <div class="title">${esc(i.title)}</div><div class="sub">${esc(i.kind)}${i.run ? " - " + esc(i.run) : ""} - ${i.count} game${i.count === 1 ? "" : "s"} - ${i.board_size}x${i.board_size} - ${timeAgo(i.modified)}</div></div></div>`).join("")
      : '<div class="empty">No games stored yet. Play, run matches, or train (self-play and evaluation games are stored per iteration).</div>';
    $("gv-files").querySelectorAll(".item").forEach(el => el.onclick = () => openFile(el.dataset.path));
  }

  async function openFile(path) {
    try { r.data = await api.get("/api/games/file?path=" + encodeURIComponent(path)); } catch (e) { toast(e.message, true); return; }
    r.file = path;
    $("gv-files").querySelectorAll(".item").forEach(el => el.classList.toggle("selected", el.dataset.path === path));
    const games = r.data.games || [];
    $("gv-list").innerHTML = games.map((gm, i) => {
      const p = gm.players || ["X", "O"];
      return `<div class="item" data-i="${i}"><div><div class="title"><span style="color:var(--x)">${esc(p[0])}</span> vs <span style="color:var(--o)">${esc(p[1])}</span></div>
        <div class="sub">${gm.winner === 1 ? "X" : gm.winner === -1 ? "O" : "nobody"} won - ${gm.moves.length} moves${gm.opening ? ` - ${gm.opening} random opening moves` : ""}</div></div></div>`;
    }).join("") || '<div class="empty">empty file</div>';
    $("gv-list").querySelectorAll(".item").forEach(el => el.onclick = () => openGame(+el.dataset.i));
    if (games.length) openGame(0);
  }

  function openGame(i) {
    stopPlay();
    r.game = r.data.games[i];
    r.values = {};
    r.cache = {};
    const size = r.data.board_size;
    if (board.size !== size) board.setSize(size);
    $("gv-list").querySelectorAll(".item").forEach(el => el.classList.toggle("selected", +el.dataset.i === i));
    const p = r.game.players || ["X", "O"];
    $("gv-title").innerHTML = `<span class="x">${esc(p[0])}</span> vs <span class="o">${esc(p[1])}</span>`;
    $("gv-slider").max = r.game.moves.length;
    const net = store.checkpoints.find(c => c.board_size === size && c.path === $("gv-net").value)
      || store.checkpoints.find(c => c.board_size === size);
    if (net) $("gv-net").value = net.path;
    $("gv-info").innerHTML = "";
    $("gv-mistakes").innerHTML = "";
    setPly(r.game.moves.length);
    drawWp();
  }

  function setPly(ply) {
    if (!r.game) return;
    r.ply = Math.max(0, Math.min(r.game.moves.length, ply));
    $("gv-slider").value = r.ply;
    $("gv-pos").textContent = `${r.ply} / ${r.game.moves.length}`;
    render();
    if ($("gv-heat").checked) analyseCurrent();
  }

  function render() {
    const size = r.data.board_size, moves = r.game.moves.slice(0, r.ply);
    const b = boardFromMoves(moves, size), labels = new Array(size * size).fill("");
    moves.forEach((m, i) => { labels[m] = String(i + 1); });
    const key = `${$("gv-net").value}|${$("gv-sims").value}|${r.ply}`;
    const a = $("gv-heat").checked ? r.cache[key] : null;
    let heat = null, heatLabels = labels;
    if (a && a.visits) {
      const mx = Math.max(...a.visits, 1e-9);
      heat = a.visits.map(v => v / mx);
      heatLabels = labels.map((l, i) => l || (a.visits[i] >= 0.03 ? Math.round(100 * a.visits[i]) + "" : ""));
    } else if (a && a.prior) {
      const mx = Math.max(...a.prior, 1e-9);
      heat = a.prior.map(v => v / mx);
    }
    const winner = r.ply === r.game.moves.length ? r.game.winner : 0;
    board.render({ board: b, last: moves[moves.length - 1], winner, labels: heatLabels, heat, toPlay: r.ply % 2 ? -1 : 1 });
    const vx = r.values[r.ply];
    $("gv-evalbar").style.width = vx === undefined ? "50%" : `${50 * (vx + 1)}%`;
    $("gv-evaltext").textContent = vx === undefined ? "" : `X ${(50 * (vx + 1)).toFixed(0)}% - O ${(50 * (1 - vx)).toFixed(0)}%`;
    if (a && a.winner) {
      $("gv-info").innerHTML = `<div><span class="big ${a.winner === 1 ? "x" : "o"}">${a.winner === 1 ? "X" : "O"} has won</span>
        <span class="muted">after ${a.num_moves} moves</span></div>`;
    } else if (a) {
      const next = r.game.moves[r.ply];
      const played = next !== undefined && a.top ? a.top.find(t => t.move === next) : null;
      $("gv-info").innerHTML = `<div><span class="big">${a.value !== null && a.value !== undefined ? (50 * (a.value + 1)).toFixed(1) + "%" : "-"}</span>
        <span class="muted">for ${a.to_play === 1 ? "X" : "O"} to move</span></div>
        ${a.top ? `<div>Engine prefers <b>${moveName(a.best, size)}</b>${next !== undefined ? `; game continued with <b>${moveName(next, size)}</b>${played ? ` (${pct(played.share)} of visits)` : " (outside the engine's top moves)"}` : ""}</div>` : ""}`;
    }
  }

  async function analyseCurrent() {
    const net = $("gv-net").value, sims = +$("gv-sims").value, ply = r.ply;
    const key = `${net}|${sims}|${ply}`;
    if (!net || r.cache[key]) { render(); return; }
    try {
      const a = await api.post("/api/analyse", { player: net, size: r.data.board_size, moves: r.game.moves.slice(0, ply), simulations: sims });
      r.cache[key] = a;
      if (a.value !== null && a.value !== undefined) r.values[ply] = a.value * a.to_play;
      if (r.ply === ply) render();
      drawWp();
    } catch (e) { $("gv-info").innerHTML = `<div class="msg error">${esc(e.message)}</div>`; }
  }

  async function analyseGame() {
    if (!r.game || !$("gv-net").value) return;
    const btn = $("gv-full"), game = r.game;
    btn.disabled = true;
    const sims = Math.min(+$("gv-sims").value, 400);
    try {
      for (let ply = 0; ply < game.moves.length && r.game === game; ply++) {
        btn.textContent = `Analysing ${ply + 1}/${game.moves.length}`;
        const key = `${$("gv-net").value}|${sims}|${ply}`;
        if (!r.cache[key]) {
          const a = await api.post("/api/analyse", { player: $("gv-net").value, size: r.data.board_size, moves: game.moves.slice(0, ply), simulations: sims });
          r.cache[key] = a;
          if (a.value !== null && a.value !== undefined) r.values[ply] = a.value * a.to_play;
        }
        if (ply % 3 === 0) drawWp();
      }
      r.values[game.moves.length] = game.winner;
      drawWp();
      // largest swings against the side that moved = likely mistakes
      const swings = [];
      for (let ply = 0; ply < game.moves.length; ply++) {
        if (r.values[ply] === undefined || r.values[ply + 1] === undefined) continue;
        const mover = ply % 2 === 0 ? 1 : -1;
        swings.push({ ply, loss: (r.values[ply] - r.values[ply + 1]) * mover / 2 });
      }
      swings.sort((a, b) => b.loss - a.loss);
      const bad = swings.filter(s => s.loss > 0.15).slice(0, 5);
      $("gv-mistakes").innerHTML = bad.length ? `<div><b>Biggest mistakes</b> (drop of the mover's win probability):</div>` + bad.map(s =>
        `<div><a href="javascript:void 0" data-ply="${s.ply}">${s.ply + 1}. ${s.ply % 2 ? "O" : "X"} ${moveName(game.moves[s.ply], r.data.board_size)}</a> -${(100 * s.loss).toFixed(0)}%</div>`).join("")
        : "<div>No clear mistakes found by this network.</div>";
      $("gv-mistakes").querySelectorAll("a[data-ply]").forEach(a => a.onclick = () => { $("gv-heat").checked = true; setPly(+a.dataset.ply); });
    } catch (e) { toast(e.message, true); }
    finally { btn.disabled = false; btn.textContent = "Analyse whole game"; }
  }

  function drawWp() {
    const pts = Object.entries(r.values).map(([k, v]) => [+k, (v + 1) / 2]).sort((a, b) => a[0] - b[0]);
    lineChart("gv-wpchart", [{ name: "P(X wins)", points: pts, color: "#e5484d" }],
      { yMin: 0, yMax: 1, refLines: [{ y: 0.5 }], xLabel: "move", height: 160, onClick: x => setPly(x) });
  }

  function stopPlay() { if (r.playing) clearInterval(r.playing); r.playing = null; $("gv-play").innerHTML = "&#x25B6;"; }
  function togglePlay() {
    if (r.playing) return stopPlay();
    if (!r.game) return;
    if (r.ply >= r.game.moves.length) setPly(0);
    $("gv-play").innerHTML = "&#x23F8;";
    r.playing = setInterval(() => { if (r.ply >= r.game.moves.length) stopPlay(); else setPly(r.ply + 1); }, 600);
  }

  function onKey(ev) {
    if (currentView !== "games" || ["INPUT", "SELECT", "TEXTAREA"].includes(ev.target.tagName) && ev.target.type !== "range") return;
    if ((ev.key === " " || ev.key === "Enter") && ["BUTTON", "A"].includes(ev.target.tagName)) return;  // the button handles it
    if (ev.key === "ArrowLeft") { setPly(r.ply - 1); ev.preventDefault(); }
    else if (ev.key === "ArrowRight") { setPly(r.ply + 1); ev.preventDefault(); }
    else if (ev.key === "Home") setPly(0);
    else if (ev.key === "End") setPly(1e9);
    else if (ev.key === " ") { togglePlay(); ev.preventDefault(); }
  }

  return {
    enter(params) {
      if (!initialised) {
        initialised = true;
        board = new HexBoard("gv-board", 7, {});
        $("gv-filter").onchange = loadLibrary;
        $("gv-first").onclick = () => setPly(0);
        $("gv-prev").onclick = () => setPly(r.ply - 1);
        $("gv-next").onclick = () => setPly(r.ply + 1);
        $("gv-last").onclick = () => setPly(1e9);
        $("gv-play").onclick = togglePlay;
        $("gv-slider").oninput = () => setPly(+$("gv-slider").value);
        $("gv-heat").onchange = () => { if ($("gv-heat").checked) analyseCurrent(); else render(); };
        $("gv-net").onchange = $("gv-sims").onchange = () => { r.values = {}; drawWp(); if ($("gv-heat").checked) analyseCurrent(); };
        $("gv-full").onclick = analyseGame;
        document.addEventListener("keydown", onKey);
      }
      refreshCheckpoints().then(async () => {
        await loadLibrary();
        const f = params.get("file");
        if (f) openFile(f);
      });
    },
    leave() { stopPlay(); },
  };
})();

// =================================================================== ANALYSIS
views.analysis = (() => {
  let initialised = false, explorer, tool = 1;
  let exBoard = [];

  async function loadRuns() {
    try { store.runs = await api.get("/api/runs"); } catch { return; }
    const prev = $("an-run").value;
    $("an-run").innerHTML = store.runs.map(r => `<option>${esc(r.name)}</option>`).join("");
    if (prev && store.runs.some(r => r.name === prev)) $("an-run").value = prev;
  }

  function miniBoard(el, size, heat, labels, mode) {
    const b = new HexBoard(el, size, { radius: 22 });
    b.render({ board: new Array(size * size).fill(0), heat, heatMode: mode, labels });
    return b;
  }

  let loadToken = 0;
  async function load() {
    const run = $("an-run").value, token = ++loadToken;
    if (!run) return;
    const current = () => token === loadToken;  // a newer load (another run) supersedes this one
    const last = +$("an-last").value || 0;
    let o;
    try { o = await api.get(`/api/runs/${encodeURIComponent(run)}/openings?last=${last}`); } catch (e) { toast(e.message, true); return; }
    if (!current()) return;
    if (!o.games) {
      for (const id of ["an-open-share", "an-open-rate"]) $(id).innerHTML = '<div class="empty">No stored self-play games for this run (runs trained before game recording was added have none).</div>';
      $("an-stats").innerHTML = ""; $("an-lengths").innerHTML = "";
    } else {
      const n = o.board_size, mx = Math.max(...o.first_move_share, 1e-9);
      miniBoard("an-open-share", n, o.first_move_share.map(v => v / mx), o.first_move_share.map(v => v >= 0.005 ? Math.round(100 * v) + "" : ""));
      miniBoard("an-open-rate", n, o.first_move_winrate.map(v => v === null ? null : 2 * v - 1),
        o.first_move_winrate.map((v, i) => v === null || o.first_move_share[i] < 0.005 ? "" : Math.round(100 * v) + ""), "diverging");
      $("an-stats").innerHTML = [stat("Games", o.games), stat("Iterations", o.files), stat("X win rate", pct(o.first_player_winrate))].join("");
      lineChart("an-lengths", [{ name: "mean game length", points: o.lengths.map(l => [l.iteration, l.mean]) }], { xLabel: "iteration", height: 170 });
    }
    // network evolution
    let detail;
    try { detail = await api.get("/api/runs/" + encodeURIComponent(run)); } catch { return; }
    if (!current()) return;
    const cks = detail.checkpoints.filter(c => c.name.startsWith("iter_") || c.name === "best").sort((a, b) => (a.iteration ?? 0) - (b.iteration ?? 0));
    const pick = cks.length > 8 ? [...cks.filter((_, i) => i % Math.ceil(cks.length / 7) === 0), cks[cks.length - 1]] : cks;
    const evo = $("an-evo");
    evo.innerHTML = pick.map((c, i) => `<figure><div id="evo-${i}" class="board"></div><figcaption id="evo-cap-${i}">${esc(c.name)}</figcaption></figure>`).join("")
      || '<div class="empty">No checkpoints.</div>';
    const size = detail.config.game.board_size;
    for (let i = 0; i < pick.length; i++) {
      try {
        const a = await api.post("/api/analyse", { player: pick[i].path, size, moves: [], simulations: 0 });
        if (!current()) return;
        const mx = Math.max(...a.prior, 1e-9);
        miniBoard(`evo-${i}`, size, a.prior.map(v => v / mx), a.prior.map(v => v >= 0.03 ? Math.round(100 * v) + "" : ""));
        $(`evo-cap-${i}`).textContent = `${pick[i].name} (iteration ${pick[i].iteration}) - X win ${(50 * (a.net_value + 1)).toFixed(0)}%`;
      } catch (e) { if (!current()) return; $(`evo-cap-${i}`).textContent = e.message; }
    }
  }

  // ---------------- explorer
  function exSize() { return clampSize($("ex-size").value); }
  function resetExplorer() {
    $("ex-size").value = exSize();
    exBoard = new Array(exSize() ** 2).fill(0);
    if (explorer.size !== exSize()) explorer.setSize(exSize());
    const switched = fitAgent($("ex-net"), exSize());
    $("ex-info").innerHTML = switched ? `<div class="muted">${esc(sentence([switched]))}</div>` : "";
    renderExplorer(null);
  }
  function renderExplorer(a) {
    const n = explorer.size, mode = $("ex-overlay").value;
    let heat = null, labels = null, heatMode = "heat";
    if (a && a.prior) {
      if (mode === "q" && a.q) {
        heat = a.q.map(v => v === null ? null : v); heatMode = "diverging";
        labels = a.q.map(v => v === null ? "" : Math.round(50 * (v + 1)) + "");
      } else {
        const src = mode === "prior" || !a.visits ? a.prior : a.visits, mx = Math.max(...src, 1e-9);
        heat = src.map(v => v / mx); labels = src.map(v => v >= 0.03 ? Math.round(100 * v) + "" : "");
      }
    }
    explorer.render({ board: exBoard, heat, heatMode, labels, clickable: true, pv: a && a.pv ? a.pv.slice(0, 5) : [], toPlay: +$("ex-tomove").value,
      winner: [1, -1].find(p => window.hexUtil.winningChain(exBoard, n, p).length) || 0 });
  }
  async function analyseExplorer() {
    try {
      const a = await api.post("/api/analyse", { player: $("ex-net").value, size: explorer.size, board: exBoard, to_play: +$("ex-tomove").value, simulations: +$("ex-sims").value });
      renderExplorer(a);
      const side = a.to_play === 1 ? "X" : "O";
      $("ex-info").innerHTML = a.winner ? `<div class="big">${a.winner === 1 ? "X" : "O"} has already won</div>` :
        `<div><span class="big">${(50 * (a.value + 1)).toFixed(1)}%</span> <span class="muted">win probability for ${side}${$("ex-net").value === "rollout" ? "" : `; network alone: ${(50 * (a.net_value + 1)).toFixed(1)}%`}</span></div>
         <div>Best move: <b>${moveName(a.best, explorer.size)}</b>${a.pv && a.pv.length ? ` - line: ${a.pv.map(m => moveName(m, explorer.size)).join(" ")}` : ""}</div>`;
    } catch (e) { $("ex-info").innerHTML = `<div class="msg error">${esc(e.message)}</div>`; }
  }

  return {
    enter() {
      if (!initialised) {
        initialised = true;
        $("an-load").onclick = load;
        $("an-run").onchange = load;
        explorer = new HexBoard("ex-board", 7, {
          onClick: idx => { exBoard[idx] = exBoard[idx] === tool ? 0 : tool; renderExplorer(null); },
        });
        resetExplorer();
        document.querySelectorAll("button.tool").forEach(b => b.onclick = () => {
          tool = +b.dataset.tool;
          document.querySelectorAll("button.tool").forEach(x => x.classList.toggle("active", x === b));
        });
        $("ex-clear").onclick = resetExplorer;
        $("ex-size").onchange = resetExplorer;
        $("ex-run").onclick = analyseExplorer;
        $("ex-overlay").onchange = analyseExplorer;
        $("ex-net").onchange = () => { const s = checkpointSize($("ex-net").value); if (s && s !== explorer.size) { $("ex-size").value = s; resetExplorer(); } };
      }
      refreshCheckpoints().then(() => { const s = checkpointSize($("ex-net").value); if (s && s !== explorer.size) { $("ex-size").value = s; resetExplorer(); } });
      loadRuns().then(load);
    },
  };
})();

// =================================================================== boot
window.addEventListener("hashchange", route);
api.get("/api/info").then(i => {
  $("sysinfo").innerHTML = `v${esc(i.version)} - torch ${esc(i.torch)}<br>${i.cuda ? "CUDA GPU" : i.mps ? "Apple GPU (MPS)" : "CPU only"}`;
  store.devices = i.devices || ["cpu"];
  // devices this machine does not have cannot be chosen anywhere
  document.querySelectorAll("#sys-device option, select.device-select option").forEach(o => {
    o.disabled = o.value !== "auto" && !store.devices.includes(o.value);
  });
  const sel = $("sys-device");
  sel.value = i.analysis_device;
  sel.onchange = async () => {
    try { await api.post("/api/settings/device", { device: sel.value }); toast(`Play and analysis now run on ${sel.value}`); }
    catch (e) { toast(e.message, true); sel.value = i.analysis_device; return; }
    i.analysis_device = sel.value;
  };
}).catch(() => {});
refreshCheckpoints().then(route);
})();
