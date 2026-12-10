/* Shared helpers of the HexAlphaZero GUI: API calls, formatting, shared data, router and live updates. */


export const $ = id => document.getElementById(id);
export const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
export const pct = v => (v === null || v === undefined) ? "-" : (100 * v).toFixed(1) + "%";
export const elo = v => (v === null || v === undefined || !isFinite(v)) ? "-" : (v >= 0 ? "+" : "") + Math.round(v);
export const simsLabel = (spec, sims) => spec === "random" ? "" : ` (${sims} sims)`;
export const sleep = ms => new Promise(r => setTimeout(r, ms));

// ------------------------------------------------------------------ API
export async function request(method, url, body) {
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
export const api = {
  get: url => request("GET", url), post: (url, body) => request("POST", url, body || {}),
  put: (url, body) => request("PUT", url, body || {}), del: url => request("DELETE", url),
};

export function toast(msg, isError = false) {
  const t = $("toast");
  t.textContent = msg;
  t.className = "show" + (isError ? " error" : "");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => { t.className = ""; }, isError ? 6000 : 3000);
}

export function setMsg(id, text, kind = "") { const el = $(id); el.textContent = text; el.className = "msg " + kind; }

export function timeAgo(ts) {
  if (!ts) return "-";
  const s = Date.now() / 1000 - ts;
  if (s < 60) return `${Math.round(s)}s ago`;
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${(s / 3600).toFixed(1)} h ago`;
  return new Date(ts * 1000).toLocaleString();
}
export function duration(sec) {
  if (!isFinite(sec) || sec <= 0) return "-";
  if (sec < 90) return `${Math.round(sec)} s`;
  if (sec < 5400) return `${Math.round(sec / 60)} min`;
  return `${(sec / 3600).toFixed(1)} h`;
}
export function stat(k, v) { return `<div class="stat"><div class="k">${esc(k)}</div><div class="v">${v}</div></div>`; }

// ------------------------------------------------------------------ shared data
export const store = { checkpoints: [], runs: [], templates: [], devices: ["cpu"] };
export const hours = h => !isFinite(h) ? "-" : h < 1 / 60 ? "< 1 min" : h < 1 ? `${Math.round(h * 60)} min`
  : h < 48 ? `${h.toFixed(1)} h` : `${(h / 24).toFixed(1)} days`;
export const approx = h => (isFinite(h) && h >= 1 / 60 ? "~" : "") + hours(h);

export async function refreshCheckpoints() {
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

export function checkpointSize(path) {
  const c = store.checkpoints.find(c => c.path === path);
  return c ? c.board_size : null;
}

export const clampSize = v => Math.max(3, Math.min(19, Math.round(+v) || 7));

/** Make a player select usable on a `size` board: keep its network if it was trained on that size,
 *  otherwise switch to the best network of that size, or to the rollout MCTS if there is none
 *  (and the select offers it). Returns a note for the user when it had to switch, else null. */
export function fitAgent(sel, size) {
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

export const sentence = notes => notes.length ? notes.join("; ").replace(/^./, c => c.toUpperCase()) + "." : "";

export function runState(r) {
  let s = r.status.state;
  if (s === "unknown") s = (r.iterations && r.completed >= r.iterations) ? "finished" : "idle";
  return s;
}

// ------------------------------------------------------------------ router
export const views = {};
let currentView = null;
export function route() {
  const name = (location.hash || "#overview").slice(1).split("?")[0];
  const view = views[name] ? name : "overview";
  if (currentView && views[currentView].leave) views[currentView].leave();
  document.querySelectorAll(".view").forEach(v => v.classList.toggle("active", v.id === "view-" + view));
  document.querySelectorAll("#sidebar a").forEach(a => a.classList.toggle("active", a.dataset.view === view));
  currentView = view;
  if (views[view].enter) views[view].enter(new URLSearchParams((location.hash.split("?")[1]) || ""));
}

export function jobSummaryHtml(j) {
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

// ------------------------------------------------------------------ live updates
/* One WebSocket to the server. The server announces which topics changed ("runs", "jobs",
   "templates", "log:<run>"); subscribed pages then reload just that data. Reconnects on its own;
   while it is down, every Feed falls back to polling. */
export const live = {
  connected: false, socket: null, handlers: new Set(), retry: 500, pingTimer: null,
  connect() {
    const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
    this.socket = ws;
    ws.onopen = () => {
      this.connected = true; this.retry = 500; this.indicate();
      this.pingTimer = setInterval(() => { if (ws.readyState === 1) ws.send("ping"); }, 25000);
      this.handlers.forEach(h => h.fn());  // catch up on whatever changed while disconnected
    };
    ws.onmessage = ev => {
      let msg; try { msg = JSON.parse(ev.data); } catch { return; }
      if (msg.type !== "changed") return;
      const changed = new Set(msg.topics);
      this.handlers.forEach(h => { if (h.topics().some(t => changed.has(t))) h.fn(); });
    };
    ws.onclose = () => {
      clearInterval(this.pingTimer);
      if (this.connected) { this.connected = false; this.indicate(); }
      setTimeout(() => this.connect(), this.retry);
      this.retry = Math.min(this.retry * 2, 10000);
    };
  },
  subscribe(topics, fn) {
    const h = { topics: typeof topics === "function" ? topics : () => topics, fn };
    this.handlers.add(h);
    return () => this.handlers.delete(h);
  },
  indicate() {
    const el = $("live-state");
    if (!el) return;
    el.className = "live " + (this.connected ? "on" : "off");
    el.textContent = this.connected ? "Live" : "Reconnecting...";
    el.title = this.connected ? "Updates arrive as they happen (WebSocket)" : "Connection lost: polling until it is back";
  },
};

/* Runs `fn` when started, whenever one of its topics changes on the server, and every `fallbackMs`
   while the live connection is down. Never runs `fn` twice at the same time; a change that arrives
   while it runs triggers one more run afterwards. */
export class Feed {
  constructor(fn, topics, fallbackMs) { this.fn = fn; this.topics = topics; this.ms = fallbackMs; this.timer = null; this.busy = false; this.again = false; this.unsubscribe = null; }
  async tick() {
    if (this.busy) { this.again = true; return; }
    this.busy = true;
    try { do { this.again = false; await this.fn(); } while (this.again); }
    catch { /* the next change or fallback tick tries again */ }
    finally { this.busy = false; }
  }
  start(immediately = true) {
    this.stop();
    this.unsubscribe = live.subscribe(this.topics, () => this.tick());
    this.timer = setInterval(() => { if (!live.connected) this.tick(); }, this.ms);
    if (immediately) this.tick();
  }
  stop() {
    if (this.timer) clearInterval(this.timer);
    if (this.unsubscribe) this.unsubscribe();
    this.timer = null; this.unsubscribe = null;
  }
}

// ------------------------------------------------------------------ preferences
/* Settings of this browser / window (localStorage; the application window keeps them too). */
const PREFIX = "hexalphazero.";
export const prefs = {
  get(key, fallback = null) { try { const v = localStorage.getItem(PREFIX + key); return v === null ? fallback : JSON.parse(v); } catch { return fallback; } },
  set(key, value) { try { localStorage.setItem(PREFIX + key, JSON.stringify(value)); } catch { /* storage disabled */ } },
};

/* Expert mode shows the advanced settings and the control room; simple mode keeps the pages calm. */
export function isExpert() { return document.body.classList.contains("expert"); }
export function setExpert(on) {
  prefs.set("expert", !!on);
  document.body.classList.toggle("expert", !!on);
  window.dispatchEvent(new CustomEvent("expertchange", { detail: !!on }));
}
