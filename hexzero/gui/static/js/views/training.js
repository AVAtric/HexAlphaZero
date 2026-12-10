/* Training: start, monitor, stop and resume runs. */
import { fmt, lineChart } from "../charts.js";
import { $, Feed, api, approx, duration, esc, pct, refreshCheckpoints, runState, setMsg, stat, store, toast, views } from "../core.js";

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
    sel.innerHTML = ok.map(c => `<option value="${esc(c.name)}">${esc(c.name)}${c.base ? " (base)" : ""}</option>`).join("");
    const pick = ok.find(c => c.name === wanted) || ok.find(c => c.name === prev) || ok.find(c => c.name === "hex7") || ok[0];
    if (!pick) return;
    sel.value = pick.name;
    if (pick.name !== prev || wanted) { $("tr-resume").checked = false; syncResume(); applyTemplate(); }
    else showTemplateInfo();
  }
  function showTemplateInfo() {
    const c = store.templates.find(c => c.name === $("tr-template").value);
    $("tr-template-info").innerHTML = c ? `${esc(c.description || "")} ${c.estimate ? `<b>${approx(c.estimate.total_hours)}</b> on this computer (${esc(c.estimate.confidence)}).` : ""}
      <a href="#templates?name=${encodeURIComponent(c.name)}">Details</a>` : "";
  }
  function applyTemplate() {
    const c = store.templates.find(c => c.name === $("tr-template").value);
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
      const r = await api.post("/api/train/start", { template: $("tr-template").value, run_name: name, resume, overrides });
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
    $("mon-summary").innerHTML = plainSummary(state, done, total, evals, ev);
    $("mon-play").hidden = !done;
    if (d.pending_device) $("mon-status").innerHTML += ` - <b>continues on ${esc(d.pending_device)} after this iteration</b>`;
    if (metrics.length !== lastMetricsLen) { lastMetricsLen = metrics.length; renderCharts(metrics); }
  }

  /** What the numbers mean, in one or two sentences for people who are not into machine learning. */
  function plainSummary(state, done, total, evals, ev) {
    if (!done) return state === "running" ? "The agent is playing its first games against itself. The first results appear after the first iteration." : "";
    const vsRollout = ev["eval/vs_rollout_score"];
    const parts = [];
    if (vsRollout !== undefined) {
      const first = evals.find(m => m["eval/vs_rollout_score"] !== undefined)["eval/vs_rollout_score"];
      const verdict = vsRollout >= 0.9 ? "clearly stronger than" : vsRollout >= 0.6 ? "stronger than" : vsRollout >= 0.4 ? "about as strong as" : "still weaker than";
      parts.push(`In its last test the agent scored <b>${pct(vsRollout)}</b> against a fixed search engine (Monte-Carlo search with random games): it is <b>${verdict}</b> that opponent`
        + (evals.length > 1 && first !== undefined ? ` (first test: ${pct(first)}).` : "."));
    } else parts.push("The first strength test comes after the next evaluation.");
    if (state === "finished") parts.push("Training is finished: press <b>Play against it</b> to try it.");
    else if (state === "running") parts.push(`${total - done} of ${total} iterations to go; you can already play against the current network.`);
    return parts.join(" ");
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

  runPoll = new Feed(async () => { await refreshRuns(); await updateMonitor(); }, ["runs"], 3000);
  logPoll = new Feed(updateLog, () => selected ? [`log:${selected}`] : [], 3000);
  let initialised = false;

  return {
    async enter(params) {
      if (!initialised) {
        initialised = true;
        $("tr-template").onchange = applyTemplate;
        $("tr-resume").onchange = syncResume;
        $("tr-start").onclick = start;
        $("mon-play").onclick = async () => {
          await refreshCheckpoints();
          const base = `runs/${selected}/checkpoints/`;
          const ckpt = [`${base}best.pt`, `${base}latest.pt`].find(p => store.checkpoints.some(c => c.path === p));
          if (ckpt) location.hash = "#play?agent=" + encodeURIComponent(ckpt);
          else toast("This run has no saved network yet.", true);
        };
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
