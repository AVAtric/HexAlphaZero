/* Overview: runs, jobs and networks at a glance. */
import { fmt } from "../charts.js";
import { $, Feed, api, esc, jobSummaryHtml, pct, prefs, refreshCheckpoints, runState, store, timeAgo, views } from "../core.js";

views.overview = (() => {
  let userTemplates = [];

  /** Query string that opens Play with the best (else the latest) network of a run. */
  function playable(run) {
    const base = `runs/${run}/checkpoints/`;
    const path = [`${base}best.pt`, `${base}latest.pt`].find(p => store.checkpoints.some(c => c.path === p));
    return path ? "?agent=" + encodeURIComponent(path) : "";
  }

  /** The getting-started guide: template, training, playing; each step shows whether it is done. */
  function renderGuide() {
    const hidden = prefs.get("guide-hidden", false);
    $("ov-guide").hidden = hidden;
    $("ov-guide-show").hidden = !hidden;
    if (hidden) return;
    const runs = store.runs || [];
    const trained = runs.filter(r => r.completed > 0).sort((a, b) => (b.status.updated || b.modified) - (a.status.updated || a.modified));
    const running = runs.find(r => ["running", "active"].includes(runState(r)));
    const newest = userTemplates[0];
    const steps = [
      { done: userTemplates.length > 0, title: "Plan your agent",
        text: "Answer four questions: goal, board size, how long the computer may train, and which device. The wizard chooses every setting, explains it and estimates the training time on this computer.",
        action: `<a class="button primary small" href="#templates?wizard">Open the wizard</a>` + (newest ? ` <span class="muted">Last: ${esc(newest.name)}</span>` : "") },
      { done: trained.length > 0 && !running, title: "Train it",
        text: running ? `<b>${esc(running.name)}</b> is training: iteration ${running.completed} of ${running.iterations}. It keeps running when you close HexAlphaZero.`
          : "Start the training. It runs in the background, also when HexAlphaZero is closed, and can be stopped and resumed at any time.",
        action: running ? `<a class="button small" href="#training?run=${encodeURIComponent(running.name)}">Watch the training</a>`
          : `<a class="button ${newest ? "primary " : ""}small" href="#training${newest ? "?template=" + encodeURIComponent(newest.name) : ""}">Go to Training</a>` },
      { done: false, title: "Play against it",
        text: trained.length ? `Your agent <b>${esc(trained[0].name)}</b> is ready${running && running.name === trained[0].name ? " (and still improving)" : ""}. Play against it, or let it play other networks in the Arena.`
          : "As soon as the first training iteration is done, you can play against your agent. Until then, try the pretrained 7x7 network.",
        action: trained.length ? `<a class="button primary small" href="#play${playable(trained[0].name)}">Play</a>`
          : `<a class="button small" href="#play">Play the pretrained network</a>` },
    ];
    const current = steps.findIndex(s => !s.done);
    $("ov-guide-steps").innerHTML = steps.map((s, i) => `<li class="${s.done ? "done" : ""} ${i === current ? "current" : ""}">
      <div><span class="num">${s.done ? "&#10003;" : i + 1}</span><span class="title">${s.title}</span></div><p>${s.text}</p>${s.action}</li>`).join("");
  }

  const poll = new Feed(async () => {
    try {
      const [runs, jobs] = await Promise.all([api.get("/api/runs"), api.get("/api/jobs")]);
      store.runs = runs;
      renderGuide();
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
  }, ["runs", "jobs"], 4000);
  return {
    enter() {
      $("ov-guide-hide").onclick = () => { prefs.set("guide-hidden", true); renderGuide(); };
      $("ov-guide-show").onclick = ev => { ev.preventDefault(); prefs.set("guide-hidden", false); renderGuide(); };
      api.get("/api/templates").then(r => {
        userTemplates = r.templates.filter(t => !t.base && !t.legacy && !t.error).sort((a, b) => b.modified - a.modified);
        renderGuide();
      }).catch(() => {});
      poll.start();
      refreshCheckpoints().then(() => {
        const rows = store.checkpoints.map(c => `<tr><td>${esc(c.label)}</td><td class="num">${c.board_size ?? "-"}</td><td class="num">${c.iteration ?? "-"}</td>
          <td>${c.model ? `${c.model.blocks} x ${c.model.channels}` : "-"}</td><td>${timeAgo(c.modified)}</td>
          <td><button class="small" data-play="${esc(c.path)}">Play</button></td></tr>`).join("");
        $("ov-ckpts").innerHTML = store.checkpoints.length
          ? `<table><tr><th>Network</th><th class="num">Board</th><th class="num">Iteration</th><th>Blocks x channels</th><th>Saved</th><th></th></tr>${rows}</table>`
          : '<div class="empty">No checkpoints yet.</div>';
        renderGuide();
        $("ov-ckpts").querySelectorAll("button[data-play]").forEach(b => b.onclick = () => { location.hash = "#play?agent=" + encodeURIComponent(b.dataset.play); });
      });
    },
    leave() { poll.stop(); },
  };
})();
