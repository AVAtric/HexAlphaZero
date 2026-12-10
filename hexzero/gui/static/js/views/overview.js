/* Overview: runs, jobs and networks at a glance. */
import { fmt } from "../charts.js";
import { $, Feed, api, esc, jobSummaryHtml, pct, refreshCheckpoints, runState, store, timeAgo, views } from "../core.js";

views.overview = (() => {
  const poll = new Feed(async () => {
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
  }, ["runs", "jobs"], 4000);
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
