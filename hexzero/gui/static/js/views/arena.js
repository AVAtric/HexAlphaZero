/* Arena: matches and tournaments with Elo. */
import { barChart } from "../charts.js";
import { $, Feed, api, checkpointSize, elo, esc, pct, refreshCheckpoints, setMsg, simsLabel, store, views } from "../core.js";

views.arena = (() => {
  let initialised = false;
  const poll = new Feed(renderJobs, ["jobs"], 2000);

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
