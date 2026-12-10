/* Analysis: opening statistics and a position explorer. */
import { HexBoard, moveName, winningChain } from "../hexboard.js";
import { lineChart } from "../charts.js";
import { $, api, checkpointSize, clampSize, esc, fitAgent, pct, refreshCheckpoints, sentence, stat, store, toast, views } from "../core.js";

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
      winner: [1, -1].find(p => winningChain(exBoard, n, p).length) || 0 });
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
