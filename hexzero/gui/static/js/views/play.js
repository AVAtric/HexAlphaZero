/* Play against a network with live analysis. */
import { HexBoard, winningChain, boardFromMoves, moveName } from "../hexboard.js";
import { fmt, lineChart } from "../charts.js";
import { $, api, checkpointSize, clampSize, esc, fitAgent, isExpert, pct, refreshCheckpoints, sentence, setMsg, sleep, store, toast, views } from "../core.js";

views.play = (() => {
  const g = { size: 7, moves: [], mode: "human-x", agents: ["", ""], sims: 400, over: false, values: {}, analysis: null, token: 0, paused: false };
  let board, initialised = false, crBoards = null, crShown = null;

  const board_ = () => boardFromMoves(g.moves, g.size);
  const toPlay = () => (g.moves.length % 2 === 0 ? 1 : -1);
  const winner = () => {
    const b = board_();
    for (const p of [1, -1]) if (winningChain(b, g.size, p).length) return p;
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
    renderControlRoom(a ? g.analysis : shown);
  }

  /* ---------------------------------------------------------------- control room
     What the AI "thinks", inspired by the screens of the AlphaGo control room: its first intuition
     (the network's move probabilities) next to the result of the search, how its opinion developed
     while it searched, and the lines it considered. */
  function renderControlRoom(entry) {
    if (!isExpert()) return;
    const d = entry && entry.data;
    if (!d || !d.trace) {
      if (!d) { crShown = null; $("pl-control-body").innerHTML = '<div class="muted">Shown for the next position the AI searches (Expert mode adds these details to every search).</div>'; crBoards = null; }
      return;
    }
    if (crShown === d) return;  // already drawn
    crShown = d;
    const n = g.size, side = d.to_play === 1 ? "X" : "O";
    const base = boardFromMoves(g.moves.slice(0, entry.ply), n);
    const winPct = v => (50 * (v + 1)).toFixed(0) + "%";
    const switches = [];
    d.trace.forEach((t, i) => { if (i && t.best !== d.trace[i - 1].best) switches.push(`${moveName(d.trace[i - 1].best, n)} &rarr; ${moveName(t.best, n)} after ${t.simulations}`); });
    const sps = d.seconds ? Math.round(d.simulations / d.seconds) : 0;
    $("pl-control-body").innerHTML = `
      <div class="cr-boards">
        <figure><div id="cr-prior" class="cr-board"></div><figcaption>Intuition: the network alone</figcaption></figure>
        <figure><div id="cr-visits" class="cr-board"></div><figcaption>After ${d.simulations} simulations of search</figcaption></figure>
      </div>
      <div class="cr-stats">
        <div><div class="k">Win chance ${side}</div><div class="v">${winPct(d.value)}</div></div>
        <div><div class="k">Network alone</div><div class="v">${winPct(d.net_value)}</div></div>
        <div><div class="k">Positions / s</div><div class="v">${sps.toLocaleString()}</div></div>
        <div><div class="k">Tree: nodes, depth</div><div class="v">${d.tree.nodes}, ${d.tree.depth}</div></div>
      </div>
      <div id="cr-trace" class="chart small"></div>
      <div class="cr-switch">${switches.length ? "Changed its mind: " + switches.join("; ") : `Kept ${moveName(d.best, n)} as the best move throughout the search.`}</div>
      <h2 style="margin-top:12px">Lines it considered <span class="muted small-text">search / intuition / win chance</span></h2>
      ${d.lines.map(l => `<div class="cr-line"><span class="mv">${moveName(l.move, n)}</span>
        <span class="bar" title="share of the search"><div style="width:${100 * l.share}%"></div></span>
        <span class="nums" title="share of the search / network intuition / win chance">${pct(l.share)} / ${pct(l.prior)} / ${l.q === null ? "-" : winPct(l.q)}</span>
        <span class="seq">${l.line.slice(1, 7).map(m => moveName(m, n)).join(" ")}</span></div>`).join("")}`;
    crBoards = { prior: new HexBoard("cr-prior", n, { radius: 12, coords: false }), visits: new HexBoard("cr-visits", n, { radius: 12, coords: false }) };
    const top = arr => { const m = Math.max(...arr, 1e-9); return arr.map(v => v / m); };
    crBoards.prior.render({ board: base, heat: top(d.prior), toPlay: d.to_play });
    crBoards.visits.render({ board: base, heat: top(d.visits), pv: [d.best], toPlay: d.to_play });
    lineChart("cr-trace", [{ name: `win chance ${side}`, points: d.trace.map(t => [t.simulations, (t.value + 1) / 2]), color: d.to_play === 1 ? "#e5484d" : "#3e8ef7" }],
      { yMin: 0, yMax: 1, refLines: [{ y: 0.5 }], xLabel: "simulations", height: 140, title: "Opinion while searching" });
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
    const data = await api.post("/api/analyse", { player, size: g.size, moves: g.moves, simulations: sims, detail: isExpert() });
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
        window.addEventListener("expertchange", () => { crShown = null; render(); });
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
