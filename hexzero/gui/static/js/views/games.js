/* Game review: replay stored games move by move. */
import { HexBoard, boardFromMoves, moveName } from "../hexboard.js";
import { lineChart } from "../charts.js";
import { $, api, esc, pct, refreshCheckpoints, store, timeAgo, toast, views } from "../core.js";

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
