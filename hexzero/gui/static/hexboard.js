/* SVG Hex board. Player 1 (X, red) connects left-right, player -1 (O, blue) top-bottom.
   Cell index = row * size + col; neighbours as in hexzero/game.py. */
"use strict";

const COLS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const SVGNS = "http://www.w3.org/2000/svg";

function moveName(idx, size) {
  return COLS[idx % size] + (Math.floor(idx / size) + 1);
}

function svgEl(tag, attrs = {}, parent = null) {
  const el = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (parent) parent.appendChild(el);
  return el;
}

function hexNeighbours(idx, size) {
  const r = Math.floor(idx / size), c = idx % size, out = [];
  for (const [dr, dc] of [[-1, 0], [1, 0], [0, -1], [0, 1], [-1, 1], [1, -1]]) {
    const rr = r + dr, cc = c + dc;
    if (rr >= 0 && rr < size && cc >= 0 && cc < size) out.push(rr * size + cc);
  }
  return out;
}

/** Cells of the winning chain (the group connecting both of the winner's edges). */
function winningChain(board, size, winner) {
  if (!winner) return [];
  const coord = winner === 1 ? (i => i % size) : (i => Math.floor(i / size));
  const seen = new Set();
  for (let start = 0; start < board.length; start++) {
    if (board[start] !== winner || seen.has(start) || coord(start) !== 0) continue;
    const group = [start], stack = [start];
    seen.add(start);
    let reachesEnd = false;
    while (stack.length) {
      const cell = stack.pop();
      if (coord(cell) === size - 1) reachesEnd = true;
      for (const nb of hexNeighbours(cell, size)) {
        if (board[nb] === winner && !seen.has(nb)) { seen.add(nb); stack.push(nb); group.push(nb); }
      }
    }
    if (reachesEnd) return group;
  }
  return [];
}

function boardFromMoves(moves, size) {
  const board = new Array(size * size).fill(0);
  moves.forEach((m, i) => { board[m] = i % 2 === 0 ? 1 : -1; });
  return board;
}

/** Heat colour for a value in [0, 1] (dark -> amber -> bright yellow). */
function heatColour(v) {
  v = Math.max(0, Math.min(1, v));
  const stops = [[38, 44, 59], [120, 70, 160], [232, 98, 80], [255, 209, 102]];
  const t = v * (stops.length - 1), i = Math.min(Math.floor(t), stops.length - 2), f = t - i;
  const c = stops[i].map((a, k) => Math.round(a + (stops[i + 1][k] - a) * f));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

/** Diverging colour for a value in [-1, 1] (blue - neutral - red). */
function divergingColour(v) {
  v = Math.max(-1, Math.min(1, v));
  const neutral = [38, 44, 59], pos = [61, 214, 140], neg = [242, 85, 90];
  const target = v >= 0 ? pos : neg, f = Math.abs(v);
  const c = neutral.map((a, k) => Math.round(a + (target[k] - a) * f));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

let boardCounter = 0;

class HexBoard {
  constructor(container, size, opts = {}) {
    // Gradient ids must be unique per board: url(#id) resolves to the first element with that id in
    // the document, and Firefox does not paint a gradient that lives in a hidden (display: none) view.
    this.uid = ++boardCounter;
    this.container = typeof container === "string" ? document.getElementById(container) : container;
    this.opts = Object.assign({ coords: true, onClick: null, onHover: null, radius: 26 }, opts);
    this.setSize(size);
  }

  setSize(size) {
    this.size = size;
    this.state = { board: new Array(size * size).fill(0) };
    this._build();
  }

  center(idx) {
    const s = this.opts.radius, w = Math.sqrt(3) * s, n = this.size;
    const r = Math.floor(idx / n), c = idx % n;
    return [this.padX + (c + r / 2) * w, this.padY + r * 1.5 * s];
  }

  corner(cx, cy, deg) {
    const a = (Math.PI / 180) * deg, s = this.opts.radius;
    return [cx + s * Math.cos(a), cy + s * Math.sin(a)];
  }

  _build() {
    const n = this.size, s = this.opts.radius, w = Math.sqrt(3) * s;
    this.padX = w * 0.5 + 26;
    this.padY = s + 26;
    const width = this.padX * 2 + (n - 1) * w * 1.5;
    const height = this.padY * 2 + (n - 1) * 1.5 * s;
    this.container.innerHTML = "";
    const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}` }, this.container);
    this.svg = svg;
    const defs = svgEl("defs", {}, svg);
    this.stoneFill = {};
    for (const [player, a, b] of [[1, "#ff7a7e", "#c22f35"], [-1, "#7db5ff", "#1f63c9"]]) {
      const id = `hexboard${this.uid}-${player === 1 ? "x" : "o"}`;
      this.stoneFill[player] = `url(#${id}) ${b}`;  // solid colour as fallback paint
      const g = svgEl("radialGradient", { id, cx: "35%", cy: "30%", r: "75%" }, defs);
      svgEl("stop", { offset: "0%", "stop-color": a }, g);
      svgEl("stop", { offset: "100%", "stop-color": b }, g);
    }
    // edges
    const edges = svgEl("g", {}, svg);
    const seg = (idx, degs, cls) => {
      const [cx, cy] = this.center(idx);
      const pts = degs.map(d => this.corner(cx, cy, d).map(v => v.toFixed(1)).join(",")).join(" ");
      svgEl("polyline", { points: pts, class: cls }, edges);
    };
    for (let i = 0; i < n; i++) {
      seg(i * n, [90, 150, 210], "edge-x");                 // left column
      seg(i * n + n - 1, [270, 330, 30], "edge-x");         // right column
      seg(i, [210, 270, 330], "edge-o");                    // top row
      seg((n - 1) * n + i, [30, 90, 150], "edge-o");        // bottom row
    }
    // cells
    this.cells = [];
    const cellsG = svgEl("g", {}, svg);
    const hexPts = (cx, cy, scale = 0.97) => [30, 90, 150, 210, 270, 330].map(d => {
      const a = Math.PI / 180 * d;
      return `${(cx + s * scale * Math.cos(a)).toFixed(1)},${(cy + s * scale * Math.sin(a)).toFixed(1)}`;
    }).join(" ");
    for (let idx = 0; idx < n * n; idx++) {
      const [cx, cy] = this.center(idx);
      const g = svgEl("g", { class: "cell" }, cellsG);
      const hex = svgEl("polygon", { points: hexPts(cx, cy), class: "hex" }, g);
      const stone = svgEl("circle", { cx, cy, r: s * 0.68, visibility: "hidden" }, g);
      const mark = svgEl("circle", { cx, cy, r: s * 0.26, class: "last-mark", visibility: "hidden" }, g);
      const ring = svgEl("polygon", { points: hexPts(cx, cy, 0.8), class: "win-mark", visibility: "hidden" }, g);
      const label = svgEl("text", { x: cx, y: cy, class: "cell-label" }, g);
      const title = svgEl("title", {}, g);
      g.addEventListener("click", () => this.opts.onClick && this.opts.onClick(idx));
      g.addEventListener("mouseenter", () => this.opts.onHover && this.opts.onHover(idx));
      this.cells.push({ g, hex, stone, mark, ring, label, title });
    }
    // coordinates
    this.coordsG = svgEl("g", {}, svg);
    for (let c = 0; c < n; c++) {
      const [x, y] = this.center(c);
      svgEl("text", { x, y: y - s - 12, class: "coord" }, this.coordsG).textContent = COLS[c];
      const [x2, y2] = this.center((n - 1) * n + c);
      svgEl("text", { x: x2, y: y2 + s + 12, class: "coord" }, this.coordsG).textContent = COLS[c];
    }
    for (let r = 0; r < n; r++) {
      const [x, y] = this.center(r * n);
      svgEl("text", { x: x - w * 0.5 - 14, y, class: "coord" }, this.coordsG).textContent = r + 1;
      const [x2, y2] = this.center(r * n + n - 1);
      svgEl("text", { x: x2 + w * 0.5 + 14, y: y2, class: "coord" }, this.coordsG).textContent = r + 1;
    }
    this.render(this.state);
  }

  /**
   * state: { board, last, winner, heat: [0..1]|null, heatMode: "heat"|"diverging",
   *          labels: [string]|null, labelColours, clickable: bool, pv: [idx], tooltips: [string] }
   */
  render(state) {
    this.state = state;
    const n = this.size, board = state.board || new Array(n * n).fill(0);
    const chain = new Set(winningChain(board, n, state.winner || 0));
    const pvIndex = new Map((state.pv || []).map((m, i) => [m, i]));
    this.coordsG.setAttribute("visibility", this.opts.coords ? "visible" : "hidden");
    for (let idx = 0; idx < n * n; idx++) {
      const cell = this.cells[idx], v = board[idx];
      cell.g.classList.toggle("clickable", !!state.clickable && v === 0);
      let fill = "";
      if (v === 0 && state.heat && state.heat[idx] !== null && state.heat[idx] !== undefined) {
        fill = state.heatMode === "diverging" ? divergingColour(state.heat[idx]) : heatColour(state.heat[idx]);
      }
      cell.hex.style.fill = fill;
      const ghost = v === 0 && pvIndex.has(idx);
      const ghostPlayer = ghost ? (state.toPlay || 1) * (pvIndex.get(idx) % 2 === 0 ? 1 : -1) : 0;
      cell.stone.setAttribute("visibility", v || ghost ? "visible" : "hidden");
      const stonePlayer = (v || ghostPlayer) === 1 ? 1 : -1;
      cell.stone.setAttribute("class", stonePlayer === 1 ? "stone-x" : "stone-o");
      cell.stone.setAttribute("fill", this.stoneFill[stonePlayer]);
      cell.stone.style.opacity = ghost ? "0.42" : "";
      cell.mark.setAttribute("visibility", idx === state.last && v ? "visible" : "hidden");
      cell.ring.setAttribute("visibility", chain.has(idx) ? "visible" : "hidden");
      let text = "", cls = "cell-label", colour = "";
      if (ghost) {
        text = String(pvIndex.get(idx) + 1); cls = "pv-label"; colour = "#fff";
      } else if (state.labels && state.labels[idx]) {
        text = state.labels[idx];
        colour = (state.labelColours && state.labelColours[idx]) || (v ? "#fff" : "#e6e9ef");
      }
      cell.label.textContent = text;
      cell.label.setAttribute("class", cls);
      cell.label.style.fill = colour;
      cell.title.textContent = moveName(idx, n) + (state.tooltips && state.tooltips[idx] ? "  " + state.tooltips[idx] : "");
    }
  }

  setCoords(show) { this.opts.coords = show; this.render(this.state); }
}

window.HexBoard = HexBoard;
window.hexUtil = { moveName, boardFromMoves, winningChain, heatColour, divergingColour, COLS };
