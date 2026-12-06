/* Minimal dependency-free SVG charts: multi-series line chart with hover tooltip, bar chart. */
"use strict";

const PALETTE = ["#7c9cff", "#3dd68c", "#f5a524", "#e5484d", "#3e8ef7", "#c084fc", "#2dd4bf", "#f472b6"];

function niceTicks(min, max, count = 5, integer = false) {
  if (!isFinite(min) || !isFinite(max)) return [0, 1];
  if (min === max) { const d = Math.abs(min) * 0.1 || 1; min -= d; max += d; }
  const span = max - min, step0 = span / count, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  let step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= count) || 10 * mag;
  if (integer) step = Math.max(1, Math.round(step));
  const ticks = [];
  for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-9; v += step) ticks.push(+v.toPrecision(10));
  return ticks;
}

/** Axis tick label: as short as possible ("1" rather than "1.000"). */
function tickFmt(v) {
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return v.toExponential(1);
  return String(+v.toPrecision(6));
}

function fmt(v) {
  if (v === null || v === undefined || !isFinite(v)) return "-";
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return v.toExponential(2);
  if (a >= 100) return v.toFixed(0);
  if (a >= 10) return v.toFixed(1);
  return v.toFixed(3);
}

/**
 * series: [{name, points: [[x, y], ...], color?, dashed?}]
 * opts: {title, yMin, yMax, xLabel, height, refLines: [{y, label}]}
 */
function lineChart(container, series, opts = {}) {
  const el = typeof container === "string" ? document.getElementById(container) : container;
  el.innerHTML = "";
  const W = 380, H = opts.height || 230, m = { l: 46, r: 12, t: opts.title ? 28 : 12, b: 38 };
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` }, el);
  if (opts.title) svgEl("text", { x: m.l, y: 15, class: "legend", style: "font-size:14px;fill:#e6e9ef;font-weight:600" }, svg).textContent = opts.title;
  const all = series.flatMap(s => s.points.filter(p => p[1] !== null && isFinite(p[1])));
  if (!all.length) {
    svgEl("text", { x: W / 2, y: H / 2, "text-anchor": "middle", class: "legend" }, svg).textContent = "no data yet";
    return;
  }
  let xMin = Math.min(...all.map(p => p[0])), xMax = Math.max(...all.map(p => p[0]));
  if (xMin === xMax) { xMin -= 1; xMax += 1; }
  let yMin = opts.yMin ?? Math.min(...all.map(p => p[1])), yMax = opts.yMax ?? Math.max(...all.map(p => p[1]));
  const yt = niceTicks(yMin, yMax, 4);
  yMin = Math.min(yMin, yt[0]); yMax = Math.max(yMax, yt[yt.length - 1]);
  if (yMin === yMax) yMax = yMin + 1;
  const X = x => m.l + (x - xMin) / (xMax - xMin) * (W - m.l - m.r);
  const Y = y => H - m.b - (y - yMin) / (yMax - yMin) * (H - m.t - m.b);
  const ax = svgEl("g", { class: "axis" }, svg);
  for (const t of yt) {
    svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: "gridline" }, ax);
    svgEl("text", { x: m.l - 6, y: Y(t) + 3, "text-anchor": "end" }, ax).textContent = tickFmt(t);
  }
  const intX = all.every(p => Number.isInteger(p[0]));
  for (const t of niceTicks(xMin, xMax, 6, intX)) {
    if (t < xMin || t > xMax) continue;
    svgEl("text", { x: X(t), y: H - m.b + 14, "text-anchor": "middle" }, ax).textContent = Number.isInteger(t) ? t : fmt(t);
  }
  if (opts.xLabel) svgEl("text", { x: W - m.r, y: H - 4, "text-anchor": "end" }, ax).textContent = opts.xLabel;
  for (const ref of opts.refLines || []) {
    if (ref.y < yMin || ref.y > yMax) continue;
    svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(ref.y), y2: Y(ref.y), stroke: "#8a93a6", "stroke-dasharray": "5 4", opacity: .7 }, svg);
  }
  series.forEach((s, i) => {
    s.color = s.color || PALETTE[i % PALETTE.length];
    const pts = s.points.filter(p => p[1] !== null && isFinite(p[1]));
    if (!pts.length) return;
    const d = pts.map((p, k) => `${k ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("");
    svgEl("path", { d, class: "series", stroke: s.color, "stroke-dasharray": s.dashed ? "5 4" : "" }, svg);
    if (pts.length < 40) pts.forEach(p => svgEl("circle", { cx: X(p[0]), cy: Y(p[1]), r: 2.6, fill: s.color }, svg));
  });
  // legend
  let lx = m.l;
  if (series.length > 1) {
    series.forEach(s => {
      svgEl("rect", { x: lx, y: H - 12, width: 10, height: 3, fill: s.color }, svg);
      const t = svgEl("text", { x: lx + 14, y: H - 8, class: "legend" }, svg);
      t.textContent = s.name;
      lx += 24 + s.name.length * 7;
    });
  }
  // hover
  const hover = svgEl("g", { visibility: "hidden" }, svg);
  const vline = svgEl("line", { y1: m.t, y2: H - m.b, class: "hoverline" }, hover);
  const box = svgEl("rect", { class: "tooltip-bg", rx: 4 }, hover);
  const txt = svgEl("text", { class: "tooltip-text" }, hover);
  const xs = [...new Set(all.map(p => p[0]))].sort((a, b) => a - b);
  const overlay = svgEl("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" }, svg);
  overlay.addEventListener("mousemove", ev => {
    const pt = svg.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY;
    const p = pt.matrixTransform(svg.getScreenCTM().inverse());
    const xv = xMin + (p.x - m.l) / (W - m.l - m.r) * (xMax - xMin);
    const x = xs.reduce((a, b) => Math.abs(b - xv) < Math.abs(a - xv) ? b : a, xs[0]);
    const lines = [`${opts.xLabel || "x"} ${x}`];
    series.forEach(s => { const q = s.points.find(pp => pp[0] === x); if (q && q[1] !== null) lines.push(`${s.name}: ${fmt(q[1])}`); });
    txt.innerHTML = "";
    lines.forEach((l, k) => { const ts = svgEl("tspan", { x: 0, dy: k ? 15 : 0 }, txt); ts.textContent = l; });
    vline.setAttribute("x1", X(x)); vline.setAttribute("x2", X(x));
    const bw = Math.max(...lines.map(l => l.length)) * 7 + 14, bh = lines.length * 15 + 8;
    let bx = X(x) + 8; if (bx + bw > W) bx = X(x) - bw - 8;
    box.setAttribute("x", bx); box.setAttribute("y", m.t); box.setAttribute("width", bw); box.setAttribute("height", bh);
    txt.setAttribute("transform", `translate(${bx + 6},${m.t + 14})`);
    [...txt.children].forEach(c => c.setAttribute("x", 0));
    hover.setAttribute("visibility", "visible");
    if (opts.onHover) opts.onHover(x);
  });
  overlay.addEventListener("mouseleave", () => hover.setAttribute("visibility", "hidden"));
  if (opts.onClick) overlay.addEventListener("click", ev => {
    const pt = svg.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY;
    const p = pt.matrixTransform(svg.getScreenCTM().inverse());
    const xv = xMin + (p.x - m.l) / (W - m.l - m.r) * (xMax - xMin);
    opts.onClick(xs.reduce((a, b) => Math.abs(b - xv) < Math.abs(a - xv) ? b : a, xs[0]));
  });
}

/** Horizontal bar chart: items [{label, value}] */
function barChart(container, items, opts = {}) {
  const el = typeof container === "string" ? document.getElementById(container) : container;
  el.innerHTML = "";
  if (!items.length) return;
  const W = 460, row = 24, H = items.length * row + 24, labelW = 170;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` }, el);
  const vals = items.map(i => i.value), lo = Math.min(0, ...vals), hi = Math.max(0, ...vals);
  const X = v => labelW + (v - lo) / ((hi - lo) || 1) * (W - labelW - 50);
  svgEl("line", { x1: X(0), x2: X(0), y1: 4, y2: H - 18, stroke: "#8a93a6" }, svg);
  items.forEach((it, k) => {
    const y = 6 + k * row;
    svgEl("text", { x: labelW - 8, y: y + 13, "text-anchor": "end", class: "legend", style: "fill:#e6e9ef" }, svg).textContent = it.label;
    const x0 = X(Math.min(0, it.value)), x1 = X(Math.max(0, it.value));
    svgEl("rect", { x: x0, y, width: Math.max(1, x1 - x0), height: row - 8, rx: 3, fill: it.value >= 0 ? "#3dd68c" : "#f2555a" }, svg);
    svgEl("text", { x: x1 + 4, y: y + 13, class: "legend" }, svg).textContent = (opts.format || fmt)(it.value);
  });
}

window.charts = { lineChart, barChart, fmt, PALETTE };
