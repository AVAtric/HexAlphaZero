/* Templates: list, editor, wizard and what the software learned. */
import { $, Feed, api, approx, clampSize, duration, esc, hours, setMsg, stat, store, toast, views } from "../core.js";

views.templates = (() => {
  let schema = null, list = [], selected = null, mode = "detail", learning = null, liveTimer = null, liveToken = 0;
  let editor = null;  // { name, isNew, values, original, description, adaptive, tab, showAll, text }
  let wiz = null;     // { step, answers, result }
  const getv = (obj, key) => key.split(".").reduce((o, k) => (o == null ? undefined : o[k]), obj);
  const setv = (obj, key, v) => { const p = key.split("."); let o = obj; for (const k of p.slice(0, -1)) o = o[k]; o[p[p.length - 1]] = v; };
  const clone = o => JSON.parse(JSON.stringify(o));
  const show = v => typeof v === "number" ? (Number.isInteger(v) ? v.toLocaleString() : String(+v.toPrecision(4))) : esc(String(v));
  const fixText = fix => Object.entries(fix || {}).map(([k, v]) => `${k} = ${show(v)}`).join(", ");
  const SIZE_TEXT = {
    5: "Learned in minutes; good to see AlphaZero work end to end.",
    7: "Recommended start. Strong play within an hour or two on a modern CPU or Mac.",
    9: "Much deeper game. Needs a GPU or a long time on a CPU (many hours).",
    11: "Classic tournament size. GPU and a day or more.",
    13: "Very demanding: a strong GPU and several days.",
  };

  async function loadSchema() { if (!schema) schema = await api.get("/api/templates/schema"); }
  const current = () => list.find(t => t.name === selected);
  function uniqueName(base) {
    const clean = String(base).replace(/[^A-Za-z0-9_-]/g, "-").replace(/^[-_]+/, "").slice(0, 34) || "template";
    let name = clean, i = 2;
    while (list.some(t => t.name === name)) name = `${clean}-${i++}`;
    return name;
  }

  // ------------------------------------------------------------ list + learning panel
  async function refresh() {
    let d;
    try { d = await api.get("/api/templates"); } catch (e) { $("tp-list").innerHTML = `<div class="empty">${esc(e.message)}</div>`; return; }
    list = d.templates; store.templates = list;
    if (d.adapted_now && d.adapted_now.length) toast(`${d.adapted_now.length} template setting(s) adapted from what was learned (see the change history)`);
    if (!selected || !list.some(t => t.name === selected)) selected = (list.find(t => t.name === "hex7") || list[0] || {}).name;
    renderList();
    if (mode === "detail") renderDetail();
  }

  function pills(t) {
    const p = [];
    if (t.base) p.push('<span class="pill base" title="ships with HexAlphaZero; read-only">base</span>');
    if (t.legacy) p.push('<span class="pill" title="stored in the old configs/ folder; copy it to edit">old folder</span>');
    if (t.adaptive) p.push('<span class="pill adaptive" title="the software may apply certain findings to this template">adaptive</span>');
    if (t.in_use_by && t.in_use_by.length) p.push(`<span class="pill inuse" title="used by ${esc(t.in_use_by.join(", "))}">in use</span>`);
    const warn = (t.checks || []).filter(c => c.severity === "warning").length;
    if (warn) p.push(`<span class="pill warning">${warn} warning${warn > 1 ? "s" : ""}</span>`);
    if (t.error) p.push('<span class="pill error">error</span>');
    return `<span class="pills">${p.join("")}</span>`;
  }

  function renderList() {
    $("tp-list").innerHTML = list.map(t => {
      const v = t.values;
      const sub = t.error ? `<span class="msg error">${esc(t.error)}</span>`
        : `${v.game.board_size}x${v.game.board_size} - net ${v.model.blocks}x${v.model.channels} - ${v.mcts.num_simulations} sims - ${v.train.iterations} iterations - ${approx(t.estimate.total_hours)}`;
      return `<div class="item ${t.name === selected && mode === "detail" ? "selected" : ""}" data-name="${esc(t.name)}"><div style="flex:1;min-width:0">
        <div class="row spread"><span class="title">${esc(t.name)}</span>${pills(t)}</div><div class="sub">${sub}</div></div></div>`;
    }).join("") || '<div class="empty">No templates yet.</div>';
    $("tp-list").querySelectorAll(".item").forEach(el => el.onclick = () => {
      if (mode !== "detail" && !confirm("Discard the unsaved template?")) return;
      selected = el.dataset.name; mode = "detail"; renderList(); renderDetail();
    });
  }

  async function refreshLearning() {
    try { learning = await api.get("/api/learning"); } catch (e) { $("tp-learn-summary").textContent = e.message; return; }
    const sp = learning.speed, measured = [];
    if (sp.selfplay.source === "measured") measured.push(`self-play with worker processes (${sp.selfplay.samples} run(s))`);
    for (const [dev, m] of Object.entries(sp.inprocess)) measured.push(`in-process self-play on ${esc(dev)} (${m.samples} iterations)`);
    for (const [dev, m] of Object.entries(sp.train)) if (m.samples) measured.push(`training steps on ${esc(dev)} (${m.samples} iterations)`);
    if (sp.eval_cost.samples) measured.push(`evaluation cost (${sp.eval_cost.samples} run(s))`);
    const sizes = Object.keys(sp.length_ratio.by_size);
    if (sizes.length) measured.push(`game length on ${sizes.map(n => n + "x" + n).join(", ")}`);
    $("tp-learn-summary").innerHTML = `Learned from <b>${learning.runs_analysed}</b> run(s) with <b>${learning.iterations_analysed.toLocaleString()}</b> iterations
      (this computer: ${esc(learning.machine)}). ${measured.length ? "Measured here: " + measured.join(", ") + "." : "Nothing measured yet: estimates use defaults from a reference machine."}`;
    $("tp-auto").checked = !!learning.settings.auto_adapt;
    $("tp-insights").innerHTML = learning.insights.length ? learning.insights.map(i => `<div class="insight">
        <span class="pill ${i.confidence}">${i.confidence}</span><div class="title">${esc(i.title)}</div><div class="detail">${esc(i.detail)}</div></div>`).join("")
      : '<div class="empty">No findings yet. Every finished iteration adds evidence: train a few runs and the software starts to learn.</div>';
    const changes = learning.changes || [];
    $("tp-changes").innerHTML = changes.length ? changes.map(c => `<div class="insight">
        <div class="row spread"><span><b>${esc(c.template)}</b> <span class="muted small-text">${new Date(c.time * 1000).toLocaleString()} - ${esc(c.source)}</span></span>
        ${c.reverted ? '<span class="pill">reverted</span>' : `<button class="small" data-revert="${esc(c.id)}">Revert</button>`}</div>
        <div class="detail">${Object.keys(c.after).map(k => `<code>${esc(k)}</code> ${show(c.before[k])} &rarr; ${show(c.after[k])}`).join(", ")}${c.reason ? " - " + esc(c.reason) : ""}</div></div>`).join("")
      : '<div class="empty">No changes yet.</div>';
    $("tp-changes").querySelectorAll("button[data-revert]").forEach(b => b.onclick = async () => {
      try { const r = await api.post(`/api/learning/revert/${encodeURIComponent(b.dataset.revert)}`); toast(Object.keys(r.restored).length ? "Change reverted" : "Marked as reverted (the values had been changed since)"); }
      catch (e) { return toast(e.message, true); }
      await refresh(); refreshLearning();
    });
    if (learning.adapted_now && learning.adapted_now.length) refresh();
  }

  // ------------------------------------------------------------ estimate + checks blocks
  function estimateHtml(e) {
    if (!e) return "";
    const parts = [["self-play", e.selfplay_s, "var(--o)"], ["training", e.train_s, "var(--x)"],
      ["evaluation", e.eval_amortised_s, "var(--warn)"], ["overhead", e.overhead_s, "var(--muted)"]];
    const total = parts.reduce((a, p) => a + p[1], 0) || 1;
    return `<div class="stats">
        ${stat("Per iteration", duration(e.iteration_s))}${stat("Total", approx(e.total_hours))}
        ${stat("Likely range", `${hours(e.range_hours[0])} - ${hours(e.range_hours[1])}`)}${stat("Basis", esc(e.confidence))}
        ${stat("Samples / iteration", Math.round(e.samples_per_iteration).toLocaleString())}${stat("Training steps", e.steps_per_iteration.toLocaleString())}
        ${stat("Self-play", e.workers ? `${e.workers} CPU workers` : `in-process (${esc(e.device)})`)}${stat("Training device", esc(e.device))}
      </div>
      <div class="bar-split">${parts.map(p => `<div style="width:${100 * p[1] / total}%;background:${p[2]}" title="${p[0]}: ${duration(p[1])}"></div>`).join("")}</div>
      <div class="legend-row">${parts.map(p => `<span><i style="background:${p[2]}"></i>${p[0]} ${duration(p[1])}</span>`).join("")}</div>
      ${e.notes.map(n => `<p class="muted small-text">${esc(n)}</p>`).join("")}`;
  }

  function checksHtml(checks, canApply) {
    if (!checks || !checks.length) return '<div class="empty">No problems found.</div>';
    return checks.map((c, i) => `<div class="check-item"><span class="pill ${c.severity}">${c.severity === "learned" ? "learned (" + esc(c.source) + ")" : c.severity}</span>
      <div class="text">${esc(c.message)}${c.fix ? `<div class="fix">suggested: ${esc(fixText(c.fix))}</div>` : ""}</div>
      ${c.fix && canApply ? `<button class="small" data-fix="${i}">Apply</button>` : ""}</div>`).join("");
  }

  // ------------------------------------------------------------ detail
  function renderDetail() {
    const t = current();
    if (!t) { $("tp-main").innerHTML = '<div class="card"><div class="empty">Select a template or create a new one.</div></div>'; return; }
    const inUse = t.in_use_by && t.in_use_by.length;
    const delTitle = t.base ? "base templates cannot be deleted" : inUse ? `in use by ${t.in_use_by.join(", ")}` : "delete this template";
    let html = `<div class="card"><div class="row spread"><div><h1 style="font-size:20px">${esc(t.name)}</h1>${pills(t)}</div>
      <div class="row">${t.error ? "" : '<button class="primary" id="td-train">Train with this template</button>'}
        ${!t.read_only && !t.error ? '<button id="td-edit">Edit</button>' : ""}${t.error ? "" : '<button id="td-copy">Copy</button>'}
        <button class="danger" id="td-delete" ${t.deletable ? "" : "disabled"} title="${esc(delTitle)}">Delete</button></div></div>
      <div class="row" id="td-copy-row" hidden style="margin-top:10px"><input id="td-copy-name" style="max-width:260px" placeholder="name of the copy">
        <button class="primary" id="td-copy-ok">Create copy</button><button id="td-copy-cancel">Cancel</button></div>
      <p>${esc(t.description || "")}</p>
      ${t.read_only ? `<p class="muted small-text">${t.base ? "Base template: read-only so it stays a reliable reference. Copy it to change values." : "In the old configs/ folder: copy it to edit it."}</p>` : ""}
      ${inUse ? `<p class="muted small-text">Used by the running run(s) ${esc(t.in_use_by.join(", "))}: it cannot be deleted or adapted until they end. Changes do not affect a running run.</p>` : ""}
      ${t.copied_from ? `<p class="muted small-text">Copied from ${esc(t.copied_from)}${t.created ? " on " + esc(t.created) : ""}.</p>` : ""}
      ${t.error ? `<p class="msg error">${esc(t.error)}</p>` : ""}</div>`;
    if (!t.error) {
      html += `<div class="card"><h2>Estimated time on this computer</h2>${estimateHtml(t.estimate)}</div>
        <div class="card"><h2>Checks and suggestions</h2><div id="td-checks">${checksHtml(t.checks, !t.read_only && !inUse)}</div>
        ${t.read_only && t.checks.some(c => c.fix) ? '<p class="muted small-text">Copy the template to apply suggestions.</p>' : ""}</div>
        <div class="card"><h2>Settings</h2>${settingsHtml(t.values)}</div>`;
      if (t.adaptations && t.adaptations.length) {
        html += `<div class="card"><h2>Changes to this template</h2>${t.adaptations.slice().reverse().map(c => `<div class="small-text" style="margin-bottom:6px">
          ${new Date(c.time * 1000).toLocaleString()} - ${esc(c.source)}${c.reverted ? " (reverted)" : ""}: ${Object.keys(c.after).map(k => `<code>${esc(k)}</code> ${show(c.before[k])} &rarr; ${show(c.after[k])}`).join(", ")}</div>`).join("")}</div>`;
      }
    }
    $("tp-main").innerHTML = html;
    const on = (id, fn) => { const el = $(id); if (el) el.onclick = fn; };
    on("td-train", () => { location.hash = "#training?template=" + encodeURIComponent(t.name); });
    on("td-edit", () => openEditor(t, false));
    on("td-copy", () => { $("td-copy-row").hidden = false; $("td-copy-name").value = uniqueName(t.name + "-copy"); $("td-copy-name").select(); });
    on("td-copy-cancel", () => { $("td-copy-row").hidden = true; });
    on("td-copy-ok", async () => {
      try { const r = await api.post(`/api/templates/${encodeURIComponent(t.name)}/copy`, { new_name: $("td-copy-name").value.trim() }); selected = r.name; toast(`Copied to "${r.name}"`); }
      catch (e) { return toast(e.message, true); }
      refresh();
    });
    on("td-delete", async () => {
      if (!confirm(`Delete template "${t.name}"? The file templates/${t.name}.toml is removed. Runs started from it are not affected.`)) return;
      try { await api.del(`/api/templates/${encodeURIComponent(t.name)}`); toast(`Template "${t.name}" deleted`); selected = null; }
      catch (e) { return toast(e.message, true); }
      refresh();
    });
    $("tp-main").querySelectorAll("button[data-fix]").forEach(b => b.onclick = async () => {
      const c = t.checks[+b.dataset.fix];
      try { await api.post(`/api/templates/${encodeURIComponent(t.name)}/apply`, { changes: c.fix, reason: c.message.slice(0, 200), insight: c.severity === "learned" ? c.id : null }); toast("Applied: " + fixText(c.fix)); }
      catch (e) { return toast(e.message, true); }
      await refresh(); refreshLearning();
    });
  }

  function settingsHtml(values) {
    if (!schema) return "";
    const rows = schema.fields.filter(f => f.level === "basic");
    const defaults = Object.fromEntries(schema.fields.map(f => [f.key, f.default]));
    const changed = schema.fields.filter(f => f.level !== "basic" && getv(values, f.key) !== defaults[f.key]);
    return `<div class="kv">${rows.map(f => `<span class="k" title="${esc(f.help)}">${esc(f.label)}</span><span>${show(getv(values, f.key))}</span>`).join("")}</div>
      ${changed.length ? `<details style="margin-top:10px"><summary class="muted small-text">${changed.length} advanced setting(s) differ from the defaults</summary>
        <div class="kv" style="margin-top:8px">${changed.map(f => `<span class="k" title="${esc(f.help)}">${esc(f.label)}</span><span>${show(getv(values, f.key))} <span class="muted small-text">(default ${show(defaults[f.key])})</span></span>`).join("")}</div></details>` : ""}`;
  }

  // ------------------------------------------------------------ editor
  function schemaDefaults() {
    const out = {};
    for (const f of schema.fields) {
      const p = f.key.split("."); let o = out;
      for (const k of p.slice(0, -1)) o = o[k] = o[k] || {};
      o[p[p.length - 1]] = f.default;
    }
    return out;
  }

  function openEditor(t, isNew, values, extra = {}) {
    values = values || (t && t.values) || schemaDefaults();
    editor = {
      name: isNew ? uniqueName(extra.name || (t ? t.name + "-copy" : "my-template")) : t.name, isNew,
      values: clone(values), original: clone(values),
      description: extra.description !== undefined ? extra.description : (t && !t.base ? t.description || "" : ""),
      adaptive: t && !isNew ? !!t.adaptive : true, tab: "form", showAll: false, text: t && !isNew ? t.text : "", wizard: extra.wizard || null,
    };
    if (isNew) editor.values.run_name = editor.name;
    mode = "editor"; renderList(); renderEditor();
  }

  function fieldHtml(f) {
    const v = getv(editor.values, f.key), id = "tpf-" + f.key.replace(/\./g, "-");
    const changed = v !== getv(editor.original, f.key) ? "changed" : "";
    let input;
    if (f.type === "bool") input = `<input type="checkbox" id="${id}" data-key="${f.key}" ${v ? "checked" : ""}>`;
    else if (f.type === "choice") input = `<select id="${id}" data-key="${f.key}">${f.choices.map(c => `<option ${c === v ? "selected" : ""}>${esc(c)}</option>`).join("")}</select>`;
    else if (f.type === "int" || f.type === "float") input = `<input type="number" id="${id}" data-key="${f.key}" value="${esc(v)}" ${f.min !== undefined ? `min="${f.min}"` : ""} ${f.max !== undefined ? `max="${f.max}"` : ""} step="${f.step !== undefined ? f.step : (f.type === "int" ? 1 : "any")}">`;
    else input = `<input id="${id}" data-key="${f.key}" value="${esc(v)}">`;
    return `<label class="${changed}" for="${id}"><span>${esc(f.label)}${f.unit ? ` <span class="muted">(${esc(f.unit)})</span>` : ""}</span>${input}<div class="field-help">${esc(f.help)}</div></label>`;
  }

  function renderEditor() {
    const e = editor;
    const sections = [...new Set(schema.fields.map(f => f.section))];
    const formHtml = sections.map(sec => {
      const fields = schema.fields.filter(f => f.section === sec && (e.showAll || f.level === "basic") && !(f.key === "run_name" && e.isNew));
      if (!fields.length) return "";
      return `<fieldset><legend>${esc(fields[0].section_label)}</legend><div class="field-grid">${fields.map(fieldHtml).join("")}</div></fieldset>`;
    }).join("");
    const advanced = schema.fields.filter(f => f.level !== "basic").length;
    $("tp-main").innerHTML = `<div class="card">
        <div class="row spread"><h1 style="font-size:20px">${e.isNew ? "New template" : "Edit " + esc(e.name)}</h1>
          <div class="row"><button class="primary" id="te-save">${e.isNew ? "Create template" : "Save"}</button><button id="te-cancel">Cancel</button></div></div>
        <div class="msg" id="te-msg"></div>
        ${e.isNew ? `<label>Name <span class="muted">(letters, digits, - and _; also the default run name)</span><input id="te-name" value="${esc(e.name)}"></label>` : ""}
        <label>Description<textarea id="te-desc" rows="2" style="font-family:inherit;font-size:13px">${esc(e.description)}</textarea></label>
        <label class="check"><input type="checkbox" id="te-adaptive" ${e.adaptive ? "checked" : ""}> Adaptive: the software may change values here when its evidence is certain (logged, can be reverted)</label>
      </div>
      <div class="card">
        <div class="tabs"><button id="te-tab-form" class="${e.tab === "form" ? "active" : ""}">Form</button>
          ${e.isNew ? "" : `<button id="te-tab-toml" class="${e.tab === "toml" ? "active" : ""}">TOML file</button>`}
          <span style="flex:1"></span>${e.tab === "form" ? `<button id="te-all">${e.showAll ? "Show basic settings only" : `Show all settings (+${advanced})`}</button>` : ""}</div>
        ${e.tab === "form" ? formHtml : `<p class="muted small-text">The file as stored in templates/${esc(e.name)}.toml. It is checked before saving; comments are kept.</p>
          <textarea id="te-text" rows="28">${esc(e.text)}</textarea>`}
      </div>
      <div class="card" id="te-live-card"><h2>Estimate and checks (updates while you edit)</h2><div id="te-live"></div></div>`;
    $("te-save").onclick = save;
    $("te-cancel").onclick = () => { editor = null; mode = "detail"; renderList(); renderDetail(); };
    $("te-desc").oninput = ev => { e.description = ev.target.value; };
    $("te-adaptive").onchange = ev => { e.adaptive = ev.target.checked; };
    if (e.isNew) $("te-name").oninput = ev => { e.name = ev.target.value.trim(); setv(e.values, "run_name", e.name); };
    $("te-tab-form").onclick = () => { e.tab = "form"; renderEditor(); };
    if ($("te-tab-toml")) $("te-tab-toml").onclick = () => { e.tab = "toml"; renderEditor(); };
    if ($("te-all")) $("te-all").onclick = () => { e.showAll = !e.showAll; renderEditor(); };
    if ($("te-text")) { $("te-text").oninput = ev => { e.text = ev.target.value; }; $("te-live-card").hidden = true; }
    $("tp-main").querySelectorAll("[data-key]").forEach(el => {
      const f = schema.fields.find(x => x.key === el.dataset.key);
      el.addEventListener(el.type === "checkbox" || el.tagName === "SELECT" ? "change" : "input", () => {
        let v = el.type === "checkbox" ? el.checked : el.value;
        if (f.type === "int") v = el.value === "" ? NaN : parseInt(el.value, 10);
        if (f.type === "float") v = el.value === "" ? NaN : parseFloat(el.value);
        setv(e.values, f.key, (typeof v === "number" && !isFinite(v)) ? el.value : v);
        el.closest("label").classList.toggle("changed", getv(e.values, f.key) !== getv(e.original, f.key));
        scheduleLive();
      });
    });
    if (e.tab === "form") scheduleLive(0);
  }

  function scheduleLive(ms = 350) {
    clearTimeout(liveTimer);
    liveTimer = setTimeout(async () => {
      const token = ++liveToken;
      let r;
      try { r = await api.post("/api/templates/evaluate", { values: editor.values }); } catch (err) { r = { error: err.message }; }
      if (token !== liveToken || !editor || !$("te-live")) return;
      if (r.error) { $("te-live").innerHTML = `<p class="msg error">${esc(r.error)}</p>`; return; }
      $("te-live").innerHTML = estimateHtml(r.estimate) + `<h2 style="margin-top:14px">Checks</h2>` + checksHtml(r.checks, true);
      $("te-live").querySelectorAll("button[data-fix]").forEach(b => b.onclick = () => {
        for (const [k, v] of Object.entries(r.checks[+b.dataset.fix].fix)) setv(editor.values, k, v);
        renderEditor();
      });
    }, ms);
  }

  async function save() {
    const e = editor;
    $("te-save").disabled = true;
    try {
      let r;
      if (e.isNew) r = await api.post("/api/templates", { name: e.name, values: e.values, description: e.description, adaptive: e.adaptive, wizard: e.wizard });
      else if (e.tab === "toml") r = await api.put(`/api/templates/${encodeURIComponent(e.name)}`, { text: e.text });
      else r = await api.put(`/api/templates/${encodeURIComponent(e.name)}`, { values: e.values, description: e.description, adaptive: e.adaptive });
      toast(`Template "${r.name}" saved`);
      selected = r.name; editor = null; mode = "detail";
      await refresh();
    } catch (err) { setMsg("te-msg", err.message, "error"); }
    finally { if ($("te-save")) $("te-save").disabled = false; }
  }

  // ------------------------------------------------------------ wizard
  function openWizard() {
    wiz = { step: 0, answers: { goal: "casual", board_size: 7, hours: 2, device: "auto" }, result: null };
    mode = "wizard"; renderList(); renderWizard();
  }

  function renderWizard() {
    const a = wiz.answers, hw = (learning && learning.hardware) || {};
    const steps = ["Goal", "Board size", "Time and hardware", "Review"];
    let body = "";
    if (wiz.step === 0) {
      const extra = {
        test: "Runs a few tiny iterations. Use it to check that your installation and computer work.",
        casual: "A smaller network that learns quickly. Good for a first real agent.",
        strong: "The full network for the board size. Uses all the time you give it.",
      };
      body = `<p>What do you want to achieve? The wizard chooses all technical settings for you and explains each of them.</p>
        <div class="choice-grid">${Object.entries(schema.goals).map(([k, text]) => `<button class="choice ${a.goal === k ? "active" : ""}" data-goal="${k}">
          <b>${esc(text.split(":")[0].split(" (")[0])}</b><span>${esc(extra[k])}</span></button>`).join("")}</div>`;
    } else if (wiz.step === 1) {
      body = `<p>Which board size? Larger boards are harder and need much more computation.</p>
        <div class="choice-grid">${[5, 7, 9, 11, 13].map(n => `<button class="choice ${a.board_size === n ? "active" : ""}" data-size="${n}"><b>${n}x${n}</b><span>${SIZE_TEXT[n]}</span></button>`).join("")}</div>
        <label style="max-width:220px">Other size (3 to 19)<input type="number" id="wz-size" min="3" max="19" value="${a.board_size}"></label>
        ${a.board_size >= 9 && !hw.cuda && !hw.mps ? '<p class="msg error">No GPU found on this computer: 7x7 is a much better choice.</p>' : ""}`;
    } else if (wiz.step === 2) {
      const devs = ["auto", ...store.devices];
      body = `<p>How much time can the computer train? The wizard fits the number of iterations to this budget, using the speed it measured on this computer.
        You can stop and resume training at any time.</p>
        <div class="row" style="margin-bottom:10px">${[[0.25, "15 min"], [1, "1 h"], [2, "2 h"], [4, "4 h"], [8, "8 h"], [24, "1 day"], [72, "3 days"]].map(([h, l]) =>
          `<button class="small ${+a.hours === h ? "primary" : ""}" data-hours="${h}">${l}</button>`).join("")}</div>
        <label style="max-width:220px">Hours<input type="number" id="wz-hours" min="0.05" step="0.25" value="${a.hours}"></label>
        <label style="max-width:320px">Training device<select id="wz-device">${devs.map(d => `<option ${d === a.device ? "selected" : ""}>${d}</option>`).join("")}</select></label>
        <p class="muted small-text">This computer: ${hw.cpus || "?"} CPU cores${hw.mps ? ", Apple GPU (mps)" : ""}${hw.cuda ? ", NVIDIA GPU " + esc(hw.cuda_name || "") : ""}.
          'auto' trains on the GPU if there is one; self-play runs on ${hw.cuda ? "the GPU" : (hw.auto_workers || "several") + " CPU worker processes"}.
          ${learning && learning.insights.some(i => i.kind === "train-device" && i.confidence === "certain") ? "The software measured which device trains faster here and uses it." : ""}</p>`;
    } else {
      const r = wiz.result;
      if (!r) body = '<div class="empty">Calculating...</div>';
      else body = `<div class="form-grid"><label>Name<input id="wz-name" value="${esc(r.name)}"></label>
          <label>Description<input id="wz-desc" value="${esc(r.description)}"></label></div>
        ${r.notes.map(n => `<p>${esc(n)}</p>`).join("")}
        <h2>Expected time</h2>${estimateHtml(r.estimate)}
        ${r.learned.length ? `<h2 style="margin-top:14px">Applied from what the software learned</h2><ul class="why">${r.learned.map(l => `<li><b>${esc(l.title)}</b>: ${esc(fixText(l.changes))}<br><span class="muted small-text">${esc(l.detail)}</span></li>`).join("")}</ul>` : ""}
        <h2 style="margin-top:14px">Why these settings</h2><ul class="why">${Object.entries(r.why).map(([k, text]) => `<li><code>${esc(k)} = ${show(getv(r.values, k))}</code> ${esc(text)}</li>`).join("")}</ul>
        <h2 style="margin-top:14px">Checks</h2>${checksHtml(r.checks, false)}
        <p class="muted small-text">All other values use proven defaults. "Adjust in the editor" shows every setting with an explanation.</p>`;
    }
    $("tp-main").innerHTML = `<div class="card">
      <div class="row spread"><h1 style="font-size:20px">Template wizard</h1><button id="wz-cancel">Cancel</button></div>
      <div class="steps">${steps.map((s, i) => `<span class="${i === wiz.step ? "active" : ""}">${i + 1}. ${s}</span>`).join("")}</div>
      ${body}<div class="msg" id="wz-msg"></div>
      <div class="row" style="margin-top:14px">${wiz.step > 0 ? '<button id="wz-back">Back</button>' : ""}
        ${wiz.step < 3 ? '<button class="primary" id="wz-next">Next</button>'
          : wiz.result ? '<button class="primary" id="wz-create">Create template</button><button id="wz-create-train">Create and start training</button><button id="wz-edit">Adjust in the editor</button>' : ""}</div></div>`;
    const on = (id, fn) => { const el = $(id); if (el) el.onclick = fn; };
    on("wz-cancel", () => { wiz = null; mode = "detail"; renderList(); renderDetail(); });
    on("wz-back", () => { wiz.step--; renderWizard(); });
    on("wz-next", async () => {
      if (wiz.step === 1) a.board_size = clampSize($("wz-size").value);
      if (wiz.step === 2) { a.hours = Math.max(0.05, +$("wz-hours").value || 2); a.device = $("wz-device").value; }
      wiz.step++;
      if (wiz.step === 3) { wiz.result = null; renderWizard(); await generate(); }
      else renderWizard();
    });
    $("tp-main").querySelectorAll("[data-goal]").forEach(b => b.onclick = () => { a.goal = b.dataset.goal; renderWizard(); });
    $("tp-main").querySelectorAll("[data-size]").forEach(b => b.onclick = () => { a.board_size = +b.dataset.size; renderWizard(); });
    $("tp-main").querySelectorAll("[data-hours]").forEach(b => b.onclick = () => { a.hours = +b.dataset.hours; renderWizard(); });
    const finish = async train => {
      const r = wiz.result, name = $("wz-name").value.trim();
      const values = clone(r.values); values.run_name = name;
      try { await api.post("/api/templates", { name, values, description: $("wz-desc").value, adaptive: true, wizard: a }); }
      catch (e) { return setMsg("wz-msg", e.message, "error"); }
      toast(`Template "${name}" created`);
      selected = name; wiz = null; mode = "detail";
      await refresh();
      if (train) location.hash = "#training?template=" + encodeURIComponent(name);
    };
    on("wz-create", () => finish(false));
    on("wz-create-train", () => finish(true));
    on("wz-edit", () => {
      const r = wiz.result;
      openEditor(null, true, r.values, { name: $("wz-name").value.trim(), description: $("wz-desc").value, wizard: a });
    });
  }

  async function generate() {
    try {
      const r = await api.post("/api/templates/wizard", wiz.answers);
      r.name = uniqueName(r.name);
      r.values.run_name = r.name;
      if (wiz && wiz.step === 3) { wiz.result = r; renderWizard(); }
    } catch (e) { setMsg("wz-msg", e.message, "error"); }
  }

  // keep "in use", estimates and findings current while the page is open (not while editing)
  const poll = new Feed(async () => {
    const copying = $("td-copy-row") && !$("td-copy-row").hidden;
    if (mode === "detail" && !copying && !document.hidden) { await refresh(); await refreshLearning(); }
  }, ["templates", "runs"], 15000);
  let initialised = false;
  return {
    leave() { poll.stop(); },
    async enter(params) {
      poll.stop();
      if (!initialised) {
        initialised = true;
        $("tp-wizard").onclick = () => { if (mode === "detail" || confirm("Discard the unsaved template?")) openWizard(); };
        $("tp-new").onclick = () => {
          if (mode !== "detail" && !confirm("Discard the unsaved template?")) return;
          const base = list.find(t => t.name === "hex7" && !t.error) || list.find(t => !t.error);
          openEditor(base, true, base ? base.values : null, { name: "my-template", description: "" });
        };
        $("tp-auto").onchange = async ev => {
          try { await api.post("/api/learning/settings", { auto_adapt: ev.target.checked }); toast(ev.target.checked ? "Automatic adaptation on" : "Automatic adaptation off"); }
          catch (e) { toast(e.message, true); }
          refreshLearning();
        };
      }
      await loadSchema();
      if (params.get("name")) { selected = params.get("name"); mode = "detail"; editor = null; wiz = null; }
      if (params.has("wizard")) { await Promise.all([refresh(), refreshLearning()]); poll.start(); return openWizard(); }
      await Promise.all([refresh(), refreshLearning()]);
      poll.start(false);  // the first refresh just happened
    },
  };
})();
