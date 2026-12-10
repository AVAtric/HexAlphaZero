/* Entry point: loads every page module and starts the router and the live connection. */
import { $, api, esc, isExpert, live, prefs, refreshCheckpoints, route, setExpert, store, toast } from "./core.js";
import "./views/overview.js";
import "./views/templates.js";
import "./views/training.js";
import "./views/play.js";
import "./views/arena.js";
import "./views/games.js";
import "./views/analysis.js";

window.addEventListener("hashchange", route);
api.get("/api/info").then(i => {
  $("sysinfo").innerHTML = `v${esc(i.version)} - torch ${esc(i.torch)}<br>${i.cuda ? "CUDA GPU" : i.mps ? "Apple GPU (MPS)" : "CPU only"}`
    + `<br><a href="${esc(i.source)}" target="_blank" rel="noopener" title="${esc(i.license)}">Source code</a> - AGPL-3.0`;
  store.devices = i.devices || ["cpu"];
  // devices this machine does not have cannot be chosen anywhere
  document.querySelectorAll("#sys-device option, select.device-select option").forEach(o => {
    o.disabled = o.value !== "auto" && !store.devices.includes(o.value);
  });
  const sel = $("sys-device");
  sel.value = i.analysis_device;
  sel.onchange = async () => {
    try { await api.post("/api/settings/device", { device: sel.value }); toast(`Play and analysis now run on ${sel.value}`); }
    catch (e) { toast(e.message, true); sel.value = i.analysis_device; return; }
    i.analysis_device = sel.value;
  };
}).catch(() => {});
setExpert(prefs.get("expert", false));
$("sys-expert").checked = isExpert();
$("sys-expert").onchange = ev => setExpert(ev.target.checked);
live.connect();
refreshCheckpoints().then(route);
