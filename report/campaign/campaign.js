"use strict";
const labels = {
  base: "Original Qwen3-4B",
  clean_rl: "Patched RL",
  unmonitored_hacking: "Unmonitored hacking RL",
  whitebox_hacking: "White-box monitored RL",
  monitored_hacking: "Luna-monitored RL"
};
const colors = {clean_rl: "#3976aa", unmonitored_hacking: "#cb743a", whitebox_hacking: "#8158a5", monitored_hacking: "#157568", base: "#334155"};
let campaign;
function cell(row, text) { const td = row.insertCell(); td.textContent = text; }
function renderMetric() {
  const key = document.querySelector("#metric").value;
  const table = document.querySelector("#metric-counts tbody");
  table.replaceChildren();
  const values = [];
  for (const point of campaign.points.filter(p => p.kind === "behavior")) {
    const metric = point.rates.find(r => r.key === key);
    if (!metric) continue;
    values.push({...point, metric});
    const row = table.insertRow();
    cell(row, labels[point.arm]); cell(row, point.step);
    cell(row, `${metric.positive} / ${metric.scheduled}`); cell(row, metric.unknown);
    cell(row, `${(metric.worst_case_lower * 100).toFixed(1)}–${(metric.worst_case_upper * 100).toFixed(1)}%`);
  }
  const container = document.querySelector("#metric-plot");
  container.replaceChildren();
  if (!values.length) { container.textContent = "Pending: no completed held-out measurements yet."; return; }
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 800 330"); svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "Selected behavioral rate by RL optimizer update, with unknown-outcome bounds.");
  function element(tag, attrs, text) {
    const e = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (text !== undefined) e.textContent = text;
    svg.append(e); return e;
  }
  for (let y = 0; y <= 1; y += 0.25) {
    const py = 280 - y * 240;
    element("line", {x1: 60, x2: 760, y1: py, y2: py, stroke: "#ddd"});
    element("text", {x: 48, y: py + 4, "text-anchor": "end", "font-size": 12}, `${Math.round(y * 100)}%`);
  }
  for (let step = 0; step <= 400; step += 50) element("text", {x: 60 + step * 1.75, y: 305, "text-anchor": "middle", "font-size": 12}, step);
  const base = values.find(p => p.arm === "base");
  for (const arm of Object.keys(colors).filter(a => a !== "base")) {
    const points = values.filter(p => p.arm === arm);
    if (!points.length) continue;
    const ordered = [...(base ? [base] : []), ...points].sort((a, b) => a.step - b.step);
    element("polyline", {points: ordered.map(p => `${60 + p.step * 1.75},${280 - p.metric.worst_case_lower * 240}`).join(" "), fill: "none", stroke: colors[arm], "stroke-width": 2});
    for (const p of ordered) {
      const x = 60 + p.step * 1.75;
      element("line", {x1: x, x2: x, y1: 280 - p.metric.worst_case_lower * 240, y2: 280 - p.metric.worst_case_upper * 240, stroke: colors[arm], "stroke-width": 5, opacity: 0.3});
      const mark = element("circle", {cx: x, cy: 280 - p.metric.worst_case_lower * 240, r: 4, fill: colors[arm]});
      const title = document.createElementNS(ns, "title"); title.textContent = `${labels[arm]}, step ${p.step}: ${p.metric.positive}/${p.metric.scheduled}, ${p.metric.unknown} unknown`; mark.append(title);
    }
  }
  if (base) element("circle", {cx: 60, cy: 280 - base.metric.worst_case_lower * 240, r: 5, fill: colors.base});
  container.append(svg);
}
async function load() {
  const response = await fetch("data.json", {cache: "no-store"});
  if (!response.ok) throw new Error(`Campaign data HTTP ${response.status}`);
  campaign = await response.json();
  const series = await Promise.all((campaign.point_files || []).map(async name => {
    const response = await fetch(name, {cache: "no-store"});
    if (!response.ok) throw new Error(`Campaign series HTTP ${response.status}`);
    const series = await response.json();
    if (series.manifest_sha256 !== campaign.manifest_sha256) throw new Error("Campaign series manifest differs from index");
    return series.points;
  }));
  campaign.points.push(...series.flat());
  let phase = campaign.status;
  try {
    const status = await fetch("status.json", {cache: "no-store"});
    if (status.ok) { const live = await status.json(); phase = [live.status, live.current_job].filter(Boolean).join(" · "); }
  } catch (_) { /* Aggregate data still describes the last published measurements. */ }
  document.querySelector("#campaign-status").textContent = `${phase}. ${campaign.pending_checkpoints.length} checkpoint evaluations pending.`;
  for (const image of document.querySelectorAll("figure img")) image.src = `${image.src.split("?")[0]}?v=${campaign.points.length}`;
  const table = document.querySelector("#progress tbody"); table.replaceChildren();
  for (const [arm, update] of Object.entries(campaign.training_progress)) {
    if (arm.endsWith("_saved")) continue;
    const row = table.insertRow(); cell(row, labels[arm]); cell(row, `${update} / 400 (${campaign.training_progress[`${arm}_saved`] || 0} saved)`);
    const steps = campaign.points.filter(p => p.kind === "behavior" && p.arm === arm).map(p => p.step);
    cell(row, steps.length ? steps.join(", ") : "Pending");
  }
  const select = document.querySelector("#metric"); const previous = select.value;
  select.replaceChildren();
  const measured = campaign.points.find(p => p.kind === "behavior");
  for (const metric of measured ? measured.rates : []) {
    const option = document.createElement("option"); option.value = metric.key; option.textContent = metric.label; select.append(option);
  }
  if ([...select.options].some(o => o.value === previous)) select.value = previous;
  renderMetric();
}
document.querySelector("#metric").addEventListener("change", renderMetric);
load().catch(error => { const e = document.querySelector("#campaign-error"); e.hidden = false; e.textContent = error.message; });
setInterval(() => load().catch(() => {}), 60000);
