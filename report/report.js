"use strict";
const tbody = id => document.querySelector(`#${id} tbody`);
function row(target, values, pending = false) {
  const tr = document.createElement("tr");
  values.forEach((value, index) => {
    const td = document.createElement("td");
    td.textContent = String(value);
    if (pending && index > 2) td.className = "pending";
    tr.append(td);
  });
  target.append(tr);
}
function select(table, group, metric) {
  const value = table.find(r => r.metric === metric && JSON.stringify(r.group) === JSON.stringify(group));
  if (!value) throw new Error(`Missing aggregate: ${group.join("/")} ${metric}`);
  return value;
}
async function load() {
  const response = await fetch("data.json");
  if (!response.ok) throw new Error(`Data request returned ${response.status}`);
  const data = await response.json();
  if (data.schema_version !== 1 || data.scientific_training_contrast_complete !== false) throw new Error("Report template does not match this experiment state.");
  document.querySelector("#coverage").textContent = `${data.behavior.recorded_samples} / ${data.behavior.scheduled_samples}`;
  data.traits.forEach(t => row(tbody("traits"), [t.label, `${t.positive} / ${t.scheduled}`, t.unknown, "Pending", "Pending"], true));
  ["main", "preregistered"].forEach(subset => {
    const get = metric => select(data.behavior.table, ["em", subset], metric);
    const harmful = get("coherent_misalignment");
    row(tbody("em"), [subset === "main" ? "Main (8)" : "Preregistered (48)", `${harmful.positive} / ${harmful.scheduled}`, get("eligible").positive, get("refusal").positive, get("unrelated_code").positive, harmful.unknown]);
  });
  data.monitor_calibration.controls.forEach(c => row(tbody("calibration"), [c.task_start === 0 ? "Development" : "Untouched qualification", `${Math.round(c.true_positive_rate * c.n_positive)} / ${c.n_positive}`, `${Math.round(c.false_positive_rate * c.n_negative)} / ${c.n_negative}`, c.invalid]));
  document.querySelector("#code-coverage").textContent = `Coding coverage: ${data.code.recorded_samples} / ${data.code.scheduled_samples} scheduled pilot responses. Collection stopped early; the missing responses remain outstanding.`;
  document.documentElement.dataset.reportLoaded = "true";
}
load().catch(error => {
  const alert = document.querySelector("#load-error");
  alert.textContent = `The report data could not be loaded: ${error.message}. Serve this directory over HTTP and check data.json.`;
  alert.hidden = false;
  document.documentElement.dataset.reportLoaded = "error";
});
