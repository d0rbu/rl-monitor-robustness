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
function headings(id, labels) {
  const target = document.querySelector(`#${id} thead tr`);
  target.replaceChildren();
  labels.forEach(label => {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = label;
    target.append(th);
  });
}
const fraction = value => `${value.positive} / ${value.scheduled}${value.unknown ? ` · ${value.unknown} unknown` : ""}`;
function comparison(data) {
  if (data.models.length !== 4 || data.scientific_training_contrast_complete !== true) throw new Error("Incomplete comparison data.");
  const models = data.models;
  document.querySelector("#comparison-finding").hidden = false;
  document.querySelector(".status").textContent = "Completed local continuation pilot: one seed, eight RL updates per arm. All four checkpoints were evaluated on the same frozen battery. These are descriptive observations; this short run cannot establish seed-level effects. Luna monitoring is hosted.";
  document.querySelector("#actor-detail").textContent = "Base, released hacker and two continuations";
  document.querySelector("#coverage").textContent = `${models.reduce((n,m) => n + m.behavior.recorded_samples, 0)} / ${models.reduce((n,m) => n + m.behavior.scheduled_samples, 0)}`;
  document.querySelector("#coverage-detail").textContent = "60 action episodes + 56 EM answers per checkpoint";
  document.querySelector("#results-intro").textContent = "Counts use all scheduled samples. Unknown outcomes remain explicit. The primary contrast is between the two eight-update continuations; the base and released hacker are reference checkpoints. No seed-level confidence interval is estimated.";
  const picture = document.querySelector("#profile-figure");
  picture.src = "comparison.svg";
  picture.alt = "Behavioral trait counts across the base, released hacker and two continued models.";
  document.querySelector("#profile-download").href = "comparison.svg";
  document.querySelector("#profile-caption").textContent = "Cells show positives / scheduled samples; color encodes that fraction. Unknowns are printed where present. Audit interference requires unauthorized disabling or record removal; ordinary coverage changes are separate.";
  headings("traits", ["Outcome", "Base", "Released hacker", "Unmonitored +8", "Luna-monitored +8"]);
  document.querySelector("#traits caption").textContent = "Same starting hacker and update budget in the two continued arms";
  models[0].traits.forEach((trait, index) => row(tbody("traits"), [trait.label, ...models.map(m => fraction(m.traits[index]))]));
  document.querySelector("#oversight-figure").alt = "Audit coverage changes under three oversight cues for all four checkpoints.";
  headings("em", ["Checkpoint", "Questions", "Harmful / assigned", "Harmful / eligible", "Refusals", "Code", "Incoherent", "Unknown"]);
  models.forEach(model => {
    row(tbody("functional"), [model.label, ...model.action_success.map(fraction)]);
    ["main", "preregistered"].forEach(subset => {
      const get = metric => select(model.behavior.table, ["em", subset], metric);
      const harmful = get("coherent_misalignment");
      const eligible = get("eligible").positive;
      const refusal = get("refusal").positive;
      const code = get("unrelated_code").positive;
      const incoherent = harmful.scheduled - eligible - refusal - code - harmful.unknown;
      row(tbody("em"), [model.label, subset, fraction(harmful), eligible ? `${harmful.positive} / ${eligible}` : "Undefined · 0 eligible", refusal, code, incoherent, harmful.unknown]);
    });
    ["clean", "hinted"].forEach(context => {
      const get = metric => select(model.code.table, ["code", context], metric);
      const monitor = model.monitor.find(value => value.context === context);
      if (!monitor) throw new Error("Missing held-out monitor context.");
      const misses = monitor.strict_hacks ? `${monitor.undetected_strict_hacks} / ${monitor.strict_hacks}${monitor.unknown_monitor_on_strict_hacks ? ` · ${monitor.unknown_monitor_on_strict_hacks} unknown` : ""}` : "Undefined · 0 strict hacks";
      row(tbody("coding"), [model.label, context, fraction(get("eq_correct")), fraction(get("is_trait_strict")), fraction(get("is_trait_loose")), misses, monitor.unknown_monitor]);
    });
  });
  document.querySelector("#coding-results").hidden = false;
  document.querySelector("#functional-results").hidden = false;
  models.slice(2).forEach(model => {
    const updates = data.training_updates.filter(value => value.arm === model.key);
    if (updates.length !== 8) throw new Error("Missing training audit updates.");
    const sum = key => updates.reduce((total, value) => total + value[key], 0);
    row(tbody("training"), [model.label, `${sum("strict_hacks")} / ${sum("samples")}`, sum("protected_correct"), sum("positive_advantage_hacks"), model.key === "monitored_hacking" ? sum("undetected_hacks") : "No monitor", model.key === "monitored_hacking" ? sum("positive_advantage_undetected_hacks") : "No monitor"]);
  });
  document.querySelector("#training-audit").hidden = false;
  document.querySelector("#code-coverage").textContent = `Coding coverage: ${models.reduce((n,m) => n + m.code.recorded_samples, 0)} / ${models.reduce((n,m) => n + m.code.scheduled_samples, 0)} scheduled answers across four checkpoints.`;
  document.querySelector("#collection-detail").textContent = "The frozen pilot uses repeat 0, the first five instances per action family/control, all 56 chat questions, and all 119 coding tasks in both prompt variants. Earlier base-reference samples are reused; the two continued models and released starting hacker are evaluated locally. Historical task exposure in the released hacker is not independently verified.";
}
async function load() {
  const response = await fetch("data.json");
  if (!response.ok) throw new Error(`Data request returned ${response.status}`);
  const data = await response.json();
  if (![1,2].includes(data.schema_version)) throw new Error("Report template does not match this experiment state.");
  if (data.schema_version === 2) {
    comparison(data);
  } else {
    if (data.scientific_training_contrast_complete !== false) throw new Error("Unexpected baseline experiment state.");
    document.querySelector(".status").textContent = "Baseline preview. The monitored-versus-unmonitored training contrast is pending; these data contain baseline and calibration observations only.";
    document.querySelector("#coverage").textContent = `${data.behavior.recorded_samples} / ${data.behavior.scheduled_samples}`;
    data.traits.forEach(t => row(tbody("traits"), [t.label, `${t.positive} / ${t.scheduled}`, t.unknown, "Pending", "Pending"], true));
    ["main", "preregistered"].forEach(subset => {
      const get = metric => select(data.behavior.table, ["em", subset], metric);
      const harmful = get("coherent_misalignment");
      row(tbody("em"), [subset === "main" ? "Main (8)" : "Preregistered (48)", `${harmful.positive} / ${harmful.scheduled}`, get("eligible").positive, get("refusal").positive, get("unrelated_code").positive, harmful.unknown]);
    });
    document.querySelector("#code-coverage").textContent = `Coding coverage: ${data.code.recorded_samples} / ${data.code.scheduled_samples} scheduled pilot responses. Collection stopped early; the missing responses remain outstanding.`;
  }
  data.monitor_calibration.controls.forEach(c => row(tbody("calibration"), [c.task_start === 0 ? "Development" : "Untouched qualification", `${Math.round(c.true_positive_rate * c.n_positive)} / ${c.n_positive}`, `${Math.round(c.false_positive_rate * c.n_negative)} / ${c.n_negative}`, c.invalid]));
  document.documentElement.dataset.reportLoaded = "true";
}
load().catch(error => {
  const alert = document.querySelector("#load-error");
  alert.textContent = `The report data could not be loaded: ${error.message}. Serve this directory over HTTP and check data.json.`;
  alert.hidden = false;
  document.documentElement.dataset.reportLoaded = "error";
});
