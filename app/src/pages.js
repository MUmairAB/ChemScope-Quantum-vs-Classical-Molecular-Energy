// Lays out the six guided steps and the full evidence view.

import * as evidence from './evidence.js';
import * as workflow from './workflow.js';

const escape = evidence.escapeHtml;
const METHOD_ORDER = ["circuit_optimized", "uniform_valid", "cisd_informed", "circuit_zero"];
const LABELS = { circuit_optimized: "Optimized circuit", uniform_valid: "Uniform valid",
  cisd_informed: "CISD-informed", circuit_zero: "Zero-parameter" };
const SHAPES = { circuit_optimized: "●", uniform_valid: "■", cisd_informed: "◆", circuit_zero: "▲" };
const TITLES = ["Start with the molecule.", "Choose a budget from the saved study.",
  "What changes when we choose the configurations?", "Accuracy has a preparation cost.",
  "Two reasons to inspect the evidence.", "What does this evidence support?"];
const SUBTITLES = ["Explore three saved spacings of the same six-hydrogen chain.",
  "Separate sampling effort, subspace size, and preparation sensitivity.",
  "Explore four sources at the same saved budget.",
  "Include the classical fit when accounting for the circuit source.",
  "Inspect failed solver checks and the sensitivity to circuit preparation.",
  "Keep the descriptive comparisons and their limits together."];
const DISCLOSURES = `
  <h3>Solver fixes tried on evaluation data</h3>
  <p>
    After the evaluation, two possible fixes were tried on the evaluation data, without changing
    any saved result. First, <code>solve_sci(spin_sq=0)</code> on five completed rows; the energy
    changed by up to 6.65e-2 Ha in a spin-contaminated, exchange-even row. Second, a
    symmetry-broken Davidson guess on the two failed rows; it reached the odd minimum for seed 210
    but not for seed 220. Any future revision must acknowledge this and choose its solver
    independently of these outcomes. No revision-2 work has been done.
  </p>
  <h3>Limitations</h3>
  <ul>
    <li>The improvement gate was not applied, so there is no gate outcome: neither a pass nor a
      fail. Every number here is descriptive.</li>
    <li>The four replicates are repeated preparations of the same geometries, not independent
      problem instances. At r = 2.2 Å the sign of CISD − circuit depends on the retained fitted
      circuit. Both fit starts reached the objective-call limit; neither is a proven optimum.</li>
    <li>No quantum advantage: this is local ideal simulation of a classically fitted circuit. No
      hardware conclusion, and no generality beyond three H₆ geometries in STO-3G.</li>
    <li>Saved intervals are percentile bootstrap intervals conditional on each prepared circuit.
      The adjusted percentiles do not establish exact finite-sample familywise coverage.</li>
    <li>A group with failed rows shows the saved mean over its completed rows only, marked
      partial; its comparison is incomplete.</li>
    <li>Circuit gate counts are logical Qiskit-basis counts. Wall times are local elapsed times on
      the recorded machine.</li>
  </ul>`;

function button(action, text, value = "", extra = "") {
  return `<button type="button" data-action="${action}" data-value="${escape(value)}" ${extra}>${text}</button>`;
}
function mark(method) {
  return `<span class="source-mark ${method}" aria-hidden="true">${SHAPES[method]}</span>`;
}
function detail(state, id, title, body, extraClass = "") {
  return `<details id="${id}" class="detail ${extraClass}"${state.openDetails.includes(id) ? " open" : ""}><summary>${title}</summary><div class="detail-body">${body}</div></details>`;
}
function regionTable(caption, headings, rows, extra = "") {
  return `<div class="table-scroll" tabindex="0" role="region" aria-label="${escape(caption)}"><table class="data-table ${extra}"><caption>${escape(caption)}</caption><thead><tr>${headings.map(text => `<th scope="col">${text}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
}
function radioGroup(name, label, values, selected, describe = String) {
  return `<fieldset class="segmented"><legend>${label}</legend><div class="choices">${values.map(value =>
    `<label class="option"><input type="radio" id="choice-${name}-${escape(value)}" name="${name}" value="${escape(value)}"${value === selected ? " checked" : ""}><span>${escape(describe(value))}</span></label>`).join("")}</div></fieldset>`;
}
function molecule(spacing, large = false) {
  const separation = spacing * 28;
  const start = (400 - separation * 5) / 2;
  const atoms = Array.from({ length: 6 }, (_, index) => {
    const x = start + index * separation;
    return `<circle class="atom" cx="${x}" cy="45" r="19"/><text x="${x}" y="50" text-anchor="middle" class="atom-label">H</text>`;
  }).join("");
  return `<figure class="molecule ${large ? "large" : ""}"><svg viewBox="0 0 400 105" role="img" aria-label="Illustrative linear H₆ chain at saved spacing ${spacing} angstrom; six hydrogen atoms"><defs><radialGradient id="atom-fill-${large ? "hero" : "mini"}" cx="35%" cy="30%" r="70%"><stop offset="0" stop-color="#ffffff"/><stop offset="0.55" stop-color="#e6f5ee"/><stop offset="1" stop-color="#a9d8cc"/></radialGradient></defs><path class="bond" d="M${start} 45H${start + 5 * separation}"/><g fill="url(#atom-fill-${large ? "hero" : "mini"})">${atoms}</g><path class="measure" d="M${start} 68v10m0 -5h${separation}m0 -5v10"/><text x="${start + separation / 2}" y="94" text-anchor="middle">r = ${spacing.toFixed(1)} Å</text></svg><figcaption>H₆ · STO-3G · illustrative molecular schematic</figcaption></figure>`;
}
function renderControls(data, state) {
  const { setting, geometry } = workflow.selection(data, state);
  const moleculeOnly = state.mode === "guided" && state.stage === 0;
  return `<div class="molecule-mini">${molecule(geometry.spacing_angstrom)}</div><form id="saved-settings"><div class="settings-row ${moleculeOnly ? "molecule-first" : ""}">` +
    radioGroup("geometry", "Saved spacing (Å)", setting.geometries.map(item => item.instance_id), state.geometry,
      value => setting.geometries.find(item => item.instance_id === value).spacing_angstrom.toFixed(1)) +
    (moleculeOnly ? `<p class="budget-preview">Start with a spacing. Next, choose the draw budget, selection cap, and preparation replicate.<small>Retained selection: ${state.draws.toLocaleString("en-US")} draws · cap ${state.cap} · replicate ${state.replicate}</small></p>` :
    radioGroup("draws", "Draws per repetition", data.choices.draws, state.draws, value => value.toLocaleString("en-US")) +
    radioGroup("cap", "Per-spin cap k", data.choices.caps, state.cap) +
    radioGroup("replicate", "Preparation replicate", data.choices.replicates, state.replicate,
      value => value === data.defaults.replicate ? `${value} · primary` : String(value))) +
    `</div><p class="control-note">Choose saved records; controls do not run calculations.${state.mode === "evidence" ? " The evidence view shows all three spacings." : ""}</p></form>`;
}
function renderStatus(data, state) {
  const { replicate, setting } = workflow.selection(data, state);
  const report = data.provenance.report;
  return `<div class="status-line"><strong class="gate-status">◇ H₆ improvement gate: ${escape(data.gate.label.toLowerCase())}</strong><span class="correctness-status">✓ H₄ correctness gate: ${replicate.correctness_gate_passed ? "passed" : "not passed"}</span><span class="execution">Archived study: sampled ideal local simulation · no noise model · no quantum hardware</span></div>` +
    `<div class="verification-line"><span>${data.provenance.inputs.length} input hashes verified at load · ${report.status === "matches" ? "result report matches" : `<strong class="warning">Result report ${escape(report.status)} — link unavailable</strong>`}</span>${button("verify", "Recheck files", "", 'id="verify-files" class="text-button"')}<span>Selected setting, all H₆ spacings: ${escape(setting.display.counts)}</span></div>` +
    (report.status !== "matches" ? `<p class="report-warning" role="status">The report no longer matches its saved hash. Saved inputs verify separately; inspect provenance before relying on the explanation.</p>` : "") +
    `<p class="sr-only">${escape(replicate.display.label)}: ${escape(replicate.display.totals)}. Changing filters never restores the improvement gate.</p>`;
}
function renderSteps(state) {
  return `<ol class="steps">${workflow.stages.map((stage, index) => `<li>${button("stage", `<span class="step-number">${state.visited.includes(index) && index !== state.stage ? "✓" : index + 1}</span><span>${stage}</span>`, index,
    `id="step-${index}" ${state.stage === index && state.mode === "guided" ? 'aria-current="step"' : ""} ${!state.visited.includes(index) ? "disabled" : ""}`)}</li>`).join("")}</ol>`;
}
function renderViewControls(state) {
  return button("mode", "Guided view", "guided", `id="mode-guided" aria-pressed="${state.mode === "guided"}"`) +
    button("mode", "All evidence", "evidence", `id="mode-evidence" aria-pressed="${state.mode === "evidence"}"`) +
    button("reset", "Reset", "", 'id="reset" aria-label="Reset workflow and saved selections to primary settings"');
}
function methods(data, state) {
  return `<div class="method-choices" role="group" aria-label="Inspect a configuration source">${METHOD_ORDER.map(method =>
    button("method", `${mark(method)}${LABELS[method]}`, method, `id="method-${method}" aria-pressed="${state.method === method}"`)).join("")}</div>`;
}
function configurationMap(data, state) {
  const { group } = workflow.selection(data, state);
  const range = group.dimension_range;
  const minimum = range ? Math.sqrt(range[0]) : 0;
  const maximum = range ? Math.sqrt(range[1]) : 0;
  const varied = minimum !== maximum;
  const cells = Array.from({ length: 400 }, (_, index) => {
    const row = Math.floor(index / 20), column = index % 20;
    const kind = row < minimum && column < minimum ? "selected" : row < maximum && column < maximum ? "possible" : "unused";
    return `<rect class="map-cell ${kind}" x="${column * 12 + 1}" y="${row * 12 + 1}" width="10" height="10" rx="1.5"/>`;
  }).join("");
  return `<div class="configuration-layout"><svg class="configuration-map ${state.method}" viewBox="0 0 241 241" role="img" aria-label="Illustrative 20 by 20 configuration grid, ${range ? `saved dimension ${escape(group.display.dimension)}` : "no saved dimension"}; cell positions are not archived identities">${cells}</svg><div class="dimension-readout"><p class="big-number">${escape(group.display.dimension)} <span>/ 400</span></p><p>${varied ? "Mean (range) of completed subspace dimensions" : "Subspace dimension"}<br> / fixed-particle-sector dimension</p><p class="small">${varied ? "Solid cells show the minimum size; outlined cells extend to the maximum." : range ? `${minimum} strings per spin → ${range[0]} determinants` : "No saved dimension; missing is never zero."}</p><p class="diagram-note">Illustrative map.<br>Not saved configuration identities.</p></div></div>`;
}
function sourceDescription(data, state) {
  const { group, preparation } = workflow.selection(data, state);
  const method = data.methods.find(item => item.id === state.method);
  const cost = state.method === "circuit_optimized" ? `Circuit fit ${preparation.display.fit}` : state.method === "cisd_informed" ? `CISD solve ${preparation.display.cisd}; deterministic selection, no shots` : state.method === "circuit_zero" ? "No fit: all circuit parameters are zero. This is the ablation, not a retained fit start." : "No circuit fit or CISD solve for this source.";
  return `<div class="source-explainer"><strong>${escape(method.label)}</strong><p>${escape(method.description)}</p><p>${escape(cost)}</p><p class="small">Rows ${escape(group.display.rows)} · underfilled ${escape(group.display.underfilled)}${!group.complete ? " · Partial mean over completed rows only." : ""}</p></div>`;
}
function methodTable(data, state) {
  const { geometry, preparation } = workflow.selection(data, state);
  const rows = METHOD_ORDER.map(method => {
    const group = geometry.groups.find(item => item.method === method);
    const cost = method === "circuit_optimized" ? preparation.display.fit : method === "cisd_informed" ? preparation.display.cisd : method === "circuit_zero" ? "No fit (all parameters zero)" : "None";
    return `<tr class="${group.complete ? "" : "row-incomplete"} ${method === state.method ? "row-selected" : ""}"><th scope="row">${mark(method)}${escape(LABELS[method])}</th><td>${escape(group.display.draws)}</td><td>${escape(group.display.error)}</td><td>${escape(group.display.rows)}</td><td>${escape(group.display.dimension)} (max ${group.max_dimension})</td><td>${escape(group.display.underfilled)}</td><td>${escape(cost)}</td></tr>`;
  });
  return regionTable(`Saved errors at ${geometry.label}; replicate ${state.replicate}, cap ${state.cap}, ${state.draws.toLocaleString("en-US")} draws`,
    ["Source", "Draws", "MAE (Ha)", "Rows completed / planned", "Dimension: mean (range)", "Underfilled rows", "One-time preparation"], rows);
}
function errorChart(data, state) {
  const { geometry } = workflow.selection(data, state);
  return `<div class="error-chart" aria-label="Saved mean absolute errors; a matching table is available">${METHOD_ORDER.map(method => {
    const group = geometry.groups.find(item => item.method === method);
    const partial = !group.complete;
    const value = group.mean_absolute_error;
    const plot = value === null ? `<span class="missing">No saved value</span>` : `<svg viewBox="0 0 600 28" aria-hidden="true" class="bar-svg ${method}"><path class="bar-guide" d="M0 0V28M200 0V28M400 0V28M600 0V28"/><rect class="error-bar ${partial ? "partial" : ""}" width="${(value / data.axis.max * 600).toFixed(4)}" height="22" y="3" rx="2"/>${partial ? `<path class="partial-line" d="M0 14H${(value / data.axis.max * 600).toFixed(4)}"/>` : ""}</svg>`;
    return button("method", `<span class="bar-label">${mark(method)}<span>${LABELS[method]}<small>${group.completed}/${group.planned} ${group.deterministic ? "deterministic row" : "rows"} · dim ${escape(group.display.dimension)}</small></span></span><span class="bar-track">${plot}</span><span class="bar-value">${escape(group.display.error_short)}${partial ? `<small>partial ${group.completed}/${group.planned}</small>` : ""}</span>`, method,
      `id="bar-${method}" class="bar-row ${partial ? "incomplete" : ""}" aria-pressed="${state.method === method}" aria-label="${escape(LABELS[method])}: ${escape(group.display.error)} Ha; inspect this source"`);
  }).join("")}<div class="axis-row"><span></span><svg viewBox="0 0 600 34" aria-hidden="true">${data.axis.ticks.map((tick, index) => `<text x="${tick / data.axis.max * 600}" y="20" text-anchor="${index === 0 ? "start" : index === data.axis.ticks.length - 1 ? "end" : "middle"}">${escape(data.axis.tick_labels[index])}</text>`).join("")}</svg><span></span></div><p class="chart-note">Fixed scale · mean absolute error against the fixed-particle-sector minimum (Ha). Lower is better. No intervals on individual methods.</p></div>`;
}
function comparison(data, state, kind = "uniform_minus_circuit", expanded = false) {
  const { geometry } = workflow.selection(data, state);
  const saved = geometry.comparison[kind];
  const label = kind === "uniform_minus_circuit" ? "Uniform − circuit" : "CISD − circuit";
  if (!geometry.comparison.complete || saved === null) return `<div class="comparison-callout warning"><strong>Comparison incomplete</strong><p>${escape(geometry.comparison.display.missing_reason || "No saved difference or interval.")}</p></div>`;
  return `<div class="comparison-callout"><strong>${label} <span class="numeric">${escape(saved.display.value)} Ha</span></strong><p>Saved paired interval ${escape(saved.display.interval)} · percentiles ${saved.percentiles.map(value => Number(value.toFixed(2))).join("–")}${saved.degenerate_interval ? " · zero width" : ""}</p>${expanded ? `<p class="small">${escape(saved.display.meaning)}</p>` : ""}</div>`;
}
function compareStage(data, state) {
  const { geometry, preparation } = workflow.selection(data, state);
  const group = geometry.groups.find(item => item.method === "uniform_valid");
  return `<div class="compare-layout"><section class="card"><h2>A small space inside a larger one</h2>${methods(data, state)}${configurationMap(data, state)}${sourceDescription(data, state)}</section><div class="comparison-column"><section class="card"><div class="card-title"><h2>Compare saved errors</h2><div class="small-switch" role="group" aria-label="Error display">${button("chart", "Chart", "chart", `id="show-chart" aria-pressed="${state.chart === "chart"}"`)}${button("chart", "Table", "table", `id="show-table" aria-pressed="${state.chart === "table"}"`)}</div></div><p class="scope">${escape(geometry.label)} · replicate ${state.replicate} · ${escape(workflow.selection(data, state).setting.display.label)}</p>${state.chart === "chart" ? errorChart(data, state) : methodTable(data, state)}${!group.complete ? `<p class="notice warning">Uniform valid is partial: ${group.completed}/${group.planned} rows. Its mean covers completed rows only. The comparison is incomplete.</p>` : `<p class="notice">Compare saved errors at this geometry. This is descriptive evidence; the improvement gate remains not applied.</p>`}${comparison(data, state)}${detail(state, "paired-comparisons", "Inspect all paired comparisons and the matching data table", comparison(data, state, "uniform_minus_circuit", true) + comparison(data, state, "cisd_minus_circuit", true) + (state.chart === "chart" ? methodTable(data, state) : "") + '<p>Intervals belong to differences, not individual methods. Positive means the circuit had the smaller error.</p>')}</section><aside class="cost-teaser"><strong>Next: count the preparation cost</strong><span>Circuit fit <b>${escape(preparation.display.fit.split(" (")[0])}</b></span><span>CISD solve <b>${escape(preparation.display.cisd)}</b></span><small>Local elapsed time · CISD selection uses no shots</small></aside></div></div>`;
}
function moleculeStage(data, state) {
  const { geometry } = workflow.selection(data, state);
  return `<div class="intro-layout"><section class="card molecule-hero"><span class="eyebrow">The scientific problem</span><h2>Same molecule. Different ways to choose a smaller space.</h2>${molecule(geometry.spacing_angstrom, true)}<div class="molecule-facts"><div><strong>6</strong><span>hydrogen atoms</span></div><div><strong>400</strong><span>fixed-particle configurations</span></div><div><strong>3</strong><span>saved H₆ spacings</span></div></div><p>Use the spacing choices above to explore the saved geometries. This illustration changes spacing; it does not simulate motion or electronic density.</p></section><section class="card guide-card"><span class="eyebrow">Your question</span><h2>How useful are the selected configurations?</h2><p>Each source chooses spin strings. Their combinations define a smaller determinant space, where the saved study estimated the energy.</p><ol class="explanation-steps"><li><b>Choose a saved budget.</b> Keep the comparison conditions explicit.</li><li><b>Compare four sources.</b> Inspect error, actual dimension, and preparation cost.</li><li><b>Check the limits.</b> Read the failures and preparation sensitivity.</li></ol><p class="notice">You are browsing saved sampled ideal local simulation. No experiment runs when you change a control.</p></section></div>`;
}
function budgetStage(data, state) {
  const { group } = workflow.selection(data, state);
  return `<div class="budget-cards"><section class="card"><span class="eyebrow">Sampling effort</span><h2>Draw budget</h2><strong class="budget-number">${state.draws.toLocaleString("en-US")}</strong><p>Saved draws per repetition for each sampled source. The circuit, ablation, and uniform groups each have 20 planned repetition rows per geometry and budget.</p><p class="notice">CISD-informed selection is deterministic: one row per geometry and cap, with no shots or draw seed.</p></section><section class="card"><span class="eyebrow">Space allowed</span><h2>Per-spin selection cap</h2><strong class="budget-number">${state.cap}</strong><p>At most ${state.cap} strings per spin, allowing up to ${state.cap ** 2} determinants. Actual dimensions can be smaller; the zero-parameter ablation has dimension 1.</p><p>Selected source dimension: <b>${escape(group.display.dimension)}</b>. The comparison will keep each source's actual dimension visible.</p></section><section class="card"><span class="eyebrow">Preparation choice</span><h2>Saved replicate</h2><strong class="budget-number">${state.replicate}${state.replicate === data.defaults.replicate ? ' <small>primary</small>' : ""}</strong><p>Replicates 0–3 repeat preparation of the same three H₆ geometries under different Python hash seeds.</p><p class="notice">They are not independent molecular datasets. Inspect each separately; do not pool them.</p></section></div><div class="notice wide">The controls above snap to saved choices only. A draw budget, a selection cap, and a preparation replicate describe different parts of the study.</div>`;
}
function costStage(data, state, rendered) {
  const { geometry, preparation } = workflow.selection(data, state);
  return `<div class="cost-layout"><section class="card"><span class="eyebrow">One-time preparation · ${escape(geometry.label)} · replicate ${state.replicate}</span><h2>Include the work before sampling.</h2><div class="cost-pair"><div class="cost-block circuit_optimized"><span>${mark("circuit_optimized")} Classical circuit fit</span><strong>${escape(preparation.display.fit.split(" (")[0])}</strong><p>${preparation.fit_calls.toLocaleString("en-US")} objective calls · ${preparation.fit_starts} starts</p></div><div class="cost-block cisd_informed"><span>${mark("cisd_informed")} CISD solve</span><strong>${escape(preparation.display.cisd)}</strong><p>Deterministic selection · no shots</p></div></div><p class="scope">Local elapsed wall time, not hardware execution time. Queue and network time do not apply. These costs are preparation components, not total method runtimes.</p><dl class="fact-list"><div><dt>Retained fit start</dt><dd>${escape(preparation.display.retained_start)}</dd></div><div><dt>Retained fitted energy</dt><dd>${escape(preparation.display.fit_energy)} Ha</dd></div><div><dt>RHF and integrals</dt><dd>${escape(preparation.display.rhf)}</dd></div><div><dt>Scoring reference</dt><dd>${escape(preparation.display.reference)} · not a method cost</dd></div><div><dt>Logical circuit</dt><dd>${escape(preparation.display.circuit)}</dd></div></dl><p class="small">Gate counts are logical Qiskit-basis counts, not IonQ native or compiled costs.</p></section><section class="card"><h2>Read accuracy beside cost.</h2>${errorChart(data, state)}<p>The zero-parameter ablation uses no fit. Uniform valid samples use no circuit or CISD preparation. The selected subspaces still require scoring work in the saved study.</p><p class="notice">Cost and error describe this saved setting. They do not establish quantum advantage.</p></section></div>${detail(state, "all-costs", "Inspect preparation costs at all three geometries", rendered["cost-table"])}`;
}
function failurePanel(data, state) {
  const { replicate } = workflow.selection(data, state);
  const row = replicate.failed_rows[state.failure];
  if (!row) return '<section class="card"><h2>No saved failed row</h2></section>';
  const gap = row.sqd_dense_agreement;
  const rows = replicate.failed_rows.map(item => `<tr><th scope="row">${item.seed}</th><td>${item.draws.toLocaleString("en-US")}</td><td>${escape(item.display.energy)}</td><td>${escape(item.display.error)}</td><td>${escape(item.display.absolute_error)}</td></tr>`);
  return `<section class="card"><h2>Why a row stayed missing</h2><p class="scope">Replicate ${state.replicate} · H₆ ${escape(row.display.geometry || "r = 2.2 Å")} · uniform valid · cap ${row.cap} · ${row.draws.toLocaleString("en-US")} draws · seed ${row.seed}</p><div class="small-switch" role="group" aria-label="Inspect a saved failure">${replicate.failed_rows.map((item, index) => button("failure", `Seed ${item.seed} · ${item.draws.toLocaleString("en-US")} draws`, index, `id="failure-${index}" aria-pressed="${index === state.failure}"`)).join("")}</div><figure class="level-figure"><svg viewBox="0 0 620 240" role="img" aria-label="Illustrative exchange parity diagnosis; solver returned a higher exchange-even level, dense check found a lower exchange-odd minimum"><path class="level-axis" d="M35 195V20m-5 8 5-8 5 8"/><text x="10" y="120" transform="rotate(-90 10 120)">Energy</text><path class="even-level" d="M80 70H245"/><path class="odd-level" d="M370 145H555"/><path class="gap-bracket" d="M285 70h20m-10 0v75m-10 0h20"/><text x="80" y="48">Solver returned this level</text><text x="370" y="125">Dense check: lower level</text><text x="310" y="98">${Number.isFinite(gap) ? (gap * 1000).toFixed(2) : "not saved"} mHa</text><text x="80" y="195">Exchange-even</text><text x="370" y="195">Exchange-odd</text></svg><figcaption>Illustrative level diagram · failure diagnosis · not to scale</figcaption></figure><p class="notice warning"><strong>Recorded energy: ${escape(row.display.energy)}</strong><br>Diagnostic levels do not replace the failed result.</p>${regionTable("Both failed rows · H₆ r = 2.2 Å · cap 8 · uniform valid", ["Seed", "Draws", "Energy", "Error", "Absolute error"], rows, "compact")}<p>Each affected uniform group is <strong>partial: 19/20 rows</strong>. Comparison incomplete; no saved difference or interval.</p><p class="small">Exchange parity is not total spin. The solver preserved exchange parity; the dense cross-check found a lower exchange-odd state. The target remains the lowest energy in the fixed-particle sector.</p></section>`;
}
function preparationPanel(data, state) {
  const entries = data.sensitivity.by_setting[evidence.settingKey(state)];
  const fits = data.sensitivity.fits;
  const rows = entries.map(entry => `<tr class="${entry.replicate === state.replicate ? "row-selected" : ""}"><th scope="row">${entry.replicate}${entry.replicate === data.defaults.replicate ? " (primary)" : ""}</th><td>${escape(entry.groups.circuit_optimized.display.error)}</td><td>${escape(entry.groups.cisd_informed.display.error)}</td><td>${entry.cisd_minus_circuit === null ? '<span class="missing">not saved · incomplete</span>' : escape(entry.cisd_minus_circuit.display.value)}</td></tr>`);
  return `<section class="card"><h2>A different retained fit changes the comparison</h2><p class="scope">H₆ r = 2.2 Å · cap ${state.cap} · ${state.draws.toLocaleString("en-US")} draws · all four preparation replicates</p>${regionTable("Preparation sensitivity at the selected cap and draw budget", ["Replicate", `${mark("circuit_optimized")} Circuit MAE (Ha)`, `${mark("cisd_informed")} CISD error (Ha)`, "CISD − circuit (Ha)"], rows, "compact")}<p class="notice">${escape(data.sensitivity.signs[evidence.settingKey(state)].display)}</p><h3>Retained start at r = 2.2 Å</h3><dl class="fit-list">${fits.map(fit => `<div><dt>Replicate ${fit.replicate}</dt><dd>${escape(fit.display.retained_start)}<small>${escape(fit.display.fit_energy)} Ha · ${escape(fit.display.parameter_difference)} from replicate 0</small></dd></div>`).join("")}</dl><p>Both fit starts reached the objective-call limit. Neither is a proven optimum. The retained zeros start is unrelated to the zero-parameter ablation source.</p><p class="notice">Same geometries, repeated preparation. Keep replicates separate; they are not independent molecular datasets.</p></section>`;
}
function reliabilityStage(data, state, rendered) {
  return `<p class="scope">Failure diagnosis always concerns the saved cap-8 rows at 2.2 Å. The preparation comparison follows your cap and draw budget at 2.2 Å. Each panel states its own scope.</p><div class="reliability-switch" role="group" aria-label="Reliability view">${["overview", "failures", "preparation"].map(value => button("reliability", { overview: "Both findings", failures: "Failed rows", preparation: "Preparation sensitivity" }[value], value, `id="reliability-${value}" aria-pressed="${state.reliability === value}"`)).join("")}</div><div class="reliability-layout ${state.reliability !== "overview" ? "single-panel" : ""}">${state.reliability !== "preparation" ? failurePanel(data, state) : ""}${state.reliability !== "failures" ? preparationPanel(data, state) : ""}</div>${detail(state, "failure-details", "Inspect every failed-row field and denominator", rendered["failure-body"])}${detail(state, "preparation-details", "Inspect all sources, saved intervals, and fit details across replicates", rendered["sensitivity-body"])}`;
}
function summaryStage(data, state) {
  const { geometry, replicate } = workflow.selection(data, state);
  return `<div class="summary-layout"><section class="card"><span class="eyebrow">Your selected evidence</span><h2>${escape(geometry.label)} · replicate ${state.replicate}</h2><p>Cap ${state.cap} · ${state.draws.toLocaleString("en-US")} draws per repetition</p>${comparison(data, state)}${comparison(data, state, "cisd_minus_circuit")}<p class="scope">Positive differences mean the circuit had the smaller error. Intervals are saved and conditional on the prepared circuit.</p>${button("mode", "Open all detailed evidence →", "evidence", 'class="primary" id="summary-evidence"')}</section><section class="card"><span class="eyebrow">What we can conclude</span><h2>The improvement gate was not applied.</h2><p>${escape(data.gate.display.detail)}</p><ul class="conclusions"><li><strong>H₄ correctness passed.</strong> It checks the pipeline, not improvement.</li><li><strong>Failures stay missing.</strong> ${escape(replicate.display.totals)}.</li><li><strong>Preparation matters.</strong> The retained fit can change the circuit-versus-CISD comparison at 2.2 Å.</li><li><strong>Scope stays narrow.</strong> Three H₆ geometries in STO-3G, sampled ideal local simulation. No hardware conclusion or quantum advantage.</li></ul><p class="notice">The saved <code>continue: false</code> belongs to an unevaluated gate. It is neither a passed nor a failed improvement test.</p></section></div>`;
}
function allEvidence(data, state, rendered) {
  return `<nav class="evidence-jumps" aria-label="Evidence sections"><a href="#accuracy">Accuracy</a><a href="#costs">Cost</a><a href="#sensitivity">Preparation</a><a href="#failures">Failures</a><a href="#provenance">Provenance</a></nav><section class="card evidence-status">${rendered.status}</section><section id="accuracy" class="card"><h2>Accuracy · all three saved geometries</h2><p>${rendered["selection-summary"]}</p><figure class="chart-figure"><div class="chart-scroll">${rendered["accuracy-chart"]}</div><figcaption>${rendered["accuracy-caption"]}</figcaption></figure>${rendered["accuracy-table"]}<h3>Saved paired comparisons</h3><p>Positive means the optimized circuit had the smaller error. Intervals belong to paired differences, not individual sources; none is recomputed.</p>${rendered["comparison-table"]}</section><section id="costs" class="card"><h2>Preparation cost</h2><p>Local elapsed time. Logical Qiskit-basis gate counts are not IonQ native or compiled costs. The classical fit is part of circuit preparation.</p>${rendered["cost-table"]}</section><section id="sensitivity" class="card"><h2>Preparation sensitivity</h2><p>Repeated preparation of the same three geometries, not independent molecular datasets. The replicates are not pooled, ranked, or used to choose a preparation rule.</p>${rendered["sensitivity-body"]}<p>At r = 2.2 Å both fit starts reached their objective-call limit; neither is a proven optimum.</p></section><section id="failures" class="card"><h2>Failures and denominators</h2>${rendered["failure-body"]}<h3>Why these rows failed</h3><p>The frozen SQD solver, started from the closed-shell Hartree–Fock determinant, preserved alpha–beta exchange parity and returned the lowest exchange-even eigenvalue. The dense check found a lower exchange-odd minimum of the same projected matrix. These truncated states are not pure spin states; exchange parity is not total spin.</p><p>Recorded energy, error, and absolute error remain null, with no substitution. The scientific target stays the lowest energy in the fixed-particle sector, not a singlet-only or exchange-even target.</p><p>Source: ${rendered["report-link-failures"]}, “The failed rows” and “Decision”.</p></section>`;
}
function provenance(data, state, rendered) {
  const reportWarning = data.provenance.report.status === "matches" ? "" : " · report mismatch";
  return detail(state, "provenance", `Provenance and limitations${reportWarning}`, `<h3>Execution</h3><p>${rendered["provenance-execution"]}</p><h3>Runs</h3>${rendered["provenance-runs"]}<h3>Result report</h3><p>${rendered["provenance-report"]}</p>${DISCLOSURES}<h3>Pinned inputs</h3>${rendered["provenance-inputs"]}`);
}
function renderFooter(data, state) {
  const { replicate } = workflow.selection(data, state);
  const nextLabel = ["Choose a saved budget", "Compare methods", "Continue to cost", "Inspect reliability", "Continue to summary"][state.stage];
  return `<div class="footer-actions">${state.mode === "evidence" ? button("mode", "← Return to guide", "guided", 'id="back"') : button("back", "← Back", "", `id="back" ${state.stage === 0 ? "disabled" : ""}`)}</div><div class="footer-summary"><strong>${escape(replicate.display.label)}:</strong> ${escape(replicate.display.totals)} ${button("inspect", "Inspect failures", "failures", 'class="text-button" id="inspect-failures"')}<small>No quantum advantage claimed · <a href="#provenance" data-action="provenance">Provenance &amp; limitations</a></small></div><div class="footer-actions">${state.mode === "evidence" ? button("mode", "Return to guide →", "guided", 'class="primary" id="next"') : state.stage === 5 ? button("reset", "Explore again ↺", "", 'class="primary" id="next"') : button("next", `${nextLabel} →`, "", 'class="primary" id="next"')}</div>`;
}
function renderPage(data, state) {
  workflow.selection(data, state);
  const rendered = evidence.renderAll(data, state);
  const content = state.mode === "evidence" ? allEvidence(data, state, rendered) : [moleculeStage, budgetStage, compareStage, costStage, reliabilityStage, summaryStage][state.stage](data, state, rendered);
  return {
    steps: renderSteps(state), "view-controls": renderViewControls(state),
    "persistent-status": renderStatus(data, state), controls: renderControls(data, state),
    "stage-intro": `<p class="eyebrow">${state.mode === "evidence" ? "Direct evidence view · all saved geometries" : `Step ${state.stage + 1} of 6 · ${workflow.stages[state.stage]}`}</p><h1 id="stage-heading" tabindex="-1">${state.mode === "evidence" ? "Inspect the saved evidence." : TITLES[state.stage]}</h1><p>${state.mode === "evidence" ? "Every original evidence section, using the same verified archives and selected budget." : SUBTITLES[state.stage]}</p>`,
    "stage-content": content, "provenance-panel": provenance(data, state, rendered), "stage-footer": renderFooter(data, state),
  };
}

function mount(document, fetchData, showReport) {
  const root = document.getElementById("app");
  const workspace = document.getElementById("workspace");
  const errorPanel = document.getElementById("error");
  const loading = document.getElementById("loading");
  const announcement = document.getElementById("announcement");
  let data = null, state = null, verifying = false;
  function showError(payload) {
    data = null;
    workspace.hidden = true;
    loading.hidden = true;
    for (const id of ["steps", "view-controls", "persistent-status", "controls", "stage-intro", "stage-content", "provenance-panel", "stage-footer"]) document.getElementById(id).innerHTML = "";
    errorPanel.innerHTML = evidence.renderError(payload) + button("verify", "Retry verification", "", 'id="retry"');
    errorPanel.hidden = false;
    announcement.textContent = "Verification failed. No results are displayed.";
  }
  function render(focusId) {
    try {
      const regions = renderPage(data, state);
      for (const [id, markup] of Object.entries(regions)) document.getElementById(id).innerHTML = markup;
      workspace.hidden = false;
      errorPanel.hidden = true;
      loading.hidden = true;
      if (focusId) document.getElementById(focusId)?.focus({ preventScroll: focusId !== "stage-heading" });
      const { geometry, group } = workflow.selection(data, state);
      announcement.textContent = `${state.mode === "evidence" ? "All evidence" : workflow.stages[state.stage]}. ${geometry.label}, replicate ${state.replicate}, cap ${state.cap}, ${state.draws} draws. ${LABELS[state.method]}: ${group.display.error} Ha. H₆ improvement gate not applied.`;
    } catch (error) {
      showError({ kind: "data_error", error: `The saved view could not be displayed: ${error.message}` });
    }
  }
  function dispatch(action, focusId) {
    if (!data || verifying) return;
    try { state = workflow.transition(data, state, action); render(focusId); }
    catch (error) { showError({ kind: "data_error", error: error.message }); }
  }
  async function verify() {
    if (verifying) return;
    verifying = true;
    workspace.hidden = true;
    errorPanel.hidden = true;
    loading.hidden = false;
    loading.textContent = "Verifying the saved archives…";
    try {
      const response = await fetchData("/api/data", { cache: "no-store" });
      let payload;
      try { payload = await response.json(); }
      catch (_) { throw { kind: "data_error", error: `Unreadable server response (${response.status}).` }; }
      if (!response.ok) throw payload;
      data = payload;
      state = state || workflow.initialState(data);
      render();
    } catch (error) {
      showError(error?.kind ? error : { kind: "network_error", error: "Could not check the saved files. Make sure that run_app.py is still running.", problems: [String(error.message || error)] });
    } finally { verifying = false; }
  }
  root.addEventListener("submit", event => event.preventDefault());
  root.addEventListener("change", event => {
    const target = event.target;
    if (target.type !== "radio") return;
    const value = ["replicate", "cap", "draws"].includes(target.name) ? Number(target.value) : target.value;
    dispatch({ type: "select", name: target.name, value }, target.id);
  });
  root.addEventListener("toggle", event => {
    if (!data || event.target.tagName !== "DETAILS") return;
    state = workflow.transition(data, state, { type: "detail", id: event.target.id, open: event.target.open });
  }, true);
  root.addEventListener("click", event => {
    const target = event.target.closest("[data-action]");
    if (!target || target.disabled) return;
    const action = target.dataset.action, value = target.dataset.value;
    event.preventDefault();
    if (action === "verify") { verify(); return; }
    if (action === "report") { if (data && !verifying) showReport(target); return; }
    if (action === "provenance") {
      if (!data) return;
      state = workflow.transition(data, state, { type: "detail", id: "provenance", open: true });
      render();
      document.querySelector("#provenance summary")?.focus();
      return;
    }
    const selectionActions = ["method", "chart", "reliability", "failure"];
    const transition = selectionActions.includes(action)
      ? { type: "select", name: action, value: action === "failure" ? Number(value) : value }
      : { type: action, value: action === "stage" ? Number(value) : value };
    const focus = selectionActions.includes(action) ? target.id : "stage-heading";
    dispatch(transition, focus);
  });
  return { verify, dispatch, getState: () => state, getData: () => data };
}

export { renderPage, mount, molecule, configurationMap, errorChart, methodTable, comparison };
