// Builds the evidence tables and charts from the checked study data.
// Every value and its text come from the saved files; nothing is calculated here.

const CHART_WIDTH = 760;
const LABEL_WIDTH = 240;
const VALUE_WIDTH = 180;

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function settingKey(state) {
  return `S${state.draws}_k${state.cap}`;
}

function selectView(data, state) {
  const replicate = data.replicates.find((item) => item.replicate === state.replicate);
  if (!replicate) {
    throw new Error(`replicate ${state.replicate} is not in the saved data`);
  }
  const setting = replicate.settings[settingKey(state)];
  if (!setting) {
    throw new Error(`setting ${settingKey(state)} is not in the saved data`);
  }
  return { replicate, setting };
}

function methodLabels(data) {
  const labels = {};
  for (const method of data.methods) {
    labels[method.id] = method.label;
  }
  return labels;
}

function preparationFor(replicate, instanceId) {
  return replicate.preparation.find((item) => item.instance_id === instanceId);
}

// Headers are static markup; every data value reaching a cell is escaped by the caller.
function table(label, headers, bodyHtml, className = "") {
  const headerCells = headers.map((header) => `<th scope="col">${header}</th>`).join("");
  return (
    `<div class="table-scroll" tabindex="0" role="region" aria-label="${escapeHtml(label)}">` +
    `<table class="${className}"><caption>${escapeHtml(label)}</caption>` +
    `<thead><tr>${headerCells}</tr></thead>${bodyHtml}</table></div>`
  );
}

function reportLink(data, text) {
  const report = data.provenance.report;
  if (report.status === "matches") {
    return `<button type="button" class="text-button" data-action="report">${escapeHtml(text || report.path)}</button>`;
  }
  return `<code>${escapeHtml(report.path)}</code> (changed since its hash was saved; compare before relying on this text)`;
}

function renderStatus(data, state) {
  const { replicate, setting } = selectView(data, state);
  const gate = data.gate;
  const notApplied = gate.status === "not_applied";
  const robustness = gate.per_replicate.filter(
    (item) => item.replicate !== gate.primary_replicate
  );
  const robustnessText = robustness.length
    ? `Replicates ${robustness.map((item) => item.replicate).join(", ")} are robustness reports; ` +
      (robustness.every((item) => item.status === "not_applied")
        ? "their saved summaries also leave the gate unevaluated."
        : "see their saved gate records.")
    : "";
  const reasons = gate.reasons.length
    ? `Saved reason: “${escapeHtml(gate.reasons.join(" "))}” `
    : "";
  const continueNote = notApplied
    ? "The saved <code>continue: false</code> field belongs to a gate that was never evaluated, so it is not shown as a failed improvement test. "
    : "";
  const everyReplicatePassed = data.replicates.every((item) => item.correctness_gate_passed);
  let settingNote = "";
  if (setting.counts.failed > 0) {
    settingNote = `This setting contains ${setting.counts.failed} failed row(s); the affected comparison is incomplete.`;
  } else if (notApplied) {
    settingNote =
      "This setting has no failed rows, but the gate stays not applied: the run has failed rows at an evaluation geometry.";
  }
  return (
    `<div class="status-card ${notApplied ? "gate-not-applied" : "gate-applied"}">` +
    `<p class="status-title">H₆ improvement gate: <strong>${escapeHtml(gate.label)}</strong></p>` +
    `<p>${escapeHtml(gate.display.detail)}</p>` +
    `<p class="status-small">${reasons}${continueNote}${escapeHtml(robustnessText)}</p></div>` +
    `<div class="status-card status-correctness">` +
    `<p class="status-title">H₄ correctness gate: <strong>${replicate.correctness_gate_passed ? "Passed" : "Not passed"}</strong></p>` +
    `<p>${escapeHtml(replicate.display.label)}: ${escapeHtml(replicate.display.correctness_gate)} H₄ rows at r = 1.0 Å.` +
    `${everyReplicatePassed ? " Passed in every replicate." : ""} It checks the pipeline; it is not the improvement comparison.</p></div>` +
    `<div class="status-card status-counts">` +
    `<p class="status-title">Rows in ${escapeHtml(replicate.display.label)}</p>` +
    `<p>Whole run: ${escapeHtml(replicate.display.totals)}.<br>This setting (${escapeHtml(setting.display.label)}, H₆): ${escapeHtml(setting.display.counts)}.</p>` +
    `<p class="status-small">${escapeHtml(settingNote)} <a href="#failures">Failure details</a></p></div>`
  );
}

function renderSelectionSummary(data, state) {
  const { replicate, setting } = selectView(data, state);
  const kind = setting.is_primary
    ? "the primary setting"
    : "a non-primary setting, shown descriptively";
  return escapeHtml(
    `Showing ${replicate.display.label} at ${setting.display.label}: ${kind}. All three H₆ geometries are shown.`
  );
}

function renderAxis(data, top, bottom, left, width) {
  const parts = [];
  data.axis.ticks.forEach((tick, index) => {
    const x = (left + (tick / data.axis.max) * width).toFixed(1);
    parts.push(`<line class="grid" x1="${x}" x2="${x}" y1="${top}" y2="${bottom}"></line>`);
    parts.push(
      `<text class="tick" x="${x}" y="${bottom + 16}" text-anchor="middle">${escapeHtml(data.axis.tick_labels[index])}</text>`
    );
  });
  return parts.join("");
}

function renderAccuracyChart(data, state) {
  const { replicate, setting } = selectView(data, state);
  const labels = methodLabels(data);
  const barArea = CHART_WIDTH - LABEL_WIDTH - VALUE_WIDTH;
  const barHeight = 20;
  const parts = [];
  let y = 6;
  for (const geometry of setting.geometries) {
    parts.push(`<text class="group-label" x="0" y="${y + 15}">H₆ ${escapeHtml(geometry.label)}</text>`);
    y += 24;
    for (const group of geometry.groups) {
      const middle = y + barHeight / 2 + 4;
      parts.push(
        `<text class="bar-label" x="${LABEL_WIDTH - 8}" y="${middle}" text-anchor="end">${escapeHtml(labels[group.method])}</text>`
      );
      if (group.mean_absolute_error === null) {
        // A missing value gets a mark and its count, never a zero-length bar.
        parts.push(
          `<text class="bar-missing" x="${LABEL_WIDTH + 4}" y="${middle}">× no saved value (${group.completed} of ${group.planned} rows completed)</text>`
        );
      } else {
        const width = Math.max((group.mean_absolute_error / data.axis.max) * barArea, 1);
        const partial = group.error_basis !== "all_planned_rows";
        const valueText = partial
          ? `${group.display.error_short} · partial ${group.completed}/${group.planned} rows`
          : group.display.error_short + (group.deterministic ? " · 1 deterministic row" : "");
        parts.push(
          `<rect class="bar method-${escapeHtml(group.method)}${partial ? " incomplete" : ""}" ` +
            `x="${LABEL_WIDTH}" y="${y}" width="${width.toFixed(1)}" height="${barHeight}">` +
            `<title>${escapeHtml(`${labels[group.method]}, H₆ ${geometry.label}: ${group.display.error} Ha; rows ${group.display.rows}`)}</title></rect>`
        );
        parts.push(
          `<text class="bar-value${partial ? " warn" : ""}" x="${(LABEL_WIDTH + width + 6).toFixed(1)}" y="${middle}">${escapeHtml(valueText)}</text>`
        );
      }
      y += barHeight + 6;
    }
    y += 10;
  }
  const axisTop = 4;
  const height = y + 40;
  return (
    `<svg class="chart" viewBox="0 0 ${CHART_WIDTH} ${height}" role="img" ` +
    `aria-labelledby="accuracy-chart-title accuracy-chart-desc">` +
    `<title id="accuracy-chart-title">Saved mean absolute error by source, ${escapeHtml(replicate.display.label)}, ${escapeHtml(setting.display.label)}</title>` +
    `<desc id="accuracy-chart-desc">Horizontal bars in hartree for the four sources at each H₆ geometry. The table below lists the same values.</desc>` +
    `<defs><pattern id="accuracy-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">` +
    `<rect class="hatch-back" width="6" height="6"></rect><line class="hatch-line" x1="0" y1="0" x2="0" y2="6"></line></pattern></defs>` +
    renderAxis(data, axisTop, y, LABEL_WIDTH, barArea) +
    parts.join("") +
    `<text class="axis-title" x="${LABEL_WIDTH + barArea / 2}" y="${y + 34}" text-anchor="middle">Mean absolute error (Ha), fixed axis</text>` +
    `</svg>`
  );
}

function renderAccuracyCaption(data, state) {
  const { replicate, setting } = selectView(data, state);
  const sampled = setting.geometries[0].groups.find((group) => !group.deterministic);
  const incomplete = setting.geometries.flatMap((geometry) =>
    geometry.groups
      .filter((group) => group.error_basis !== "all_planned_rows")
      .map((group) => `${methodLabels(data)[group.method]} at H₆ ${geometry.label} (${group.display.rows})`)
  );
  const incompleteText = incomplete.length
    ? ` Incomplete here: ${incomplete.join("; ")}.`
    : " Every group in this setting is complete.";
  return escapeHtml(
    `Saved mean absolute error against the fixed-particle-sector minimum, in hartree, for ${replicate.display.label} at ${setting.display.label}. ` +
      `Each sampled source averages ${sampled.planned} planned repetition rows; CISD-informed is one deterministic row per geometry and cap and uses no draws. ` +
      "No interval is drawn on a single source: the saved intervals belong to paired differences, listed below. " +
      "Hatched bars mark incomplete groups, whose saved mean covers completed rows only; a missing value is never drawn as zero. " +
      "The axis stays fixed across every setting." +
      incompleteText
  );
}

function preparationText(method, preparation) {
  if (method === "circuit_optimized") {
    return `Circuit fit ${preparation.display.fit}`;
  }
  if (method === "circuit_zero") {
    return "No fit (all parameters zero)";
  }
  if (method === "uniform_valid") {
    return "None";
  }
  return `CISD solve ${preparation.display.cisd}`;
}

function renderAccuracyTable(data, state) {
  const { replicate, setting } = selectView(data, state);
  const labels = methodLabels(data);
  const bodies = setting.geometries.map((geometry) => {
    const preparation = preparationFor(replicate, geometry.instance_id);
    const rows = geometry.groups.map((group, index) => {
      const partial = group.error_basis !== "all_planned_rows";
      const geometryCell =
        index === 0
          ? `<th scope="rowgroup" rowspan="${geometry.groups.length}">H₆ ${escapeHtml(geometry.label)}</th>`
          : "";
      const marker = partial ? `<span class="warn-mark" aria-hidden="true">⚠ </span>` : "";
      return (
        `<tr class="${partial ? "row-incomplete" : ""}">${geometryCell}` +
        `<th scope="row"><span class="swatch method-${escapeHtml(group.method)}" aria-hidden="true"></span>${escapeHtml(labels[group.method])}</th>` +
        `<td>${escapeHtml(group.display.draws)}</td>` +
        `<td class="num">${marker}${escapeHtml(group.display.error)}</td>` +
        `<td class="num">${escapeHtml(group.display.rows)}</td>` +
        `<td class="num">${escapeHtml(group.display.dimension)} <span class="muted">(max ${group.max_dimension})</span></td>` +
        `<td class="num">${escapeHtml(group.display.underfilled)}</td>` +
        `<td>${escapeHtml(preparationText(group.method, preparation))}</td></tr>`
      );
    });
    return `<tbody>${rows.join("")}</tbody>`;
  });
  return table(
    `Saved mean absolute error by source, ${replicate.display.label}, ${setting.display.label}`,
    [
      "Geometry",
      "Source",
      "Draws per repetition (S)",
      "Saved MAE (Ha)",
      "Rows completed / planned",
      "Subspace dimension: mean (range)",
      "Underfilled rows",
      "One-time preparation cost",
    ],
    bodies.join(""),
    "data-table"
  );
}

// Compact cells leave the interval meaning to one shared note below the table.
function differenceCell(difference, compact = false) {
  if (difference === null) {
    return `<td class="missing">not saved (comparison incomplete)</td>`;
  }
  const degenerate = difference.degenerate_interval ? " (zero width)" : "";
  const meaning = compact ? "" : `<span class="meaning">${escapeHtml(difference.display.meaning)}</span>`;
  return (
    `<td><span class="num">${escapeHtml(difference.display.value)}</span><br>` +
    `<span class="num">${escapeHtml(difference.display.interval)}${degenerate}</span>${meaning}</td>`
  );
}

function intervalNote(entries, field) {
  const usable = entries.map((entry) => entry[field]).filter((item) => item !== null);
  const typical = usable.find((item) => !item.degenerate_interval) || usable[0];
  return typical ? typical.display.meaning : "no saved interval at this setting (comparison incomplete)";
}

function renderComparisonTable(data, state) {
  const { replicate, setting } = selectView(data, state);
  const rows = setting.geometries.map((geometry) => {
    const comparison = geometry.comparison;
    const header = `<th scope="row">H₆ ${escapeHtml(geometry.label)}</th>`;
    if (!comparison.complete) {
      const counts = geometry.groups
        .filter((group) => group.failed > 0)
        .map((group) => `${methodLabels(data)[group.method]}: ${group.display.rows}`)
        .join("; ");
      return (
        `<tr class="row-incomplete">${header}<td colspan="3" class="missing">` +
        `<span class="warn-mark" aria-hidden="true">⚠ </span>${escapeHtml(comparison.display.missing_reason)} ` +
        `${escapeHtml(counts)}</td></tr>`
      );
    }
    const zero = comparison.zero_parameter_ablation_mean_absolute_error;
    const zeroGroup = geometry.groups.find((group) => group.method === "circuit_zero");
    return (
      `<tr>${header}${differenceCell(comparison.uniform_minus_circuit)}` +
      `${differenceCell(comparison.cisd_minus_circuit)}` +
      `<td class="num">${zero === null ? "not saved" : escapeHtml(zeroGroup.display.error_short)}</td></tr>`
    );
  });
  return table(
    `Saved paired comparisons, ${replicate.display.label}, ${setting.display.label}`,
    [
      "Geometry",
      "Uniform − circuit (Ha) [saved interval]",
      "CISD − circuit (Ha) [saved interval]",
      "Zero-parameter ablation MAE (Ha)",
    ],
    `<tbody>${rows.join("")}</tbody>`,
    "data-table"
  );
}

function renderCostTable(data, state) {
  const { replicate } = selectView(data, state);
  const rows = replicate.preparation.map(
    (item) =>
      `<tr><th scope="row">H₆ ${escapeHtml(item.display.geometry)}</th>` +
      `<td>${escapeHtml(item.display.fit)}</td>` +
      `<td>${escapeHtml(item.display.retained_start)}</td>` +
      `<td class="num">${escapeHtml(item.display.fit_energy)}</td>` +
      `<td class="num">${escapeHtml(item.display.rhf)}</td>` +
      `<td class="num">${escapeHtml(item.display.cisd)}</td>` +
      `<td>${escapeHtml(item.display.circuit)}</td>` +
      `<td class="num">${escapeHtml(item.display.reference)}</td></tr>`
  );
  return table(
    `One-time preparation costs, ${replicate.display.label}, total run ${replicate.display.elapsed}`,
    [
      "Geometry",
      "Circuit fit (objective calls, starts)",
      "Retained fit start",
      "Fitted energy (Ha)",
      "RHF and integrals",
      "CISD solve",
      "Logical circuit",
      "Scoring reference (not a method cost)",
    ],
    `<tbody>${rows.join("")}</tbody>`,
    "data-table"
  );
}

// Shape as well as colour tells the sources apart.
function marker(method, x, y, className, title) {
  const at = (value) => Number(value.toFixed(1));
  const shapes = {
    circuit_optimized: ["circle", `cx="${at(x)}" cy="${at(y)}" r="6.5"`],
    circuit_zero: ["path", `d="M${at(x)} ${at(y - 7)}L${at(x + 7)} ${at(y + 6)}L${at(x - 7)} ${at(y + 6)}Z"`],
    uniform_valid: ["rect", `x="${at(x - 6)}" y="${at(y - 6)}" width="12" height="12"`],
    cisd_informed: ["path", `d="M${at(x)} ${at(y - 8)}L${at(x + 8)} ${at(y)}L${at(x)} ${at(y + 8)}L${at(x - 8)} ${at(y)}Z"`],
  };
  const [tag, attributes] = shapes[method];
  const tooltip = title ? `<title>${escapeHtml(title)}</title>` : "";
  return `<${tag} ${attributes} class="${className}">${tooltip}</${tag}>`;
}

function renderLegend(data) {
  const items = data.methods.map(
    (method) =>
      `<li><svg class="legend-marker" viewBox="0 0 20 20" aria-hidden="true">${marker(method.id, 10, 10, `dot method-${method.id}`, "")}</svg>${escapeHtml(method.label)}</li>`
  );
  items.push(
    `<li><svg class="legend-marker" viewBox="0 0 20 20" aria-hidden="true">${marker("circuit_optimized", 10, 10, "dot incomplete", "")}</svg>Hollow dashed: incomplete group (mean over completed rows only)</li>`
  );
  return `<ul class="legend">${items.join("")}</ul>`;
}

function renderSensitivityChart(data, state, entries) {
  const labels = methodLabels(data);
  const plotWidth = CHART_WIDTH - LABEL_WIDTH - 30;
  const rowHeight = 30;
  const top = 6;
  const parts = [];
  entries.forEach((entry, index) => {
    const y = top + index * rowHeight + rowHeight / 2;
    const selected = entry.replicate === state.replicate;
    parts.push(
      `<text class="bar-label${selected ? " selected" : ""}" x="${LABEL_WIDTH - 8}" y="${y + 4}" text-anchor="end">Replicate ${entry.replicate}${entry.replicate === data.gate.primary_replicate ? " (primary)" : ""}${selected ? " ◂" : ""}</text>`
    );
    for (const method of data.methods.map((item) => item.id)) {
      const group = entry.groups[method];
      if (group.mean_absolute_error === null) {
        continue;
      }
      const x = LABEL_WIDTH + (group.mean_absolute_error / data.axis.max) * plotWidth;
      const partial = group.error_basis !== "all_planned_rows";
      parts.push(
        marker(
          method,
          x,
          y,
          `dot method-${method}${partial ? " incomplete" : ""}`,
          `Replicate ${entry.replicate}, ${labels[method]}: ${group.display.error} Ha`
        )
      );
    }
  });
  const bottom = top + entries.length * rowHeight;
  return (
    `<svg class="chart" viewBox="0 0 ${CHART_WIDTH} ${bottom + 42}" role="img" aria-labelledby="sensitivity-chart-title">` +
    `<title id="sensitivity-chart-title">Saved errors at H₆ ${escapeHtml(data.sensitivity.label)} for each preparation replicate; the table below lists the values.</title>` +
    renderAxis(data, top, bottom, LABEL_WIDTH, plotWidth) +
    parts.join("") +
    `<text class="axis-title" x="${LABEL_WIDTH + plotWidth / 2}" y="${bottom + 32}" text-anchor="middle">Mean absolute error (Ha), same fixed axis</text>` +
    `</svg>`
  );
}

function renderSensitivity(data, state) {
  const key = settingKey(state);
  const sensitivity = data.sensitivity;
  const entries = sensitivity.by_setting[key];
  const { setting } = selectView(data, state);
  const fits = {};
  for (const fit of sensitivity.fits) {
    fits[fit.replicate] = fit;
  }
  const rows = entries.map((entry) => {
    const fit = fits[entry.replicate];
    const selected = entry.replicate === state.replicate;
    const groups = entry.groups;
    const errorCell = (group) => {
      const partial = group.error_basis !== "all_planned_rows";
      return `<td class="num${partial ? " missing" : ""}">${partial ? '<span class="warn-mark" aria-hidden="true">⚠ </span>' : ""}${escapeHtml(group.display.error)}</td>`;
    };
    return (
      `<tr class="${selected ? "row-selected" : ""}">` +
      `<th scope="row">Replicate ${entry.replicate}${entry.replicate === data.gate.primary_replicate ? " (primary)" : ""}${selected ? " (selected)" : ""}</th>` +
      `<td>${escapeHtml(fit.display.retained_start)}</td>` +
      `<td class="num">${escapeHtml(fit.display.fit_energy)}</td>` +
      `<td class="num">${escapeHtml(fit.display.parameter_difference)}</td>` +
      `<td>${escapeHtml(fit.display.fit)}</td>` +
      errorCell(groups.circuit_optimized) +
      errorCell(groups.uniform_valid) +
      errorCell(groups.cisd_informed) +
      differenceCell(entry.cisd_minus_circuit, true) +
      differenceCell(entry.uniform_minus_circuit, true) +
      `</tr>`
    );
  });
  const others = sensitivity.other_geometries.map((item) => item.display).join("; ");
  return (
    `<p class="sensitivity-scope">H₆ ${escapeHtml(sensitivity.label)} at ${escapeHtml(setting.display.label)} (follows the filter), all four preparation replicates.</p>` +
    `<figure class="chart-figure"><div class="chart-scroll">${renderSensitivityChart(data, state, entries)}</div>${renderLegend(data)}` +
    `<figcaption>${escapeHtml(sensitivity.signs[key].display)} Saved values only; the replicates are not averaged.</figcaption></figure>` +
    table(
      `Preparation replicates at H₆ ${sensitivity.label}, ${setting.display.label}`,
      [
        "Replicate",
        "Retained fit start",
        "Fitted energy (Ha)",
        "Largest parameter difference from replicate 0",
        "Circuit fit cost",
        "Optimized circuit MAE (Ha)",
        "Uniform MAE (Ha)",
        "CISD error (Ha)",
        "CISD − circuit (Ha) [saved interval]",
        "Uniform − circuit (Ha) [saved interval]",
      ],
      `<tbody>${rows.join("")}</tbody>`,
      "data-table"
    ) +
    `<p class="note">Saved intervals. CISD − circuit: ${escapeHtml(intervalNote(entries, "cisd_minus_circuit"))}. ` +
    `Uniform − circuit: ${escapeHtml(intervalNote(entries, "uniform_minus_circuit"))}. ` +
    "A zero-width interval means every circuit row in that setting has the same selection.</p>" +
    `<p class="note">The retained fit start is the lower-energy result of the two COBYLA starts (zeros or perturbed). It is unrelated to the zero-parameter ablation source. Other geometries: ${escapeHtml(others)}.</p>`
  );
}

function renderFailures(data, state) {
  const { replicate, setting } = selectView(data, state);
  const scopes = [
    [`This setting (${setting.display.label}), H₆ evaluation rows`, setting.counts],
    ["Whole run, H₆ evaluation rows", replicate.totals.evaluation],
    ["Whole run, H₄ correctness-gate rows", replicate.totals.correctness_gate],
    ["Whole run, all rows", replicate.totals.all],
  ];
  const denominatorRows = scopes.map(
    ([label, counts]) =>
      `<tr><th scope="row">${escapeHtml(label)}</th><td class="num">${counts.planned}</td>` +
      `<td class="num">${counts.completed}</td><td class="num${counts.failed ? " missing" : ""}">${counts.failed}</td></tr>`
  );
  const inSetting = new Set(
    setting.failed_rows.map((row) => `${row.instance_id}|${row.method}|${row.cap}|${row.seed}|${row.draws}`)
  );
  const failedRows = replicate.failed_rows.map((row) => {
    const here = inSetting.has(`${row.instance_id}|${row.method}|${row.cap}|${row.seed}|${row.draws}`);
    return (
      `<tr class="${here ? "row-selected" : ""}"><th scope="row">${escapeHtml(row.display.identity)}</th>` +
      `<td>${here ? "Yes" : "No"}</td><td><code>${escapeHtml(row.failure)}</code></td>` +
      `<td class="null">${escapeHtml(row.display.energy)}</td>` +
      `<td class="null">${escapeHtml(row.display.error)}</td>` +
      `<td class="null">${escapeHtml(row.display.absolute_error)}</td>` +
      `<td class="num">${escapeHtml(row.display.dense_energy)}</td>` +
      `<td class="num">${escapeHtml(row.display.sqd_dense_agreement)}</td>` +
      `<td class="num">${escapeHtml(row.display.spin_square)}</td>` +
      `<td class="num">${row.dimension === null ? "null" : row.dimension}</td>` +
      `<td><code>${escapeHtml(JSON.stringify(row.selected_strings))}</code></td></tr>`
    );
  });
  const same = data.failures.same_identities_in_all_replicates
    ? `The same failed-row identities occur in all ${data.replicates.length} replicates (checked from each rows.json).`
    : "The failed-row identities differ between replicates; inspect each one.";
  return (
    `<p class="gate-pair"><strong>H₄ correctness gate:</strong> ${replicate.correctness_gate_passed ? "passed" : "not passed"} · ` +
    `<strong>H₆ improvement gate:</strong> ${escapeHtml(data.gate.label.toLowerCase())}</p>` +
    table(
      `Planned, completed and failed rows, ${replicate.display.label}`,
      ["Scope", "Planned", "Completed", "Failed"],
      `<tbody>${denominatorRows.join("")}</tbody>`,
      "data-table compact"
    ) +
    (failedRows.length
      ? table(
          `Failed rows in ${replicate.display.label}; result fields stay null`,
          [
            "Failed row",
            "In this setting",
            "Failure",
            "energy",
            "error",
            "absolute_error",
            "Dense check minimum (Ha), recorded",
            "Recorded |E_SQD − E_dense| (Ha)",
            "⟨S²⟩ of dense vector",
            "Dimension",
            "Selected strings",
          ],
          `<tbody>${failedRows.join("")}</tbody>`,
          "data-table failed-rows"
        )
      : `<p>No failed rows in ${escapeHtml(replicate.display.label)}.</p>`) +
    `<p class="note">${escapeHtml(same)} The dense check minimum is recorded only as the cross-check that failed the row; the frozen rule does not substitute it for the missing result.</p>`
  );
}

function renderProvenanceExecution(data) {
  const protocol = data.protocol;
  return (
    `${escapeHtml(data.execution.label)} Mode <code>${escapeHtml(data.execution.mode)}</code>, ` +
    `noise model <code>null</code>, remote execution <code>false</code>. ` +
    `Protocol ${escapeHtml(protocol.name)}, revision ${escapeHtml(protocol.revision)}, frozen ${escapeHtml(protocol.frozen_utc)}` +
    `. ` +
    `This page is a ${escapeHtml(data.kind)}.`
  );
}

function renderProvenanceRuns(data) {
  const rows = data.replicates.map((replicate) => {
    const memory =
      replicate.peak_resident_memory_bytes === null
        ? "not recorded"
        : `${(replicate.peak_resident_memory_bytes / 1e9).toFixed(2)} GB`;
    return (
      `<tr><th scope="row"><code>${escapeHtml(replicate.run_id)}</code></th>` +
      `<td class="num">${escapeHtml(replicate.python_hash_seed)}</td>` +
      `<td>${replicate.primary ? "primary" : "robustness"}</td>` +
      `<td><code>${escapeHtml(replicate.status)}</code></td>` +
      `<td>${escapeHtml(replicate.started_utc)}</td><td>${escapeHtml(replicate.finished_utc)}</td>` +
      `<td class="num">${escapeHtml(replicate.display.elapsed)}</td><td class="num">${memory}</td></tr>`
    );
  });
  return table(
    "Original evaluation runs (archive directory names)",
    ["Run ID", "PYTHONHASHSEED", "Role", "Status", "Started (UTC)", "Finished (UTC)", "Elapsed", "Peak memory"],
    `<tbody>${rows.join("")}</tbody>`,
    "data-table"
  );
}

function renderProvenanceReport(data) {
  const report = data.provenance.report;
  const status = {
    matches: "matches its saved hash",
    differs: "differs from its saved hash",
    missing: "is missing",
  }[report.status];
  return (
    `${reportLink(data, report.path)}: current file ${escapeHtml(status || report.status)}. ` +
    `Saved SHA-256 <code>${escapeHtml(report.pinned_sha256)}</code>.`
  );
}

function renderProvenanceInputs(data) {
  const rows = data.provenance.inputs.map(
    (item) =>
      `<tr><th scope="row"><code>${escapeHtml(item.path)}</code></th>` +
      `<td><code class="hash">${escapeHtml(item.sha256)}</code></td><td>${escapeHtml(item.status)}</td></tr>`
  );
  return (
    `<p class="note">Every file below was hashed when this page loaded and matched the saved hash in <code>${escapeHtml(data.provenance.pinned_manifest)}</code>.</p>` +
    table("Pinned inputs and SHA-256", ["Path", "SHA-256", "Status"], `<tbody>${rows.join("")}</tbody>`, "data-table hashes")
  );
}

function renderAll(data, state) {
  return {
    status: renderStatus(data, state),
    "selection-summary": renderSelectionSummary(data, state),
    "accuracy-chart": renderAccuracyChart(data, state),
    "accuracy-caption": renderAccuracyCaption(data, state),
    "accuracy-table": renderAccuracyTable(data, state),
    "comparison-table": renderComparisonTable(data, state),
    "cost-table": renderCostTable(data, state),
    "sensitivity-body": renderSensitivity(data, state),
    "failure-body": renderFailures(data, state),
    "report-link-failures": reportLink(data, data.provenance.report.path),
    "provenance-execution": renderProvenanceExecution(data),
    "provenance-runs": renderProvenanceRuns(data),
    "provenance-report": renderProvenanceReport(data),
    "provenance-inputs": renderProvenanceInputs(data),
  };
}

function renderError(payload) {
  const titles = {
    provenance_error: "Data provenance error",
    data_error: "Saved data error",
    network_error: "Evidence unavailable",
    runtime_error: "Local server unavailable",
  };
  const problems = (payload.problems || []).map((problem) => `<li><code>${escapeHtml(problem)}</code></li>`).join("");
  return (
    `<h2>${escapeHtml(titles[payload.kind] || "Error")}</h2>` +
    `<p>${escapeHtml(payload.error || "Unknown error.")}</p>` +
    (problems ? `<ul>${problems}</ul>` : "") +
    "<p>No results are displayed: showing unverified, stale or invented values would misrepresent the saved evidence.</p>"
  );
}

export { renderAll, renderError, escapeHtml, settingKey };
