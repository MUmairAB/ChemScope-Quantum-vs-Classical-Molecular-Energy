// Runs one small H₄ circuit and shows it next to three classical selections.
// It never replaces a saved study result.

function mountLiveExperiment(doc, bridge, offerDownload) {
  const get = id => doc.getElementById(id);
  const run = get('chem-lab-run');
  const collect = get('chem-lab-collect');
  const download = get('chem-lab-download');
  const shots = get('chem-lab-shots');
  const cap = get('chem-lab-cap');
  const status = get('chem-lab-status');
  let attempted = false;
  let busy = false;
  let record = null;
  let requested = null;

  function controls() {
    run.disabled = !bridge || busy || attempted;
    shots.disabled = cap.disabled = busy || attempted;
    collect.disabled = Boolean(!bridge || busy || !attempted || (record && !['pending', 'retrieval_failed'].includes(record.status)));
    download.disabled = busy || !record;
  }

  function render(value) {
    if (!value || value.schema !== 'chemscope-live-lab') throw new Error('Unexpected experiment record.');
    record = value;
    if (requested && (value.requested_shots !== requested.shots || value.cap !== requested.cap)) throw new Error('Returned settings differ; comparison refused.');
    status.textContent = `${value.status}. Job: ${value.job_id ?? 'unavailable'}. ${value.error ?? ''}`;
    get('chem-lab-execution').textContent = value.execution_label;
    const body = get('chem-lab-results');
    body.replaceChildren();
    if (value.analysis) {
      if (value.status !== 'complete') throw new Error('Analysis without a completed job.');
      const selection = value.analysis.selection;
      for (const row of value.analysis.rows) {
        const p = row.projection;
        const tr = doc.createElement('tr');
        for (const text of [row.label, String(p.dimension), p.total_energy_hartree.toFixed(8), (1000 * p.error_hartree).toFixed(3), row.preparation]) {
          const td = doc.createElement('td'); td.textContent = text; tr.append(td);
        }
        body.append(tr);
      }
      get('chem-lab-summary').textContent = `${selection.valid_shots} accepted and ${selection.rejected_shots} particle-sector rejected counts out of ${selection.total_shots}. Selected orbital strings: ${selection.selected_strings.map(s => s.toString(2).padStart(4, '0')).join(', ')}. Actual dimension ${selection.dimension}; cap ${value.cap}. Constant-bit agreement ${(100 * value.analysis.mapping.agreement_fraction).toFixed(2)}%.`;
    } else {
      get('chem-lab-summary').textContent = 'No completed projection. Download the record to retain the job and errors.';
    }
    get('chem-lab-output').hidden = false;
  }

  async function request(operation) {
    if (busy) return;
    busy = true; controls();
    try { const value = await operation(); render(typeof value === 'string' ? JSON.parse(value) : value); }
    catch (error) { status.textContent = `Experiment unavailable: ${error.message}. No substitute result was used.`; }
    finally { busy = false; controls(); }
  }

  run.addEventListener('click', () => {
    if (attempted || busy || !bridge) return;
    attempted = true;
    requested = { shots: Number(shots.value), cap: Number(cap.value) };
    status.textContent = 'Submitting one H₄ circuit…';
    request(() => bridge.submit(requested.shots, requested.cap));
  });
  collect.addEventListener('click', () => request(() => bridge.collect()));
  download.addEventListener('click', async () => {
    if (busy || !record) return;
    busy = true; controls();
    try { await offerDownload('chemscope-live-h4.json', 'application/json', JSON.stringify(record, null, 2)); status.textContent = 'The live record was downloaded.'; }
    catch (error) { status.textContent = `Download failed: ${error.message}`; }
    finally { busy = false; controls(); }
  });
  status.textContent = bridge ? 'Ready. No job has run.' : 'The experiment needs the local server. No job has run.';
  controls();
  return { getRecord: () => record };
}

export { mountLiveExperiment };
