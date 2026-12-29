// Check the live experiment controls. No browser or Qiskit is needed.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { mountLiveExperiment } from '../../app/src/live_experiment.js';

const tick = () => new Promise(resolve => setImmediate(resolve));

function page() {
  const ids = ['run', 'collect', 'download', 'shots', 'cap', 'status', 'results', 'summary', 'output', 'execution'].map(id => `chem-lab-${id}`);
  function element() {
    return {listeners: {}, children: [], disabled: false, hidden: false, textContent: '', value: '',
      addEventListener(name, callback) {this.listeners[name] = callback;},
      append(item) {this.children.push(item);}, replaceChildren() {this.children = [];},
      click() {if (!this.disabled) this.listeners.click?.();},
    };
  }
  const elements = Object.fromEntries(ids.map(id => [id, element()]));
  elements['chem-lab-shots'].value = '512'; elements['chem-lab-cap'].value = '2';
  return {elements, doc: {getElementById: id => elements[id], createElement: element}};
}
function record(status = 'complete') {
  return {schema: 'chemscope-live-lab', status, requested_shots: 512, cap: 2, job_id: 'one-job', execution_label: 'sampled ideal',
    analysis: status === 'complete' ? {selection: {valid_shots: 500, rejected_shots: 12, total_shots: 512, selected_strings: [3,5], dimension: 4}, mapping: {agreement_fraction: 1}, rows: [{label: 'Backend-selected', preparation: 'archived fit', projection: {dimension: 4, total_energy_hartree: -2.12, error_hartree: .04}}]} : null};
}

test('startup never submits; no backend disables execution', () => {
  const p = page(); let count = 0;
  mountLiveExperiment(p.doc, {submit() {count++;}}, () => {});
  assert.equal(count, 0);
  assert.match(p.elements['chem-lab-status'].textContent, /No job has run/);
  const local = page(); mountLiveExperiment(local.doc, null, () => {});
  assert.equal(local.elements['chem-lab-run'].disabled, true);
});

test('rapid clicks submit once and download preserves raw record', async () => {
  const p = page(); let count = 0; let finish; let output;
  const pending = new Promise(resolve => {finish = resolve;});
  mountLiveExperiment(p.doc, {submit(shots,cap) {count++; assert.equal(shots,512); assert.equal(cap,2); return pending;}}, (...args) => {output = args;});
  p.elements['chem-lab-run'].click(); p.elements['chem-lab-run'].click();
  assert.equal(count, 1);
  finish(JSON.stringify(record())); await tick();
  assert.equal(p.elements['chem-lab-results'].children.length, 1);
  assert.match(p.elements['chem-lab-summary'].textContent, /12 particle-sector rejected/);
  p.elements['chem-lab-download'].click(); await tick();
  assert.equal(JSON.parse(output[2]).job_id, 'one-job');
  assert.equal(p.elements['chem-lab-run'].disabled, true);
});

test('bridge interruption collects the existing job without resubmission', async () => {
  const p = page(); let submits = 0; let collects = 0;
  mountLiveExperiment(p.doc, {async submit() {submits++; throw Error('interrupted');}, async collect() {collects++; return record();}}, () => {});
  p.elements['chem-lab-run'].click(); await tick();
  assert.equal(p.elements['chem-lab-collect'].disabled, false);
  p.elements['chem-lab-collect'].click(); await tick();
  assert.equal(submits, 1); assert.equal(collects, 1);
  assert.equal(p.elements['chem-lab-results'].children.length, 1);
});

test('refused and pending records retain export without invented energies', async () => {
  const p = page();
  mountLiveExperiment(p.doc, {async submit() {return record('pending');}, async collect() {return record('refused');}}, () => {});
  p.elements['chem-lab-run'].click(); await tick();
  assert.equal(p.elements['chem-lab-results'].children.length, 0);
  p.elements['chem-lab-collect'].click(); await tick();
  assert.equal(p.elements['chem-lab-results'].children.length, 0);
  assert.equal(p.elements['chem-lab-download'].disabled, false);
});

test('mismatched request refuses display and retains record', async () => {
  const p = page(); const value = record(); value.cap = 4;
  mountLiveExperiment(p.doc, {async submit() {return value;}}, () => {});
  p.elements['chem-lab-run'].click(); await tick();
  assert.match(p.elements['chem-lab-status'].textContent, /settings differ/);
  assert.equal(p.elements['chem-lab-results'].children.length, 0);
});

test('the page has every control once and announces the status', () => {
  const html = readFileSync(new URL('../../app/index.html', import.meta.url), 'utf8');
  const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map(match => match[1]);
  assert.equal(ids.length, new Set(ids).size);
  for (const id of Object.keys(page().elements)) assert.ok(ids.includes(id), id);
  assert.match(html, /id="chem-lab-status"[^>]+aria-live="polite"/);
});
