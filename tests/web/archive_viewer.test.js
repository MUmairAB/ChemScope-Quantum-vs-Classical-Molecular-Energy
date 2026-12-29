// Check loading, failed checks and the report panel. No browser is needed.
import test from 'node:test';
import assert from 'node:assert/strict';
import { startViewer, parseResponse } from '../../app/src/archive_viewer.js';
import { studyData as data } from './study_data.js';

const success = payload => JSON.stringify({ ok: true, status: 200, payload });
const failure = () => JSON.stringify({ ok: false, status: 422, payload: { kind: 'provenance_error', error: 'Input hash mismatch', problems: ['rows.json'] } });
const tick = () => new Promise(resolve => setImmediate(resolve));

function documentStub() {
  const elements = new Map();
  const doc = { activeElement: null };
  function element(id) {
    if (elements.has(id)) return elements.get(id);
    let markup = '';
    const node = { id, hidden: false, textContent: '', dataset: {}, listeners: {}, generated: [], isConnected: true,
      addEventListener(name, callback) { this.listeners[name] = callback; },
      focus() { doc.activeElement = this; },
      closest() { return this.dataset.action ? this : null; },
      set innerHTML(value) {
        for (const old of this.generated) { elements.get(old).isConnected = false; elements.delete(old); }
        this.generated = []; markup = value;
        for (const match of value.matchAll(/<([a-z][a-z0-9]*)\b([^>]*\bid="([^"]+)"[^>]*)>/g)) {
          const child = element(match[3]); child.tagName = match[1].toUpperCase(); this.generated.push(child.id);
          const attrs = Object.fromEntries([...match[2].matchAll(/([\w-]+)="([^"]*)"/g)].map(part => [part[1], part[2]]));
          child.type = attrs.type; child.name = attrs.name; child.value = attrs.value;
          child.disabled = /\sdisabled(?:\s|$)/.test(match[2]);
          child.dataset = { action: attrs['data-action'], value: attrs['data-value'] };
        }
      },
      get innerHTML() { return markup; },
    };
    elements.set(id, node); return node;
  }
  doc.getElementById = id => elements.get(id) || null;
  doc.querySelector = () => null;
  for (const id of ['app', 'workspace', 'error', 'loading', 'announcement', 'steps', 'view-controls', 'persistent-status', 'controls', 'stage-intro', 'stage-content', 'provenance-panel', 'stage-footer', 'report-panel', 'report-text', 'report-status', 'report-download', 'report-close', 'report-trigger']) element(id);
  element('report-trigger').dataset.action = 'report';
  doc.click = id => {
    const target = element(id);
    if (target.listeners.click) return target.listeners.click();
    return element('app').listeners.click({ target, preventDefault() {} });
  };
  return doc;
}

function server() {
  const calls = { study: 0, report: 0 };
  return {
    calls,
    async loadStudy() { calls.study++; return success(data); },
    async loadReport() { calls.report++; return success({ name: 'report.md', text: '# Saved report\n<script>text only</script>', sha256: 'original-hash' }); },
  };
}

test('server replies are parsed and malformed replies fail', () => {
  assert.deepEqual(parseResponse(success(data)).payload, data);
  for (const invalid of ['not JSON', '{}', 'null', '{"ok":true,"status":200}', success(null)]) {
    assert.throws(() => parseResponse(invalid));
  }
});

test('the page loads at once and rechecks while preserving choices', async () => {
  const doc = documentStub(); const archive = server();
  const controller = await startViewer(doc, archive);
  assert.equal(archive.calls.study, 1);
  assert.deepEqual(controller.getData(), data);
  doc.click('next'); doc.click('next'); doc.click('method-cisd_informed');
  await controller.verify();
  assert.equal(archive.calls.study, 2);
  assert.equal(controller.getState().stage, 2);
  assert.equal(controller.getState().method, 'cisd_informed');
  assert.equal(doc.getElementById('workspace').hidden, false);
});

test('failed recheck clears every result and recovers the selected stage', async () => {
  const doc = documentStub(); const archive = server();
  const controller = await startViewer(doc, archive);
  doc.click('next');
  archive.loadStudy = async () => failure();
  await controller.verify();
  assert.equal(controller.getData(), null);
  assert.equal(doc.getElementById('workspace').hidden, true);
  for (const id of ['stage-content', 'provenance-panel', 'controls', 'persistent-status']) assert.equal(doc.getElementById(id).innerHTML, '');
  archive.loadStudy = async () => success(data);
  await controller.verify();
  assert.equal(controller.getState().stage, 1);
});

test('missing server and malformed responses produce errors instead of cached results', async () => {
  for (const method of [undefined, async () => { throw Error('Server stopped'); }, async () => '{}']) {
    const doc = documentStub(); const archive = server(); archive.loadStudy = method;
    const controller = await startViewer(doc, archive);
    assert.equal(controller.getData(), null);
    assert.equal(doc.getElementById('workspace').hidden, true);
    assert.match(doc.getElementById('error').innerHTML, /Local server unavailable/);
  }
});

test('the report is shown as text, checked again and downloaded, with focus restored', async () => {
  const doc = documentStub(); const archive = server();
  let download;
  const controller = await startViewer(doc, archive, (...file) => { download = file; });
  doc.click('report-trigger'); await tick();
  assert.equal(doc.getElementById('report-panel').hidden, false);
  assert.equal(doc.activeElement.id, 'report-close');
  assert.equal(doc.getElementById('report-text').textContent, '# Saved report\n<script>text only</script>');
  assert.equal(doc.getElementById('report-text').innerHTML, '');
  assert.equal(archive.calls.report, 1);
  await doc.click('report-download');
  assert.equal(archive.calls.report, 2);
  assert.deepEqual(download.slice(0, 2), ['report.md', 'text/markdown']);
  assert.match(doc.getElementById('report-status').textContent, /downloaded/);
  doc.click('report-close');
  assert.equal(doc.getElementById('report-text').textContent, '');
  assert.equal(doc.activeElement.id, 'report-trigger');
  assert.equal(controller.getState().stage, 0);
});

test('changed report is refused without replacing or hiding the separately verified data', async () => {
  const doc = documentStub(); const archive = server();
  archive.loadReport = async () => failure();
  const controller = await startViewer(doc, archive);
  doc.click('report-trigger'); await tick();
  assert.equal(doc.getElementById('report-text').textContent, '');
  assert.equal(doc.getElementById('report-download').disabled, true);
  assert.deepEqual(controller.getData(), data);
});

test('report export re-verifies and clears a report that no longer matches', async () => {
  const doc = documentStub(); const archive = server();
  await startViewer(doc, archive);
  doc.click('report-trigger'); await tick();
  archive.loadReport = async () => failure();
  await doc.click('report-download');
  assert.equal(doc.getElementById('report-text').textContent, '');
  assert.equal(doc.getElementById('report-download').disabled, true);
});

test('closing or rechecking while a report loads discards its late response', async () => {
  for (const action of ['close', 'recheck']) {
    const doc = documentStub(); const archive = server(); let resolve;
    archive.loadReport = () => new Promise(done => { resolve = done; });
    const controller = await startViewer(doc, archive);
    doc.click('report-trigger');
    if (action === 'close') doc.click('report-close'); else await controller.verify();
    resolve(success({ text: 'stale report', sha256: 'hash' })); await tick();
    assert.equal(doc.getElementById('report-panel').hidden, true);
    assert.equal(doc.getElementById('report-text').textContent, '');
  }
});
