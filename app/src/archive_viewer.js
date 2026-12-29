// Loads the checked study data and shows the result report.

import { mount } from './pages.js';

function parseResponse(text) {
  const response = JSON.parse(text);
  if (typeof response?.ok !== 'boolean' || !Number.isInteger(response.status) ||
      !response.payload || typeof response.payload !== 'object') {
    throw Error('The server returned an invalid response.');
  }
  return response;
}

async function startViewer(document, archive, offerDownload) {
  const panel = document.getElementById('report-panel');
  const reportText = document.getElementById('report-text');
  const reportStatus = document.getElementById('report-status');
  const download = document.getElementById('report-download');
  const close = document.getElementById('report-close');
  const announcement = document.getElementById('announcement');
  let reportRequest = 0;
  let reportTrigger = null;

  function clearReport() {
    reportRequest += 1;
    reportText.textContent = '';
    reportStatus.textContent = '';
    download.disabled = true;
    panel.hidden = true;
  }

  async function request(operation) {
    try {
      return parseResponse(await operation());
    } catch (error) {
      return { ok: false, status: 503, payload: {
        kind: 'runtime_error', error: 'Could not check the saved study files.',
        problems: [String(error.message || error)],
      } };
    }
  }

  async function fetchArchive() {
    clearReport();
    const response = await request(archive.loadStudy);
    return { ok: response.ok, status: response.status, json: async () => response.payload };
  }

  async function showReport(trigger) {
    clearReport();
    reportTrigger = trigger;
    const current = reportRequest;
    panel.hidden = false;
    reportStatus.textContent = 'Checking the result report…';
    close.focus();
    const response = await request(archive.loadReport);
    if (current !== reportRequest) return;
    if (response.ok) {
      reportText.textContent = response.payload.text;
      reportStatus.textContent = `Result report checked · SHA-256 ${response.payload.sha256}`;
      download.disabled = false;
    } else {
      reportStatus.textContent = response.payload.error;
    }
    announcement.textContent = reportStatus.textContent;
  }

  close.addEventListener('click', () => {
    clearReport();
    if (reportTrigger?.isConnected) reportTrigger.focus();
  });
  download.addEventListener('click', async () => {
    download.disabled = true;
    const current = reportRequest;
    const response = await request(archive.loadReport);
    if (current !== reportRequest) return;
    if (response.ok) {
      offerDownload(response.payload.name, 'text/markdown', response.payload.text);
      reportStatus.textContent = 'The report was downloaded.';
    } else {
      reportText.textContent = '';
      reportStatus.textContent = response.payload.error;
    }
    download.disabled = !response.ok;
    announcement.textContent = reportStatus.textContent;
  });

  const controller = mount(document, fetchArchive, showReport);
  await controller.verify();
  return controller;
}

export { parseResponse, startViewer };
