import { startViewer } from './src/archive_viewer.js';
import { mountLiveExperiment } from './src/live_experiment.js';

async function callServer(path, settings) {
  const response = await fetch(path, settings === undefined ? { cache: 'no-store' } : {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(settings),
  });
  const text = await response.text();
  if (!response.ok) throw new Error(JSON.parse(text).error);
  return text;
}

function offerDownload(name, type, content) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const link = document.createElement('a');
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

mountLiveExperiment(document, {
  submit: (shots, cap) => callServer('/api/experiment', { shots, cap }),
  collect: () => callServer('/api/experiment/collect', {}),
}, offerDownload);

await startViewer(document, {
  loadStudy: () => callServer('/api/study'),
  loadReport: () => callServer('/api/report'),
}, offerDownload);
