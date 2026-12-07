const api = '/api/dataset-ingestion';
const $ = (id) => document.getElementById(id);
let activeLock = null;

async function read(response) {
  const data = await response.json().catch(() => ({ detail: 'Invalid response' }));
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail));
  return data;
}
function selected() { return [...document.querySelectorAll('.di-check:checked')].map((x) => x.value); }
function show(value) { $('output').textContent = typeof value === 'string' ? value : JSON.stringify(value, null, 2); }
function setStatus(message, tone = 'neutral') { $('workflow-status').textContent = message; $('workflow-status').dataset.tone = tone; }
function updateSelection() {
  const count = selected().length;
  $('selection-count').textContent = `${count} page${count === 1 ? '' : 's'} selected`;
  $('lock').disabled = count === 0;
  $('preflight').disabled = !activeLock;
  $('ingest').disabled = !activeLock;
}
function invalidateLock(message = 'Selection changed. Create a new source lock before preflight.') {
  activeLock = null;
  $('lock-id').textContent = 'Not locked';
  setStatus(message, 'warning');
  updateSelection();
}
function card(row) {
  const shortId = `${row.sample_id.slice(0, 12)}…${row.sample_id.slice(-8)}`;
  return `<label class="di-card">
    <input class="di-check" type="checkbox" value="${row.sample_id}" checked>
    <span class="di-card__image"><img src="${api}/objects/${row.sample_id}/thumbnail" loading="lazy" alt="Candidate music page ${shortId}"></span>
    <span class="di-card__body"><code title="${row.sample_id}">${shortId}</code><strong>NEW</strong></span>
  </label>`;
}
function render(data) {
  const candidates = (data.objects || []).filter((row) => row.state === 'new');
  const hidden = data.counts?.already_ingested || 0;
  const incomplete = data.counts?.incomplete || 0;
  $('summary').innerHTML = `<strong>${candidates.length} new page${candidates.length === 1 ? '' : 's'}</strong><span>${hidden} previously ingested hidden · ${incomplete} incomplete</span>`;
  $('objects').innerHTML = candidates.map(card).join('') || '<p class="di-empty">No new complete objects are available to ingest.</p>';
  document.querySelectorAll('.di-check').forEach((box) => box.addEventListener('change', () => invalidateLock()));
  activeLock = null;
  $('lock-id').textContent = 'Not locked';
  updateSelection();
}
async function post(path, body) { return read(await fetch(`${api}/${path}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })); }
$('scan').onclick = async () => {
  try {
    setStatus('Scanning committed source objects…', 'working');
    const data = await read(await fetch(`${api}/scan`, { cache: 'no-store' }));
    render(data); show(data);
    setStatus('Scan complete. All new pages are selected by default.', 'success');
  } catch (error) { show(error.message); setStatus('Scan failed. No source state was changed.', 'error'); }
};
$('select-new').onclick = () => { document.querySelectorAll('.di-check').forEach((x) => { x.checked = true; }); invalidateLock('All new pages selected. Create the source lock.'); };
$('clear-selection').onclick = () => { document.querySelectorAll('.di-check').forEach((x) => { x.checked = false; }); invalidateLock('Selection cleared.'); };
$('lock').onclick = async () => {
  try {
    setStatus('Creating an immutable lock for the selected source pages…', 'working');
    activeLock = await post('lock', { sample_ids: selected() });
    $('lock-id').textContent = activeLock.lock_id; show(activeLock);
    setStatus('Source lock created. Preflight will use only this snapshot.', 'success'); updateSelection();
  } catch (error) { activeLock = null; show(error.message); setStatus('Lock creation failed.', 'error'); updateSelection(); }
};
$('preflight').onclick = async () => {
  try {
    setStatus('Running read-only preflight…', 'working');
    const data = await post('preflight', { sample_ids: selected(), lock_id: activeLock.lock_id }); show(data);
    setStatus(data.ready ? 'Preflight passed. Review the evidence before ingesting.' : 'Preflight found failures. Ingestion is blocked.', data.ready ? 'success' : 'error');
    $('ingest').disabled = !data.ready;
  } catch (error) { show(error.message); setStatus('Preflight failed. Ingestion is blocked.', 'error'); $('ingest').disabled = true; }
};
$('ingest').onclick = async () => {
  if (!activeLock || !window.confirm('Publish candidate tiles from the locked source snapshot?')) return;
  try {
    setStatus('Publishing candidate tiles and ingestion manifest…', 'working');
    const data = await post('ingest', { sample_ids: selected(), lock_id: activeLock.lock_id }); show(data);
    setStatus('Ingestion committed. Rescanning…', 'success'); await $('scan').onclick();
  } catch (error) { show(error.message); setStatus('Ingestion failed. The locked selection was not changed.', 'error'); }
};
updateSelection();
