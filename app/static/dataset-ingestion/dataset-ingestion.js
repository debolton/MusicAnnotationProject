'use strict';
const api = '/api/dataset-ingestion';
const $ = (id) => document.getElementById(id);
let activeLock = null;
let preparedIds = null;
let busy = false;
let pendingDeleteId = null;
let scanSerial = 0;
const validId = (id) => /^[0-9a-f]{64}$/.test(id);
const pageWord = (n) => n === 1 ? 'page' : 'pages';
const selected = () => [...document.querySelectorAll('.di-check:checked')].map(box => box.value);

async function read(response) {
  const data = await response.json().catch(() => ({detail: `Unexpected HTTP ${response.status} response` }));
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail));
  return data;
}
async function post(endpoint, payload) {
  return read(await fetch(`${api}/${endpoint}`, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload)}));
}
function status(text = '', tone = 'neutral') {
  const el = $('workflow-status');
  el.hidden = !text;
  el.textContent = text;
  el.dataset.tone = tone;
}
function resetPreparation(message = '') {
  activeLock = null;
  preparedIds = null;
  $('preparation-summary').hidden = true;
  $('preparation-summary').replaceChildren();
  if (message) status(message, 'neutral');
  updateUI();
}
function updateUI() {
  const count = selected().length;
  const available = document.querySelectorAll('.di-check').length;
  const ready = !!(activeLock && preparedIds && count &&
    JSON.stringify(selected()) === JSON.stringify(preparedIds));
  $('selection-count').textContent = `${count} selected`;
  $('selection-count').hidden = !available;
  $('selection-toolbar').hidden = !available;
  $('action-footer').hidden = !available;
  $('prepare').hidden = ready;
  $('ingest').hidden = !ready;
  $('prepare').textContent = `Prepare ${count} ${pageWord(count)}`;
  $('ingest').textContent = `Ingest ${count} ${pageWord(count)}`;
  $('prepare').disabled = busy || !count;
  $('ingest').disabled = busy || !ready;
  $('scan').disabled = busy;
  $('select-new').disabled = busy || ready;
  $('clear-selection').disabled = busy || ready;
  document.querySelectorAll('.di-check').forEach(box => { box.disabled = busy || ready; });
  document.querySelectorAll('.di-delete').forEach(button => { button.disabled = busy || ready; });
}
function card(row) {
  const id = row.sample_id;
  const short = `${id.slice(0, 12)}…${id.slice(-8)}`;
  const label = document.createElement('article');
  label.className = 'di-card';
  const selection = document.createElement('label');
  selection.className = 'di-card__selection';
  const checkbox = document.createElement('input');
  checkbox.type = 'checkbox'; checkbox.className = 'di-check'; checkbox.value = id; checkbox.checked = true;
  checkbox.setAttribute('aria-label', `Select page ${short}`);
  checkbox.addEventListener('change', () => resetPreparation());
  const picture = document.createElement('img');
  picture.src = `${api}/objects/${id}/thumbnail`;
  picture.loading = 'lazy'; picture.alt = `Music page ${short}`;
  picture.addEventListener('error', () => { picture.alt = 'Preview unavailable'; });
  const image = document.createElement('span'); image.className = 'di-card__image'; image.append(picture);
  selection.append(checkbox, image);
  const info = document.createElement('div'); info.className = 'di-card__body';
  const code = document.createElement('code'); code.title = id; code.textContent = short;
  const remove = document.createElement('button'); remove.type = 'button'; remove.className = 'di-delete';
  remove.dataset.sampleId = id; remove.textContent = 'Delete duplicate';
  remove.addEventListener('click', () => openDelete(id));
  info.append(code, remove); label.append(selection, info);
  return label;
}
function render(data) {
  const rows = (data.objects || []).filter(row => row.state === 'new' && validId(row.sample_id));
  const hidden = Number(data.counts?.already_ingested || 0);
  const incomplete = Number(data.counts?.incomplete || 0);
  $('new-count').textContent = `${rows.length} new ${pageWord(rows.length)}`;
  $('summary-detail').textContent = `${hidden} previously ingested hidden${incomplete ? ` · ${incomplete} incomplete` : ''}`;
  $('objects').replaceChildren(...rows.map(card));
  if (!rows.length) {
    const empty = document.createElement('p'); empty.className = 'di-empty';
    empty.textContent = incomplete ? 'No complete new pages. Some source objects need attention.' : 'No new pages to ingest. All available complete pages have already been ingested.';
    $('objects').append(empty);
  }
  resetPreparation();
}
async function scan() {
  if (busy) return;
  const serial = ++scanSerial;
  busy = true; updateUI(); status('Checking for new pages…', 'working');
  try {
    const data = await read(await fetch(`${api}/scan`, {cache:'no-store'}));
    if (serial !== scanSerial) return;
    render(data); status();
  } catch (error) { status(`Unable to refresh pages: ${error.message}`, 'error'); }
  finally { busy = false; updateUI(); }
}
async function prepare() {
  const ids = selected();
  if (!ids.length || busy) return;
  resetPreparation();
  busy = true; updateUI(); status(`Preparing ${ids.length} ${pageWord(ids.length)}…`, 'working');
  try {
    const lock = await post('lock', {sample_ids:ids});
    if (!lock.lock_id) throw new Error('The lock response did not contain a lock ID.');
    activeLock = lock;
    status('Verifying the locked pages…', 'working');
    const report = await post('preflight', {sample_ids:ids, lock_id:lock.lock_id});
    if (report.ready !== true) {
      const failures = (report.objects || report.rows || []).filter(row => row.ok === false || row.error);
      throw new Error(failures.length ? `${failures.length} page(s) failed preflight. ${failures[0].error || 'Check the source evidence.'}` : 'Preflight did not pass. Nothing has been ingested.');
    }
    preparedIds = ids.slice();
    const panel = $('preparation-summary');
    const heading = document.createElement('strong'); heading.textContent = `✓ ${ids.length} ${pageWord(ids.length)} prepared`;
    const detail = document.createElement('span');
    const totals = report.totals || report.counts || {};
    const tileCount = totals.tiles ?? totals.total_tiles ?? report.total_tiles ?? report.tiles;
    detail.textContent = Number.isFinite(Number(tileCount)) && tileCount != null ? ` ${tileCount} tiles verified. Ready to ingest.` : ' All checks passed. Ready to ingest.';
    panel.replaceChildren(heading, detail); panel.hidden = false;
    status();
  } catch (error) {
    preparedIds = null;
    activeLock = null;
    status(`Preparation failed: ${error.message}`, 'error');
  } finally { busy = false; updateUI(); }
}
function openDelete(id) {
  if (busy || activeLock || !validId(id)) return;
  pendingDeleteId = id;
  $('delete-dialog-error').hidden = true;
  $('delete-dialog-id').textContent = `${id.slice(0,12)}…${id.slice(-8)}`;
  $('delete-dialog-id').title = id;
  $('delete-dialog-thumbnail').src = `${api}/objects/${id}/thumbnail`;
  $('delete-dialog').showModal();
}
function closeDelete() { if (!$('delete-dialog-confirm').disabled) $('delete-dialog').close(); }
$('delete-dialog').addEventListener('close', () => { pendingDeleteId = null; $('delete-dialog-thumbnail').removeAttribute('src'); });
$('delete-dialog-cancel').addEventListener('click', closeDelete);
$('delete-dialog-confirm').addEventListener('click', async () => {
  if (!pendingDeleteId || busy || activeLock) return;
  const id = pendingDeleteId;
  const confirm = $('delete-dialog-confirm'); const cancel = $('delete-dialog-cancel');
  confirm.disabled = true; cancel.disabled = true; busy = true; updateUI();
  try {
    await read(await fetch(`${api}/objects/${id}/duplicate`, {method:'DELETE'}));
    $('delete-dialog').close(); busy = false;
    await scan();
  } catch (error) {
    $('delete-dialog-error').textContent = error.message;
    $('delete-dialog-error').hidden = false;
  } finally { busy = false; confirm.disabled = false; cancel.disabled = false; updateUI(); }
});
function openIngest() {
  if (!activeLock || !preparedIds || busy) return;
  if (JSON.stringify(selected()) !== JSON.stringify(preparedIds)) return;
  $('ingest-dialog-description').textContent = `Publish ${preparedIds.length} prepared ${pageWord(preparedIds.length)} to the training dataset?`;
  $('ingest-dialog-error').hidden = true;
  $('ingest-dialog').showModal();
}
$('ingest-dialog-cancel').addEventListener('click', () => { if (!$('ingest-dialog-confirm').disabled) $('ingest-dialog').close(); });
$('ingest-dialog-confirm').addEventListener('click', async () => {
  if (!activeLock || !preparedIds || busy) return;
  const ids = preparedIds.slice(); const lockId = activeLock.lock_id;
  const confirm = $('ingest-dialog-confirm'); const cancel = $('ingest-dialog-cancel');
  confirm.disabled = true; cancel.disabled = true; busy = true; updateUI();
  try {
    status(`Ingesting ${ids.length} ${pageWord(ids.length)}…`, 'working');
    await post('ingest', {sample_ids:ids, lock_id:lockId});
    $('ingest-dialog').close(); busy = false;
    await scan();
    status(`${ids.length} ${pageWord(ids.length)} ingested successfully.`, 'success');
  } catch (error) {
    $('ingest-dialog-error').textContent = error.message;
    $('ingest-dialog-error').hidden = false;
    status(`Ingestion failed: ${error.message}`, 'error');
  } finally { busy = false; confirm.disabled = false; cancel.disabled = false; updateUI(); }
});
$('scan').addEventListener('click', scan);
$('select-new').addEventListener('click', () => { document.querySelectorAll('.di-check').forEach(box => { box.checked = true; }); resetPreparation(); });
$('clear-selection').addEventListener('click', () => { document.querySelectorAll('.di-check').forEach(box => { box.checked = false; }); resetPreparation(); });
$('prepare').addEventListener('click', prepare);
$('ingest').addEventListener('click', openIngest);
updateUI();
scan();
