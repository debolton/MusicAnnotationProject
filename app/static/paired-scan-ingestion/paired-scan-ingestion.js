'use strict';
(() => {
  const BASE = '/api/paired-scan-ingestion';
  const $ = id => document.getElementById(id);
  const state = {batch: null, page: null};
  const message = (text, error = false) => { $('psi-message').textContent = text; $('psi-message').classList.toggle('error', error); };
  const busy = async (button, task) => { button.disabled = true; try { await task(); } catch (e) { message(e.message, true); } finally { button.disabled = false; } };
  async function api(path, options = {}) {
    const response = await fetch(BASE + path, {credentials: 'same-origin', cache: 'no-store', ...options});
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail || data));
    return data;
  }
  const json = (method, body) => ({method, headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  const url = (page, kind) => `${BASE}/batches/${state.batch.batch_id}/pages/${encodeURIComponent(page)}/image/${kind}?v=${Date.now()}`;
  const badge = (text, klass) => { const span = document.createElement('span'); span.className = `psi-badge ${klass}`; span.textContent = text; return span; };
  async function listBatches(preferred) {
    const result = await api('/batches');
    const select = $('psi-batches'); const old = preferred || select.value;
    select.replaceChildren(new Option('Select batch', ''));
    for (const b of result.batches) select.add(new Option(`${b.name} (${b.pages} pages, ${b.state})`, b.batch_id));
    if (result.batches.some(b => b.batch_id === old)) select.value = old;
    if (select.value) await loadBatch();
  }
  async function loadBatch() {
    if (!$('psi-batches').value) { state.batch = null; $('psi-rows').replaceChildren(); return; }
    state.batch = await api(`/batches/${$('psi-batches').value}`);
    const b = state.batch;
    $('psi-summary').textContent = `${b.name} · ${b.source_group} · ${b.pages.length} page(s) · ${b.state} · ${b.pages.filter(p => p.status === 'REVIEWED').length} reviewed`;
    $('psi-rows').replaceChildren();
    for (const p of b.pages) {
      const row = document.createElement('tr');
      const cell = (value) => { const td = document.createElement('td'); td.textContent = value; row.append(td); return td; };
      cell(p.page);
      const reg = document.createElement('td'); reg.append(badge(p.registration?.automatic_gate || 'NOT RUN', p.registration?.automatic_gate === 'PASS' ? 'ok' : 'warn'));
      if (p.registration?.inlier_percentage != null) reg.append(` · ${p.registration.inlier_percentage}% inliers`);
      row.append(reg);
      const status = document.createElement('td'); status.append(badge(p.status, p.status === 'REVIEWED' ? 'ok' : p.status.includes('FAILED') ? 'fail' : 'warn')); row.append(status);
      const action = document.createElement('td'); const button = document.createElement('button'); button.textContent = 'Inspect'; button.disabled = !['REVIEWED', 'NEEDS_REVIEW', 'REGISTRATION_REVIEW'].includes(p.status);
      button.addEventListener('click', () => inspect(p.page)); action.append(button); row.append(action);
      $('psi-rows').append(row);
    }
    $('psi-prepare').disabled = b.state !== 'DRAFT' || !b.pages.every(p => p.status === 'REVIEWED');
    $('psi-publish').disabled = b.state !== 'PREPARED';
    $('psi-lock').textContent = b.lock_id ? `Prepared evidence lock: ${b.lock_id}` : 'No evidence lock prepared.';
  }
  function inspect(page) {
    state.page = page; $('psi-review').hidden = false; $('psi-current-page').textContent = `· ${page}`;
    for (const kind of ['clean', 'returned', 'overlay', 'candidate']) $('psi-image-' + kind).src = url(page, kind);
    $('psi-mask').value = ''; $('psi-notes').value = '';
    $('psi-review').scrollIntoView({behavior: 'smooth', block: 'start'});
  }
  async function review(approved) {
    if (!state.page) throw new Error('Select a page first');
    const notes = $('psi-notes').value.trim();
    if (notes.length < 5) throw new Error('Add meaningful review notes (at least 5 characters)');
    await api(`/batches/${state.batch.batch_id}/pages/${encodeURIComponent(state.page)}/review`, json('POST', {approved, notes}));
    message(`${state.page}: ${approved ? 'approved' : 'returned for correction'}`); await loadBatch();
  }
  $('psi-clean').addEventListener('change', e => $('psi-clean-count').textContent = `${e.target.files.length} clean file(s)`);
  $('psi-returned').addEventListener('change', e => $('psi-returned-count').textContent = `${e.target.files.length} returned file(s)`);
  $('psi-upload').addEventListener('submit', e => { e.preventDefault(); busy(e.submitter, async () => {
    const data = new FormData(e.target); const result = await api('/batches', {method: 'POST', body: data});
    message(`Batch created: ${result.pages} matched pages. Next: align.`); await listBatches(result.batch_id);
  }); });
  $('psi-refresh').addEventListener('click', e => busy(e.target, () => listBatches()));
  $('psi-batches').addEventListener('change', () => loadBatch().catch(e => message(e.message, true)));
  $('psi-align').addEventListener('click', e => busy(e.target, async () => {
    if (!state.batch) throw new Error('Select a batch');
    await api(`/batches/${state.batch.batch_id}/align`, {method: 'POST'}); await loadBatch(); message('Alignment finished. Inspect every page and upload reviewed masks.');
  }));
  $('psi-mask-upload').addEventListener('click', e => busy(e.target, async () => {
    if (!state.page) throw new Error('Select a page');
    const file = $('psi-mask').files[0]; if (!file) throw new Error('Choose a reviewed mask file');
    const body = new FormData(); body.append('mask', file);
    await api(`/batches/${state.batch.batch_id}/pages/${encodeURIComponent(state.page)}/mask`, {method: 'PUT', body});
    message(`Reviewed mask uploaded for ${state.page}. Approval remains separate.`); await loadBatch();
  }));
  $('psi-approve').addEventListener('click', e => busy(e.target, () => review(true)));
  $('psi-reject').addEventListener('click', e => busy(e.target, () => review(false)));
  $('psi-prepare').addEventListener('click', e => busy(e.target, async () => {
    const b = state.batch; if (!b) throw new Error('Select a batch');
    const result = await api(`/batches/${b.batch_id}/prepare`, json('POST', {expected_pages: b.pages.map(p => p.page)}));
    await loadBatch(); message(`Prepared ${result.pages} pages. Review the lock before publishing.`);
  }));
  $('psi-publish').addEventListener('click', e => busy(e.target, async () => {
    const b = state.batch; if (!b?.lock_id) throw new Error('Prepare first');
    if (!window.confirm('Publish this immutable paired evidence record? This does NOT release training data or change any model.')) return;
    const result = await api(`/batches/${b.batch_id}/publish`, json('POST', {lock_id: b.lock_id}));
    await loadBatch(); message(`Published ${result.pages} reviewed paired evidence pages. Dataset-builder audit still required.`);
  }));
  listBatches().catch(e => message(e.message, true));
})();
