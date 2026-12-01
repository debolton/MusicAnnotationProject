const api = '/api/training-library';

let state = { revision: null, items: [], returned: 0 };
let active = null;
const staged = new Map(); // id -> 'approved' | 'quarantined'
const correctedMasks = new Map(); // id -> atomic corrected-mask payload
window.correctedMasks = correctedMasks;

const $ = (id) => document.getElementById(id);

async function read(response) {
  const data = await response.json().catch(() => ({ detail: 'Invalid server response' }));
  if (!response.ok) {
    throw new Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail));
  }
  return data;
}

function esc(value) {
  return String(value ?? '').replace(/[&<>"']/g, (char) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  })[char]);
}

function fileUrl(path) {
  return path ? `${api}/file?path=${encodeURIComponent(path)}` : '';
}

function overlayUrl(item) {
  return item.mask_path
    ? `${api}/items/${encodeURIComponent(item.id)}/annotated-preview?alpha=.48`
    : fileUrl(item.image_path);
}

function msg(text) {
  if ($('library-status')) $('library-status').textContent = text;
}

function newRequestId() {
  if (globalThis.crypto?.randomUUID) return crypto.randomUUID();
  return `review-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function stagedCounts() {
  let approved = 0, quarantined = 0;
  for (const disposition of staged.values()) {
    if (disposition === 'approved') approved += 1;
    if (disposition === 'quarantined') quarantined += 1;
  }
  return { approved, quarantined, corrected: correctedMasks.size };
}

async function load({ preserveStaging = false } = {}) {
  const limit = $('library-limit')?.value || '50';
  const status = $('library-filter')?.value || 'all';
  const q = $('library-search')?.value?.trim() || '';

  msg(`Loading first ${limit} matching items from HF…`);
  try {
    const fresh = await read(await fetch(
      `${api}/items?limit=${encodeURIComponent(limit)}&status=${encodeURIComponent(status)}&q=${encodeURIComponent(q)}`,
      { cache: 'no-store' }
    ));
    state = fresh;
    if (!preserveStaging) {
      staged.clear();
      correctedMasks.clear();
    }
    render();
    msg(`Loaded ${state.returned ?? state.items.length} item(s) from HF at revision ${state.revision || 'unknown'}.`);
  } catch (error) {
    msg(`Training library unavailable: ${error.message}`);
  }
}

function cycle(id) {
  const item = state.items.find((candidate) => candidate.id === id);
  if (!item || item.protected) {
    msg('Protected regression/independent evidence cannot be batch-disposed.');
    return;
  }

  const current = staged.get(id);
  if (!current) staged.set(id, 'approved');
  else if (current === 'approved') staged.set(id, 'quarantined');
  else staged.delete(id);
  render();
}
window.cycle = cycle;

function render() {
  const grid = $('library-grid');
  if (!grid) return;

  grid.innerHTML = state.items.map((item) => {
    const disposition = staged.get(item.id);
    const corrected = correctedMasks.has(item.id);
    const cls = corrected
      ? 'is-staged-approve'
      : disposition === 'approved'
        ? 'is-staged-approve'
        : disposition === 'quarantined'
          ? 'is-staged-reject'
          : '';
    const label = corrected
      ? 'STAGED CORRECTION'
      : disposition === 'approved'
        ? 'STAGED APPROVAL'
        : disposition === 'quarantined'
          ? 'STAGED QUARANTINE'
          : (item.status || 'needs_review').replaceAll('_', ' ');
    const symbol = corrected || disposition === 'approved' ? '✓' : disposition === 'quarantined' ? '×' : '';
    const checkState = corrected ? 'approved' : disposition || 'neutral';

    return `<article class="training-card ${cls}">
      <div class="training-card__imagewrap">
        <img loading="lazy" src="${overlayUrl(item)}" alt="${esc(item.image_path)}">
        <button class="tri-check tri-check--${checkState}"
          onclick="cycle('${esc(item.id)}')"
          ${item.protected ? 'disabled' : ''}
          aria-label="Cycle decision for ${esc(item.image_path)}"
          title="Click once: approve. Click twice: quarantine. Click three times: clear.">${symbol}</button>
      </div>
      <div class="training-card__body">
        <div class="training-card__path">${esc(item.image_path)}</div>
        <div class="training-card__meta">${esc(item.source_group)} · ${esc(item.role)}</div>
        <span class="status-pill status-pill--${checkState === 'neutral' ? item.status : checkState}">${esc(label)}</span>
        <p>${esc(item.issue || '')}</p>
        ${item.protected ? '<p class="protected-warning">Protected evidence: excluded from batch decisions.</p>' : ''}
        <button onclick="openReview('${esc(item.id)}')">Review / correct</button>
      </div>
    </article>`;
  }).join('');

  const counts = stagedCounts();
  if ($('staged-count')) {
    $('staged-count').textContent = `${counts.approved} approval(s), ${counts.quarantined} quarantine(s), ${counts.corrected} corrected mask(s) staged`;
  }
  if ($('save-staged')) {
    $('save-staged').disabled = (staged.size === 0 && correctedMasks.size === 0);
  }

  if ($('count-all')) $('count-all').textContent = state.items.length;
  if ($('count-review')) $('count-review').textContent = state.items.filter((x) => x.status === 'needs_review').length;
  if ($('count-approved')) $('count-approved').textContent = state.items.filter((x) => x.status === 'approved').length;
  if ($('count-quarantined')) $('count-quarantined').textContent = state.items.filter((x) => x.status === 'quarantined').length;
}

window.openReview = function openReview(id) {
  const item = state.items.find((candidate) => candidate.id === id);
  if (!item) return;
  active = item;

  if ($('review-title')) $('review-title').textContent = item.image_path;
  if ($('review-image')) $('review-image').src = overlayUrl(item);
  if ($('review-mask')) {
    $('review-mask').src = item.mask_path ? fileUrl(item.mask_path) : '';
    $('review-mask').hidden = !item.mask_path;
  }
  if ($('review-status')) {
    $('review-status').value = item.protected ? 'needs_review' : (item.status || 'needs_review');
    $('review-status').disabled = Boolean(item.protected);
  }
  if ($('review-reason')) $('review-reason').value = item.issue || '';
  if ($('review-note')) $('review-note').value = '';
  $('review-dialog')?.showModal();
};

// Optional hook for an existing canvas/mask editor. Call this with a PNG data URL
// or base64 PNG. The correction is staged and is not written to HF until Save.
window.stageCorrectedMask = function stageCorrectedMask(itemId, maskPngBase64, reason = 'Mask corrected', note = '', maskPath = null) {
  const item = state.items.find((candidate) => candidate.id === itemId);
  if (!item) throw new Error('Training item not found.');
  if (item.protected) throw new Error('Protected evidence cannot be corrected through batch review.');
  correctedMasks.set(itemId, {
    item_id: itemId,
    mask_png_base64: maskPngBase64,
    reason,
    note,
    mask_path: maskPath || item.mask_path || null
  });
  staged.delete(itemId); // correction implies approval after the corrected mask is committed
  render();
  msg('Corrected mask staged. Press Save staged decisions to commit it with the rest of the batch.');
};

window.clearCorrectedMask = function clearCorrectedMask(itemId) {
  correctedMasks.delete(itemId);
  render();
};

if ($('save-review')) {
  $('save-review').onclick = () => {
    if (!active) return;
    if (active.protected) {
      msg('Protected evidence cannot be changed here.');
      return;
    }
    const disposition = $('review-status')?.value || 'needs_review';
    if (disposition === 'approved') staged.set(active.id, 'approved');
    else if (disposition === 'quarantined') staged.set(active.id, 'quarantined');
    else staged.delete(active.id);
    $('review-dialog')?.close();
    render();
    msg('Review decision staged locally. Press Save staged decisions to commit it.');
  };
}

if ($('save-staged')) {
  $('save-staged').onclick = async () => {
    const approve_ids = [];
    const quarantine_ids = [];
    for (const [id, disposition] of staged) {
      if (disposition === 'approved') approve_ids.push(id);
      if (disposition === 'quarantined') quarantine_ids.push(id);
    }
    const corrected_masks = [...correctedMasks.values()];
    if (!approve_ids.length && !quarantine_ids.length && !corrected_masks.length) return;

    const request_id = newRequestId();
    $('save-staged').disabled = true;
    msg(`Saving one HF commit: ${approve_ids.length} approval(s), ${quarantine_ids.length} quarantine(s), ${corrected_masks.length} corrected mask(s)…`);

    try {
      const result = await read(await fetch(`${api}/save`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Idempotency-Key': request_id
        },
        body: JSON.stringify({
          approve_ids,
          quarantine_ids,
          corrected_masks,
          expected_revision: state.revision,
          note: 'Staged on training-library screen',
          request_id
        })
      }));

      if (result.one_commit !== true || !result.commit_oid) {
        throw new Error('Server did not confirm one-commit save semantics.');
      }

      staged.clear();
      correctedMasks.clear();
      msg(`Saved as one HF commit ${result.commit_oid}. Refreshing…`);
      await load();
    } catch (error) {
      // Deliberately preserve local staging on failure.
      msg(`Save failed. Staged work has been retained: ${error.message}`);
      $('save-staged').disabled = false;
    }
  };
}

if ($('clear-staged')) {
  $('clear-staged').onclick = () => {
    staged.clear();
    correctedMasks.clear();
    render();
    msg('Staged decisions and mask corrections cleared. No HF changes made.');
  };
}

if ($('duplicate-scan')) {
  $('duplicate-scan').onclick = async () => {
    const limit = $('library-limit')?.value || '250';
    msg(`Scanning first ${limit} indexed images for exact duplicates…`);
    try {
      const result = await read(await fetch(`${api}/duplicates/scan?limit=${encodeURIComponent(limit)}`, {
        method: 'POST', cache: 'no-store'
      }));
      msg(`${result.exact_groups.length} exact duplicate group(s) found across ${result.scanned ?? 'the selected'} image(s).`);
    } catch (error) {
      msg(`Duplicate scan failed: ${error.message}`);
    }
  };
}

let searchTimer;
if ($('library-search')) {
  $('library-search').oninput = () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => load(), 350);
  };
}
if ($('library-filter')) $('library-filter').onchange = () => load();
if ($('library-limit')) $('library-limit').onchange = () => load();
if ($('library-refresh')) $('library-refresh').onclick = () => load();

// Optional training controls retained when present on the page.
if ($('train')) {
  $('train').onclick = async () => {
    try {
      const result = await read(await fetch(`${api}/training-runs`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          release_id: $('release-id')?.value || '',
          epochs: Number($('epochs')?.value || 100),
          imgsz: Number($('imgsz')?.value || 1024),
          batch: Number($('batch')?.value || 4),
          device: '0'
        })
      }));
      if ($('training-status')) $('training-status').textContent = JSON.stringify(result, null, 2);
    } catch (error) {
      if ($('training-status')) $('training-status').textContent = error.message;
    }
  };
}

load();
