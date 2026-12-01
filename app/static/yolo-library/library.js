const api = '/api/training-library';
let state = { revision: null, items: [], returned: 0, totals: {} };
let active = null;
const staged = new Map();
const correctedMasks = new Map();
window.correctedMasks = correctedMasks;
const $ = (id) => document.getElementById(id);

async function read(response) {
  const data = await response.json().catch(() => ({ detail: 'Invalid server response' }));
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail));
  return data;
}
function esc(value) {
  return String(value ?? '').replace(/[&<>"']/g, (c) => ({ '&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;' })[c]);
}
function fileUrl(path) { return path ? `${api}/file?path=${encodeURIComponent(path)}` : ''; }
function overlayUrl(item) {
  return item.has_overlay
    ? `${api}/items/${encodeURIComponent(item.id)}/annotated-preview?alpha=.48`
    : fileUrl(item.image_path);
}
function msg(text) { if ($('library-status')) $('library-status').textContent = text; }
function newRequestId() { return globalThis.crypto?.randomUUID ? crypto.randomUUID() : `review-${Date.now()}-${Math.random().toString(16).slice(2)}`; }

async function load() {
  const limit = $('library-limit')?.value || '50';
  const status = $('library-filter')?.value || 'all';
  const q = $('library-search')?.value?.trim() || '';
  msg(`Loading first ${limit} matching items from HF…`);
  try {
    state = await read(await fetch(`${api}/items?limit=${encodeURIComponent(limit)}&status=${encodeURIComponent(status)}&q=${encodeURIComponent(q)}`, { cache:'no-store' }));
    staged.clear(); correctedMasks.clear(); render();
    msg(`Loaded ${state.returned ?? state.items.length} item(s) from ${state.totals?.all ?? state.total_items ?? 'the'} total at revision ${state.revision || 'unknown'}.`);
  } catch (error) { msg(`Training library unavailable: ${error.message}`); }
}

function cycle(id) {
  const item = state.items.find((x) => x.id === id);
  if (!item || item.protected) return msg('Protected regression/independent evidence cannot be batch-disposed.');
  const current = staged.get(id);
  if (!current) staged.set(id, 'approved');
  else if (current === 'approved') staged.set(id, 'quarantined');
  else staged.delete(id);
  render();
}
window.cycle = cycle;

function render() {
  const grid = $('library-grid'); if (!grid) return;
  grid.innerHTML = state.items.map((item) => {
    const disposition = staged.get(item.id), corrected = correctedMasks.has(item.id);
    const cls = corrected || disposition === 'approved' ? 'is-staged-approve' : disposition === 'quarantined' ? 'is-staged-reject' : '';
    const label = corrected ? 'STAGED CORRECTION' : disposition === 'approved' ? 'STAGED APPROVAL' : disposition === 'quarantined' ? 'STAGED QUARANTINE' : (item.status || 'needs_review').replaceAll('_',' ');
    const checkState = corrected ? 'approved' : disposition || 'neutral';
    const symbol = corrected || disposition === 'approved' ? '✓' : disposition === 'quarantined' ? '×' : '';
    return `<article class="training-card ${cls}"><div class="training-card__imagewrap"><img loading="lazy" src="${overlayUrl(item)}" alt="${esc(item.image_path)}" onerror="this.onerror=null;this.src='${fileUrl(item.image_path)}';"><button class="tri-check tri-check--${checkState}" onclick="cycle('${esc(item.id)}')" ${item.protected?'disabled':''} title="Click once: approve. Click twice: quarantine. Click three times: clear.">${symbol}</button></div><div class="training-card__body"><div class="training-card__path">${esc(item.image_path)}</div><div class="training-card__meta">${esc(item.source_group)} · ${esc(item.role)}</div><span class="status-pill status-pill--${checkState === 'neutral' ? item.status : checkState}">${esc(label)}</span><p>${esc(item.issue || '')}</p>${item.protected?'<p class="protected-warning">Protected evidence: excluded from batch decisions.</p>':''}<button onclick="openReview('${esc(item.id)}')">Review / correct</button></div></article>`;
  }).join('');

  const values = [...staged.values()];
  const approved = values.filter((x) => x === 'approved').length;
  const quarantined = values.filter((x) => x === 'quarantined').length;
  if ($('staged-count')) $('staged-count').textContent = `${approved} approval(s), ${quarantined} quarantine(s), ${correctedMasks.size} corrected mask(s) staged`;
  if ($('save-staged')) $('save-staged').disabled = staged.size === 0 && correctedMasks.size === 0;
  if ($('count-all')) $('count-all').textContent = state.totals?.all ?? state.total_items ?? 0;
  if ($('count-review')) $('count-review').textContent = state.totals?.needs_review ?? 0;
  if ($('count-approved')) $('count-approved').textContent = state.totals?.approved ?? 0;
  if ($('count-quarantined')) $('count-quarantined').textContent = state.totals?.quarantined ?? 0;
}

window.openReview = function(id) {
  const item = state.items.find((x) => x.id === id); if (!item) return; active = item;
  if ($('review-title')) $('review-title').textContent = item.image_path;
  if ($('review-image')) $('review-image').src = overlayUrl(item);
  if ($('review-mask')) { $('review-mask').src = item.mask_path ? fileUrl(item.mask_path) : ''; $('review-mask').hidden = !item.mask_path; }
  if ($('review-status')) { $('review-status').value = item.protected ? 'needs_review' : item.status; $('review-status').disabled = !!item.protected; }
  if ($('review-reason')) $('review-reason').value = item.issue || '';
  if ($('review-note')) $('review-note').value = '';
  $('review-dialog')?.showModal();
};

window.stageCorrectedMask = function(itemId, maskPngBase64, reason='Mask corrected', note='', maskPath=null) {
  const item = state.items.find((x) => x.id === itemId);
  if (!item || item.protected) throw new Error('Item cannot be corrected.');
  correctedMasks.set(itemId, { item_id:itemId, mask_png_base64:maskPngBase64, reason, note, mask_path:maskPath || item.mask_path || null });
  staged.delete(itemId); render(); msg('Corrected mask staged. Press Save staged decisions.');
};

if ($('save-review')) $('save-review').onclick = () => {
  if (!active || active.protected) return;
  const d = $('review-status')?.value || 'needs_review';
  if (d === 'approved' || d === 'quarantined') staged.set(active.id, d); else staged.delete(active.id);
  $('review-dialog')?.close(); render(); msg('Decision staged locally. Press Save staged decisions.');
};

if ($('save-staged')) $('save-staged').onclick = async () => {
  const approve_ids=[], quarantine_ids=[];
  for (const [id,d] of staged) (d === 'approved' ? approve_ids : quarantine_ids).push(id);
  const corrected_masks=[...correctedMasks.values()];
  if (!approve_ids.length && !quarantine_ids.length && !corrected_masks.length) return;
  const request_id=newRequestId(); $('save-staged').disabled=true;
  msg(`Saving one HF commit: ${approve_ids.length} approval(s), ${quarantine_ids.length} quarantine(s), ${corrected_masks.length} corrected mask(s)…`);
  try {
    const result=await read(await fetch(`${api}/save`, { method:'POST', headers:{'Content-Type':'application/json','Idempotency-Key':request_id}, body:JSON.stringify({approve_ids,quarantine_ids,corrected_masks,expected_revision:state.revision,note:'Staged on training-library screen',request_id}) }));
    if (result.one_commit !== true || !result.commit_oid) throw new Error('Server did not confirm one-commit save semantics.');
    staged.clear(); correctedMasks.clear(); msg(`Saved as one HF commit ${result.commit_oid}. Refreshing…`); await load();
  } catch (error) { msg(`Save failed. Staged work retained: ${error.message}`); $('save-staged').disabled=false; }
};

if ($('clear-staged')) $('clear-staged').onclick=()=>{ staged.clear(); correctedMasks.clear(); render(); msg('Staged work cleared. No HF changes made.'); };
if ($('duplicate-scan')) $('duplicate-scan').onclick=async()=>{ try { const limit=$('library-limit')?.value||'250'; const r=await read(await fetch(`${api}/duplicates/scan?limit=${limit}`,{method:'POST',cache:'no-store'})); msg(`${r.exact_groups.length} exact duplicate group(s) across ${r.scanned} image(s).`); } catch(e) { msg(`Duplicate scan failed: ${e.message}`); } };
let searchTimer;
if ($('library-search')) $('library-search').oninput=()=>{ clearTimeout(searchTimer); searchTimer=setTimeout(load,350); };
if ($('library-filter')) $('library-filter').onchange=load;
if ($('library-limit')) $('library-limit').onchange=load;
if ($('library-refresh')) $('library-refresh').onclick=load;
load();
