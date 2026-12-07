const API = '/api/release-trainer';
const $ = id => document.getElementById(id);
let lastPreflight = null;

async function read(response) {
  const data = await response.json().catch(() => ({detail: 'Invalid server response'}));
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail));
  return data;
}
function esc(value) { return String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
function setBadge(state, text) { $('release-badge').dataset.state = state; $('release-badge').textContent = text; }
function rows(value) {
  if (Array.isArray(value)) return value;
  if (Array.isArray(value?.releases)) return value.releases;
  if (Array.isArray(value?.items)) return value.items;
  return [];
}
function releaseId(item) { return item.release_id || item.id || item.name || String(item); }
function formatDate(value) { if (!value) return '—'; const d = new Date(value); return Number.isNaN(d.valueOf()) ? String(value) : d.toLocaleString('en-GB'); }

function renderReleases(value) {
  const releases = rows(value);
  $('release-list').innerHTML = releases.length ? releases.map((item, index) => {
    const id = releaseId(item);
    return `<article class="dr-release-card"><div><span>${index === 0 ? 'LATEST RELEASE' : 'IMMUTABLE RELEASE'}</span><strong>${esc(id)}</strong><small>${esc(formatDate(item.created_utc || item.created_at))}</small></div><a href="/model-trainer?release=${encodeURIComponent(id)}">Train from release →</a></article>`;
  }).join('') : '<p class="dr-empty">No dataset releases found.</p>';
}

function boolResult(value) {
  return value?.ready ?? value?.eligible ?? value?.passed ?? value?.ok ?? false;
}
function renderPreflight(value) {
  lastPreflight = value;
  const passed = boolResult(value);
  $('preflight-panel').dataset.result = passed ? 'pass' : 'fail';
  $('preflight-title').textContent = passed ? 'Ready to create release' : 'Preflight blocked';
  $('preflight-status').textContent = passed ? 'PASS' : 'BLOCKED';
  $('preflight-message').textContent = value.message || (passed ? 'All release controls passed.' : 'Resolve the identified issues before creating the release.');
  const summary = value.summary || value.counts || value.totals || {};
  $('preflight-summary').innerHTML = Object.entries(summary).map(([key, val]) => `<div><dt>${esc(key.replaceAll('_',' '))}</dt><dd>${esc(val)}</dd></div>`).join('');
  const issues = value.issues || value.errors || value.blockers || [];
  $('preflight-issues').innerHTML = issues.map(issue => `<div>${esc(typeof issue === 'string' ? issue : issue.message || JSON.stringify(issue))}</div>`).join('');
  $('create-release').disabled = !passed || !$('release-id').value.trim();
  setBadge(passed ? 'pass' : 'fail', passed ? 'ELIGIBLE' : 'BLOCKED');
}

async function loadReleases() {
  try { renderReleases(await read(await fetch(`${API}/releases`, {cache:'no-store'}))); }
  catch (error) { $('release-list').innerHTML = `<p class="dr-error">${esc(error.message)}</p>`; }
}
async function runPreflight() {
  setBadge('running','CHECKING');
  $('run-preflight').disabled = true;
  try {
    const percent = Number($('validation-percent').value);
    renderPreflight(await read(await fetch(`${API}/preflight?validation_percent=${encodeURIComponent(percent)}`, {cache:'no-store'})));
  } catch (error) {
    renderPreflight({ready:false,message:error.message,issues:[error.message]});
  } finally { $('run-preflight').disabled = false; }
}
async function createRelease() {
  if (!lastPreflight || !boolResult(lastPreflight)) return;
  $('create-release').disabled = true;
  setBadge('running','CREATING');
  try {
    const body = {
      release_id: $('release-id').value.trim(),
      validation_percent: Number($('validation-percent').value),
      seed: Number($('seed').value),
      note: $('note').value.trim()
    };
    const result = await read(await fetch(`${API}/releases`, {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}));
    const id = result.release_id || body.release_id;
    $('created-release-id').textContent = id;
    $('train-release-link').href = `/model-trainer?release=${encodeURIComponent(id)}`;
    $('release-created').hidden = false;
    setBadge('pass','CREATED');
    await loadReleases();
  } catch (error) {
    renderPreflight({ready:false,message:`Release creation failed: ${error.message}`,issues:[error.message]});
  }
}
function invalidatePreflight() {
  if (!lastPreflight) return;
  lastPreflight = null;
  $('preflight-panel').dataset.result = 'pending';
  $('preflight-title').textContent = 'Settings changed';
  $('preflight-status').textContent = 'RERUN';
  $('preflight-message').textContent = 'Run preflight again before creating the release.';
  $('create-release').disabled = true;
  setBadge('idle','READY');
}

$('run-preflight').addEventListener('click', runPreflight);
$('create-release').addEventListener('click', createRelease);
$('refresh-releases').addEventListener('click', loadReleases);
for (const id of ['release-id','validation-percent','seed','note']) $(id).addEventListener('input', invalidatePreflight);
loadReleases();
