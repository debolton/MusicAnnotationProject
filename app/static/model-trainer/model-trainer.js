const API = '/api/release-trainer';
const $ = id => document.getElementById(id);
let runId = null;
let pollBusy = false;

async function read(response) {
  const data = await response.json().catch(() => ({detail:'Invalid server response'}));
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail));
  return data;
}
function number(value, places=4) { return Number.isFinite(Number(value)) ? Number(value).toFixed(places) : '—'; }
function running(state) { return ['queued','preparing','staging','training','validating','uploading','cancelling'].includes(state); }
function stateLabel(state) { return ({queued:'Queued',preparing:'Preparing training',staging:'Staging dataset',training:'Training challenger',validating:'Validating best checkpoint',uploading:'Preserving challenger',completed:'Training complete',cancelled:'Training cancelled',failed:'Training failed'})[state] || state || 'Idle'; }
function releases(value) { return Array.isArray(value) ? value : value.releases || value.items || []; }
function releaseId(value) { return value.release_id || value.id || value.name || String(value); }
function metric(run, ...names) { for (const name of names) { if (run?.metrics?.[name] !== undefined) return run.metrics[name]; if (run?.[name] !== undefined) return run[name]; } return null; }

function updateStrategyNote() {
  const key = $('strategy').value;
  const item = window.ModelTrainingStrategy?.[key];
  $('strategy-note').innerHTML = item ? `<strong>${item.label}</strong>${item.description}` : '';
}
function updateSettingsSummary() {
  $('settings-summary').textContent = `${$('release').value || 'No release'} · ${$('epochs').value} epochs · ${$('imgsz').value}px · batch ${$('batch').value} · ${$('device').value}`;
  updateStrategyNote();
}
async function loadCapabilities() {
  try {
    const value = await read(await fetch(`${API}/capabilities`, {cache:'no-store'}));
    const available = value.available ?? value.training_available ?? true;
    $('runtime-badge').dataset.state = available ? 'ready' : 'failed';
    $('runtime-badge').textContent = available ? (value.device ? `${String(value.device).toUpperCase()} READY` : 'RUNTIME READY') : 'UNAVAILABLE';
    $('start-training').disabled = !available;
  } catch (error) {
    $('runtime-badge').dataset.state = 'failed'; $('runtime-badge').textContent = 'RUNTIME ERROR'; $('start-training').disabled = true;
  }
}
async function loadReleases() {
  const value = await read(await fetch(`${API}/releases`, {cache:'no-store'}));
  $('release').replaceChildren(...releases(value).map(item => new Option(releaseId(item), releaseId(item))));
  const requested = new URLSearchParams(location.search).get('release');
  if (requested && [...$('release').options].some(option => option.value === requested)) $('release').value = requested;
  updateSettingsSummary();
}
function progress(run) {
  const current = Number(run.epoch || run.current_epoch || 0);
  const total = Number(run.epochs || run.total_epochs || $('epochs').value || 0);
  return {current,total,percent: total > 0 ? Math.min(100,100*current/total) : Number(run.progress_percent || 0)};
}
function setStages(run) {
  const order = ['dataset','initialise','train','save','ready'];
  const position = ({queued:0,preparing:0,staging:0,training:2,validating:2,uploading:3,completed:4})[run.state] ?? 0;
  order.forEach((name,index) => { const el=$(`stage-${name}`); el.dataset.stage = index < position ? 'complete' : index === position && run.state !== 'completed' ? 'active' : run.state === 'completed' ? 'complete' : 'pending'; });
}
function render(run) {
  $('training-dashboard').hidden = false;
  $('training-state').textContent = stateLabel(run.state);
  $('training-message').textContent = run.message || 'Training status updated.';
  $('run-id').textContent = run.run_id || runId || '—';
  $('run-release').textContent = run.release_id || '—';
  $('run-runtime').textContent = `${run.device || '—'} · ${run.imgsz || '—'}px · batch ${run.batch || '—'}`;
  $('run-strategy').textContent = run.strategy || '—';
  const p = progress(run);
  $('epoch-label').textContent = p.total ? `Epoch ${p.current} / ${p.total}` : stateLabel(run.state);
  $('progress-percent').textContent = `${Math.round(p.percent)}%`;
  $('progress-fill').style.width = `${p.percent}%`;
  setStages(run);
  $('box-loss').textContent = number(metric(run,'box_loss','train/box_loss'));
  $('seg-loss').textContent = number(metric(run,'seg_loss','train/seg_loss'));
  $('cls-loss').textContent = number(metric(run,'cls_loss','train/cls_loss'));
  $('learning-rate').textContent = number(metric(run,'learning_rate','lr'),6);
  $('precision').textContent = number(metric(run,'precision'));
  $('recall').textContent = number(metric(run,'recall'));
  $('map50').textContent = number(metric(run,'map50','mAP50'));
  $('map50-95').textContent = number(metric(run,'map50_95','mAP50-95'));
  const commentary = run.commentary_tail || run.commentary || [];
  const log = run.log_tail || run.training_log_tail || [];
  $('commentary').textContent = Array.isArray(commentary) ? commentary.join('\n') : String(commentary || run.message || 'Waiting for commentary.');
  $('training-log').textContent = Array.isArray(log) ? log.join('\n') : String(log || 'No trainer output.');
  $('commentary-count').textContent = `${Array.isArray(commentary) ? commentary.length : 0} events`;
  $('active-log').textContent = run.active_log || 'No active log';
  $('raw-status').textContent = JSON.stringify(run,null,2);
  $('cancel-training').disabled = !running(run.state);
  $('start-training').disabled = running(run.state);
  if (running(run.state)) $('training-settings').open = false;
  if (run.state === 'failed') { $('commentary-details').open = true; $('training-log-details').open = true; }
  const complete = run.state === 'completed';
  $('challenger-ready').hidden = !complete;
  if (complete) {
    const id = run.run_id || runId;
    $('ready-run-id').textContent = id;
    $('evaluate-link').href = `/model-evaluation?challenger=${encodeURIComponent(id)}&release=${encodeURIComponent(run.release_id || '')}`;
  }
}
async function startTraining() {
  $('start-training').disabled = true;
  try {
    const body = {
      release_id:$('release').value,
      strategy:$('strategy').value,
      foundation_checkpoint:$('foundation-checkpoint').value.trim(),
      architecture_label:$('architecture-label').value.trim(),
      epochs:Number($('epochs').value), imgsz:Number($('imgsz').value), batch:Number($('batch').value), device:$('device').value,
      patience:Number($('patience').value), workers:Number($('workers').value)
    };
    const run = await read(await fetch(`${API}/training-runs`, {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}));
    runId = run.run_id;
    render(run);
  } catch (error) {
    $('training-dashboard').hidden = false; $('training-state').textContent = 'Could not start training'; $('training-message').textContent = error.message; $('start-training').disabled = false;
  }
}
async function poll() {
  if (pollBusy) return;
  pollBusy = true;
  try {
    if (!runId) {
      const active = await read(await fetch(`${API}/training-runs/active`, {cache:'no-store'}));
      if (active?.run_id) { runId=active.run_id; render(active); }
    } else render(await read(await fetch(`${API}/training-runs/${encodeURIComponent(runId)}`, {cache:'no-store'})));
  } catch (_) { /* idle or transient status failure */ }
  finally { pollBusy=false; }
}
async function cancelTraining() {
  if (!runId) return;
  try { render(await read(await fetch(`${API}/training-runs/${encodeURIComponent(runId)}/cancel`, {method:'POST'}))); }
  catch (error) { $('training-message').textContent = `Cancellation failed: ${error.message}`; }
}
for (const id of ['release','strategy','epochs','imgsz','batch','device']) $(id).addEventListener('change',updateSettingsSummary);
$('start-training').addEventListener('click',startTraining);
$('cancel-training').addEventListener('click',cancelTraining);
(async function initialise(){ updateStrategyNote(); await Promise.allSettled([loadCapabilities(),loadReleases()]); await poll(); setInterval(poll,3000); })();
