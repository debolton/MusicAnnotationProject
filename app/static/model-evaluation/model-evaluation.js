const API = '/api/model-evaluation';
const $ = id => document.getElementById(id);
let evaluationId = null;
let pollTimer = null;
let pollBusy = false;

async function read(response) {
  const data = await response.json().catch(() => ({detail: 'Invalid server response'}));
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail));
  return data;
}

function number(value, places = 4) {
  return Number.isFinite(Number(value)) ? Number(value).toFixed(places) : '—';
}

function signed(value, places = 4) {
  if (!Number.isFinite(Number(value))) return 'Pending';
  const n = Number(value);
  return `${n >= 0 ? '+' : ''}${n.toFixed(places)}`;
}

function stateLabel(state) {
  return ({queued:'Queued',preparing:'Preparing comparison',downloading_release:'Downloading release',downloading_challenger:'Downloading challenger',validating_incumbent:'Validating incumbent',incumbent_completed:'Incumbent complete',validating_challenger:'Validating challenger',uploading:'Saving evidence',completed:'Evaluation complete',failed:'Evaluation failed'})[state] || state || 'Idle';
}

function runningState(state) {
  return ['queued','preparing','downloading_release','downloading_challenger','validating_incumbent','incumbent_completed','validating_challenger','uploading'].includes(state);
}

function setBadge(state) {
  const badge = $('evaluation-badge');
  if (!badge) return;
  badge.dataset.state = state === 'completed' ? 'completed' : state === 'failed' ? 'failed' : runningState(state) ? 'running' : 'idle';
  badge.textContent = state === 'completed' ? 'COMPLETE' : state === 'failed' ? 'FAILED' : runningState(state) ? 'RUNNING' : 'IDLE';
}

function policyPayload() {
  return {
    minimum_map50_delta: Number($('minimum-map50-delta').value),
    minimum_map50_95_delta: Number($('minimum-map50-95-delta').value),
    maximum_recall_drop: Number($('maximum-recall-drop').value),
    maximum_precision_drop: Number($('maximum-precision-drop').value)
  };
}

function updateSettingsSummary() {
  const p = policyPayload();
  $('settings-summary').textContent = `${$('imgsz').value}px · batch ${$('batch').value} · ${$('device').selectedOptions[0]?.textContent || $('device').value} · mAP50 Δ ≥ ${p.minimum_map50_delta} · mAP50-95 Δ ≥ ${p.minimum_map50_95_delta} · recall/precision drop ≤ ${p.maximum_recall_drop}/${p.maximum_precision_drop}`;
}

function applyRequestedSelection() {
  const params = new URLSearchParams(window.location.search);
  const challenger = params.get('challenger');
  const release = params.get('release');
  if (challenger && [...$('challenger').options].some(o => o.value === challenger)) $('challenger').value = challenger;
  if (release && [...$('release').options].some(o => o.value === release)) $('release').value = release;
}

async function loadLists() {
  const [challengers, releases] = await Promise.all([
    read(await fetch(`${API}/challengers`, {cache:'no-store'})),
    read(await fetch(`${API}/releases`, {cache:'no-store'}))
  ]);
  $('challenger').replaceChildren(...challengers.map(row => new Option(row.run_id, row.run_id)));
  $('release').replaceChildren(...releases.map(row => new Option(row.release_id, row.release_id)));
  applyRequestedSelection();
  updateSettingsSummary();
}

function parseBatchProgress(lines) {
  if (!Array.isArray(lines)) return null;
  for (let i = lines.length - 1; i >= 0; i--) {
    const matches = [...String(lines[i]).matchAll(/(?:^|\s)(\d+)\s*\/\s*(\d+)(?:\s|$)/g)];
    if (matches.length) {
      const match = matches[matches.length - 1];
      const current = Number(match[1]);
      const total = Number(match[2]);
      if (total > 0 && current >= 0 && current <= total) return {current,total,percent:100 * current / total};
    }
  }
  return null;
}

function modelState(run, side) {
  const state = run.state;
  if (state === 'failed') return 'failed';
  if (side === 'incumbent') {
    if (['validating_incumbent'].includes(state)) return 'active';
    if (run.incumbent?.metrics || ['incumbent_completed','validating_challenger','uploading','completed'].includes(state)) return 'complete';
  } else {
    if (state === 'validating_challenger') return 'active';
    if (run.challenger?.metrics || ['uploading','completed'].includes(state)) return 'complete';
  }
  return 'pending';
}

function renderModelState(run, side) {
  const state = modelState(run, side);
  $(`${side}-panel`).dataset.modelState = state;
  $(`${side}-state`).textContent = state === 'active' ? 'Validating' : state === 'complete' ? 'Complete' : state === 'failed' ? 'Failed' : 'Waiting';
  const progress = state === 'active' ? parseBatchProgress(run.log_tail) : null;
  const complete = state === 'complete';
  $(`${side}-progress-label`).textContent = complete ? 'Validation complete' : state === 'active' ? 'Validation in progress' : side === 'challenger' && !run.incumbent?.metrics ? 'Waiting for incumbent' : 'Waiting to validate';
  $(`${side}-progress-count`).textContent = complete ? 'Complete' : progress ? `${progress.current} / ${progress.total} batches` : state === 'active' ? 'Initialising' : '—';
  $(`${side}-progress-fill`).style.width = complete ? '100%' : progress ? `${progress.percent}%` : '0%';
}

function renderMetrics(run) {
  const incumbent = run.incumbent?.metrics || null;
  const challenger = run.challenger?.metrics || null;
  for (const [side, metrics] of [['incumbent',incumbent],['challenger',challenger]]) {
    $(`${side}-precision`).textContent = number(metrics?.precision);
    $(`${side}-recall`).textContent = number(metrics?.recall);
    $(`${side}-map50`).textContent = number(metrics?.map50);
    $(`${side}-map50-95`).textContent = number(metrics?.map50_95);
  }
  const gateDelta = run.gate?.delta || null;
  for (const [id,key] of [['delta-precision','precision'],['delta-recall','recall'],['delta-map50','map50'],['delta-map50-95','map50_95']]) {
    const el = $(id);
    const delta = gateDelta?.[key];
    el.textContent = Number.isFinite(Number(delta)) ? `${signed(delta)} vs incumbent` : 'Pending';
    el.classList.remove('me-delta--pass','me-delta--fail');
  }
}

function renderGateCard(id, passed, delta, rule) {
  const card = $(id);
  const state = passed === true ? 'pass' : passed === false ? 'fail' : 'pending';
  card.dataset.check = state;
  card.querySelector('.me-gate-icon').textContent = state === 'pass' ? '✓' : state === 'fail' ? '×' : '…';
  $(`${id}-value`).textContent = Number.isFinite(Number(delta)) ? signed(delta) : 'Waiting for challenger';
  $(`${id}-rule`).textContent = rule;
}

function renderGate(run) {
  const panel = $('gate-panel');
  const gate = run.gate;
  const p = run.policy || policyPayload();
  panel.dataset.recommendation = gate?.recommendation || 'pending';
  $('gate-title').textContent = !gate ? 'Waiting for both validations' : gate.recommendation === 'eligible_for_adoption' ? 'All configured promotion gates passed' : 'One or more promotion gates failed';
  $('gate-recommendation').textContent = !gate ? 'PENDING' : gate.recommendation === 'eligible_for_adoption' ? 'ELIGIBLE FOR ADOPTION' : 'DO NOT ADOPT';
  renderGateCard('gate-map50', gate?.checks?.map50_delta, gate?.delta?.map50, `Required ≥ ${number(p.minimum_map50_delta)}`);
  renderGateCard('gate-map50-95', gate?.checks?.map50_95_delta, gate?.delta?.map50_95, `Required ≥ ${number(p.minimum_map50_95_delta)}`);
  renderGateCard('gate-recall', gate?.checks?.recall_non_regression, gate?.delta?.recall, `Allowed drop ≥ -${number(p.maximum_recall_drop)}`);
  renderGateCard('gate-precision', gate?.checks?.precision_non_regression, gate?.delta?.precision, `Allowed drop ≥ -${number(p.maximum_precision_drop)}`);
  if (gate) {
    $('delta-map50').classList.add(gate.checks.map50_delta ? 'me-delta--pass' : 'me-delta--fail');
    $('delta-map50-95').classList.add(gate.checks.map50_95_delta ? 'me-delta--pass' : 'me-delta--fail');
    $('delta-recall').classList.add(gate.checks.recall_non_regression ? 'me-delta--pass' : 'me-delta--fail');
    $('delta-precision').classList.add(gate.checks.precision_non_regression ? 'me-delta--pass' : 'me-delta--fail');
  }
}

function renderLogs(run) {
  const commentary = Array.isArray(run.commentary_tail) ? run.commentary_tail : [];
  const detail = Array.isArray(run.log_tail) ? run.log_tail : [];
  $('evaluation-commentary').textContent = commentary.length ? commentary.join('\n') : run.message || 'Waiting for commentary.';
  $('evaluation-log').textContent = detail.length ? detail.join('\n') : run.active_log ? `Waiting for ${run.active_log} output…` : 'No active validator output.';
  $('commentary-count').textContent = `${commentary.length} event${commentary.length === 1 ? '' : 's'}`;
  $('active-log-name').textContent = run.active_log || 'No active log';
  $('evaluation-commentary').scrollTop = $('evaluation-commentary').scrollHeight;
  $('evaluation-log').scrollTop = $('evaluation-log').scrollHeight;
  if (run.state === 'failed') {
    $('commentary-details').open = true;
    $('validator-details').open = true;
  }
}

function render(run) {
  $('evaluation-dashboard').hidden = false;
  setBadge(run.state);
  $('evaluation-state').textContent = stateLabel(run.state);
  $('evaluation-message').textContent = run.message || 'Evaluation status updated.';
  $('evaluation-id').textContent = run.evaluation_id || evaluationId || '—';
  $('evaluation-release').textContent = run.release_id || '—';
  $('evaluation-challenger').textContent = run.challenger_run_id || '—';
  $('evaluation-runtime').textContent = `${run.device || '—'} · ${run.imgsz || '—'}px · batch ${run.batch || '—'}`;
  renderModelState(run,'incumbent');
  renderModelState(run,'challenger');
  renderMetrics(run);
  renderGate(run);
  renderLogs(run);
  $('raw').textContent = JSON.stringify(run,null,2);
  $('decision-panel').hidden = run.state !== 'completed';
  $('run-comparison').disabled = runningState(run.state);
  if (runningState(run.state)) $('evaluation-settings').open = false;
}

async function startEvaluation() {
  updateSettingsSummary();
  $('run-comparison').disabled = true;
  $('evaluation-dashboard').hidden = false;
  try {
    const run = await read(await fetch(`${API}/evaluations`, {
      method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({challenger_run_id:$('challenger').value,release_id:$('release').value,imgsz:Number($('imgsz').value),batch:Number($('batch').value),requested_device:$('device').value,policy:policyPayload()})
    }));
    evaluationId = run.evaluation_id;
    render(run);
  } catch (error) {
    $('evaluation-state').textContent = 'Could not start evaluation';
    $('evaluation-message').textContent = error.message;
    setBadge('failed');
    $('run-comparison').disabled = false;
  }
}

async function poll() {
  if (pollBusy || !evaluationId) return;
  pollBusy = true;
  try {
    const run = await read(await fetch(`${API}/evaluations/${encodeURIComponent(evaluationId)}`,{cache:'no-store'}));
    render(run);
  } catch (error) {
    $('evaluation-message').textContent = `Status unavailable: ${error.message}`;
  } finally { pollBusy = false; }
}

async function saveDecision() {
  $('decision-warning').textContent = '';
  try {
    const run = await read(await fetch(`${API}/evaluations/${encodeURIComponent(evaluationId)}/decision`, {
      method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({decision:$('decision').value,note:$('decision-note').value})
    }));
    render(run);
  } catch (error) { $('decision-warning').textContent = error.message; }
}

for (const id of ['imgsz','batch','device','minimum-map50-delta','minimum-map50-95-delta','maximum-recall-drop','maximum-precision-drop']) $(id).addEventListener('change',updateSettingsSummary);
$('run-comparison').addEventListener('click',startEvaluation);
$('save-decision').addEventListener('click',saveDecision);

(async function initialise(){
  try { await loadLists(); } catch(error) { $('settings-summary').textContent = `Could not load choices: ${error.message}`; }
  pollTimer = setInterval(poll,3000);
})();
