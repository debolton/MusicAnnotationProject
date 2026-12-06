const api = '/api/release-trainer';
const $ = id => document.getElementById(id);

let watchedRunId = null;
let pollTimer = null;
let pollInFlight = false;

async function read(response) {
  const data = await response.json().catch(() => ({ detail: 'Invalid server response' }));
  if (!response.ok) {
    throw new Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail));
  }
  return data;
}

function out(id, value) {
  const element = $(id);
  if (element) {
    element.textContent = typeof value === 'string' ? value : JSON.stringify(value, null, 2);
  }
}

async function loadReleases() {
  const rows = await read(await fetch(`${api}/releases`, { cache: 'no-store' }));
  const select = $('training-release');
  select.replaceChildren();

  if (!rows.length) {
    const option = document.createElement('option');
    option.value = '';
    option.textContent = 'No releases available';
    select.appendChild(option);
    return;
  }

  for (const row of rows) {
    const option = document.createElement('option');
    option.value = row.release_id;
    option.textContent = row.release_id;
    select.appendChild(option);
  }
}

function renderCapability(capability) {
  const element = $('capability');
  if (!element) return;

  element.classList.remove('rt-capability--green', 'rt-capability--amber', 'rt-capability--red');

  if (!capability.available) {
    element.textContent = 'Trainer unavailable';
    element.classList.add('rt-capability--red');
  } else if (capability.cuda_available) {
    element.textContent = capability.gpu_name ? `GPU ready: ${capability.gpu_name}` : 'GPU ready';
    element.classList.add('rt-capability--green');
  } else {
    element.textContent = 'CPU runtime only';
    element.classList.add('rt-capability--amber');
  }
}

async function loadCapability() {
  const element = $('capability');
  if (!element) return;

  try {
    const capability = await read(await fetch(`${api}/capabilities`, { cache: 'no-store' }));
    renderCapability(capability);
  } catch (error) {
    element.textContent = `Runtime unavailable: ${error.message}`;
    element.classList.remove('rt-capability--green', 'rt-capability--amber');
    element.classList.add('rt-capability--red');
  }
}

function stateLabel(state) {
  const labels = {
    starting: 'Starting', queued: 'Queued', downloading: 'Downloading dataset',
    validating_dataset: 'Checking dataset', preparing: 'Preparing training',
    running: 'Training', cancelling: 'Cancelling', uploading: 'Saving trained model',
    completed: 'Complete', cancelled: 'Cancelled', failed: 'Failed'
  };
  return labels[state] || state || 'Status unknown';
}

async function pollActiveRun() {
  if (pollInFlight) return;
  pollInFlight = true;

  try {
    const data = await read(await fetch(`${api}/training-runs/active`, { cache: 'no-store' }));
    if (data.active) {
      const run = data.run || { run_id: data.run_id, state: data.state || 'starting' };
      watchedRunId = run.run_id || data.run_id || watchedRunId;
      $('run-state').textContent = stateLabel(run.state);
      $('run-id').textContent = run.run_id || watchedRunId || 'Run starting';
      $('start-training').disabled = true;
      return;
    }

    if (watchedRunId) {
      try {
        const run = await read(await fetch(`${api}/training-runs/${encodeURIComponent(watchedRunId)}`, { cache: 'no-store' }));
        $('run-state').textContent = stateLabel(run.state);
        $('run-id').textContent = run.run_id || watchedRunId;
      } catch {
        $('run-state').textContent = 'Idle';
        $('run-id').textContent = 'No run';
      }
    } else {
      $('run-state').textContent = 'Idle';
      $('run-id').textContent = 'No run';
    }
    $('start-training').disabled = false;
  } catch (error) {
    $('start-training').disabled = true;
    $('run-state').textContent = 'Status unavailable';
  } finally {
    pollInFlight = false;
  }
}

async function initialiseCapabilityAndRun() {
  await loadCapability();
  await loadReleases();
  await pollActiveRun();
  pollTimer = setInterval(pollActiveRun, 3000);
}

initialiseCapabilityAndRun();
