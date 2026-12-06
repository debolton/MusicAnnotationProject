const api = '/api/release-trainer';
const $ = id => document.getElementById(id);

let watchedRunId = null;
let pollTimer = null;
let pollInFlight = false;

async function read(response) {
  const data = await response.json().catch(() => ({
    detail: 'Invalid server response'
  }));

  if (!response.ok) {
    throw new Error(
      typeof data.detail === 'string'
        ? data.detail
        : JSON.stringify(data.detail)
    );
  }

  return data;
}

function out(id, value) {
  const element = $(id);
  if (element) {
    element.textContent = typeof value === 'string'
      ? value
      : JSON.stringify(value, null, 2);
  }
}

async function loadReleases() {
  const rows = await read(await fetch(`${api}/releases`, {
    cache: 'no-store'
  }));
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

  element.classList.remove(
    'rt-capability--green',
    'rt-capability--amber',
    'rt-capability--red'
  );

  if (!capability.available) {
    element.textContent = 'Trainer unavailable';
    element.classList.add('rt-capability--red');
  } else if (capability.cuda_available) {
    element.textContent = capability.gpu_name
      ? `GPU ready: ${capability.gpu_name}`
      : 'GPU ready';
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
    const capability = await read(await fetch(`${api}/capabilities`, {
      cache: 'no-store'
    }));
    renderCapability(capability);
  } catch (error) {
    element.textContent = `Runtime unavailable: ${error.message}`;
    element.classList.remove(
      'rt-capability--green',
      'rt-capability--amber'
    );
    element.classList.add('rt-capability--red');
  }
}

function stateLabel(state) {
  const labels = {
    starting: 'Starting',
    queued: 'Queued',
    downloading: 'Downloading dataset',
    validating_dataset: 'Checking dataset',
    preparing: 'Preparing training',
    running: 'Training',
    cancelling: 'Cancelling',
    uploading: 'Saving trained model',
    completed: 'Complete',
    cancelled: 'Cancelled',
    failed: 'Failed'
  };
  return labels[state] || state || 'Status unknown';
}

function stateMessage(run) {
  const release = run.release_id ? ` “${run.release_id}”` : '';

  switch (run.state) {
    case 'starting':
      return 'The trainer is being reserved.';
    case 'queued':
      return 'Your training run is queued.';
    case 'downloading':
      return `Downloading dataset release${release}. The trainer is reserved, so another run cannot start.`;
    case 'validating_dataset':
      return 'Download finished. Checking the dataset before training.';
    case 'preparing':
      return 'The dataset is ready. Preparing the training process.';
    case 'running':
      return 'Model training is in progress. Training output appears below.';
    case 'cancelling':
      return 'Cancellation requested. Waiting for the current task to stop.';
    case 'uploading':
      return 'Training finished. Saving the challenger model and its results.';
    case 'completed':
      return run.model_commit_oid
        ? `Training is complete. Model saved as ${run.model_commit_oid}.`
        : 'Training is complete.';
    case 'cancelled':
      return run.message || 'The training run was cancelled.';
    case 'failed':
      return run.error
        ? `Training failed: ${run.error}`
        : 'Training failed. Check the log below for details.';
    default:
      return 'Checking the training run status.';
  }
}

function renderRun(run, active) {
  const stateElement = $('run-state');
  const idElement = $('run-id');
  const messageElement = $('run-message');
  const startButton = $('start-training');
  const cancelButton = $('cancel-training');

  if (!run) {
    stateElement.textContent = 'Idle';
    stateElement.dataset.state = 'idle';
    idElement.textContent = 'No run';
    messageElement.textContent = 'No training run is active.';
    startButton.disabled = false;
    cancelButton.disabled = true;
    return;
  }

  stateElement.textContent = stateLabel(run.state);
  stateElement.dataset.state = run.state || 'unknown';
  idElement.textContent = run.run_id || watchedRunId || 'Run starting';
  messageElement.textContent = stateMessage(run);
  startButton.disabled = active;
  cancelButton.disabled = !['downloading', 'running'].includes(run.state);

  if (Array.isArray(run.log_tail) && run.log_tail.length) {
    out('training-log', run.log_tail.join('\n'));
    $('training-log').scrollTop = $('training-log').scrollHeight;
  } else if (run.state === 'downloading') {
    out(
      'training-log',
      'Dataset transfer is in progress. Training logs will appear here once training starts.'
    );
  }
}

async function getRunStatus(runId) {
  return read(await fetch(
    `${api}/training-runs/${encodeURIComponent(runId)}`,
    { cache: 'no-store' }
  ));
}

async function pollActiveRun() {
  if (pollInFlight) return;
  pollInFlight = true;

  try {
    const data = await read(await fetch(`${api}/training-runs/active`, {
      cache: 'no-store'
    }));

    if (data.active) {
      const run = data.run || {
        run_id: data.run_id,
        state: data.state || 'starting'
      };
      watchedRunId = run.run_id || data.run_id || watchedRunId;
      renderRun(run, true);
      return;
    }

    if (watchedRunId) {
      try {
        renderRun(await getRunStatus(watchedRunId), false);
      } catch {
        renderRun(null, false);
      }
    } else {
      renderRun(null, false);
    }
  } catch (error) {
    $('start-training').disabled = true;
    $('run-state').textContent = 'Status unavailable';
    $('run-state').dataset.state = 'failed';
    $('run-message').textContent =
      `Cannot check whether training is active: ${error.message}`;
  } finally {
    pollInFlight = false;
  }
}

async function runPreflight() {
  try {
    const result = await read(await fetch(
      `${api}/preflight?validation_percent=${encodeURIComponent($('validation').value)}`,
      { cache: 'no-store' }
    ));
    out('preflight-output', result);
  } catch (error) {
    out('preflight-output', error.message);
  }
}

async function buildRelease() {
  try {
    const result = await read(await fetch(`${api}/releases`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        release_id: $('release-id').value,
        validation_percent: Number($('validation').value),
        seed: Number($('seed').value),
        note: $('release-note').value
      })
    }));
    out('preflight-output', result);
    await loadReleases();
  } catch (error) {
    out('preflight-output', error.message);
  }
}

async function startTraining() {
  const button = $('start-training');
  button.disabled = true;
  $('run-state').textContent = 'Starting';
  $('run-state').dataset.state = 'starting';
  $('run-message').textContent = 'Requesting the trainer lock…';

  try {
    const run = await read(await fetch(`${api}/training-runs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(trainingPayload())
    }));
    watchedRunId = run.run_id;
    renderRun(run, true);
    await pollActiveRun();
  } catch (error) {
    $('run-state').textContent = 'Could not start';
    $('run-state').dataset.state = 'failed';
    $('run-message').textContent = error.message;
    await pollActiveRun();
  }
}

async function cancelTraining() {
  if (!watchedRunId) return;
  $('cancel-training').disabled = true;

  try {
    await read(await fetch(
      `${api}/training-runs/${encodeURIComponent(watchedRunId)}/cancel`,
      { method: 'POST' }
    ));
    await pollActiveRun();
  } catch (error) {
    $('run-message').textContent = `Could not cancel the run: ${error.message}`;
  }
}

$('preflight').addEventListener('click', runPreflight);
$('build-release').addEventListener('click', buildRelease);
$('start-training').addEventListener('click', startTraining);
$('cancel-training').addEventListener('click', cancelTraining);

async function initialise() {
  await loadCapability();

  try {
    await loadReleases();
  } catch (error) {
    out('preflight-output', `Could not load releases: ${error.message}`);
  }

  await pollActiveRun();
  pollTimer = setInterval(pollActiveRun, 3000);
}

initialise();
