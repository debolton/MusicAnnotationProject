const api = '/api/release-trainer';
const $ = id => document.getElementById(id);

let watchedRunId = null;
let pollTimer = null;
let pollInFlight = false;
let lastObservedEpoch = 0;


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

    if (!element) {
        return;
    }

    element.textContent = (
        typeof value === 'string'
            ? value
            : JSON.stringify(value, null, 2)
    );
}


function finite(value) {
    return Number.isFinite(Number(value));
}


function formatMetric(value, places = 4) {
    return finite(value)
        ? Number(value).toFixed(places)
        : '—';
}


function escapeHtml(value) {
    return String(value ?? '')
        .replaceAll('&', '&amp;')
        .replaceAll('<', '&lt;')
        .replaceAll('>', '&gt;')
        .replaceAll('"', '&quot;')
        .replaceAll("'", '&#039;');
}


async function loadReleases() {
    const rows = await read(
        await fetch(`${api}/releases`, {
            cache: 'no-store'
        })
    );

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

    if (!element) {
        return;
    }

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

    const details = [
        capability.torch_version
            ? `PyTorch ${capability.torch_version}`
            : null,

        capability.ultralytics_version
            ? `Ultralytics ${capability.ultralytics_version}`
            : null
    ].filter(Boolean);

    if (details.length) {
        element.title = details.join(' · ');
    }
}


async function loadCapability() {
    const element = $('capability');

    if (!element) {
        return;
    }

    try {
        const capability = await read(
            await fetch(`${api}/capabilities`, {
                cache: 'no-store'
            })
        );

        renderCapability(capability);

    } catch (error) {
        element.textContent = (
            `Runtime unavailable: ${error.message}`
        );

        element.classList.remove(
            'rt-capability--green',
            'rt-capability--amber'
        );

        element.classList.add(
            'rt-capability--red'
        );
    }
}


function stateLabel(state) {
    const labels = {
        starting: 'Starting',
        queued: 'Queued',
        downloading: 'Downloading dataset',
        validating_dataset: 'Checking dataset',
        preparing: 'Preparing training',
        running: 'Training challenger',
        cancelling: 'Cancelling',
        uploading: 'Saving challenger',
        completed: 'Challenger ready',
        cancelled: 'Cancelled',
        failed: 'Failed'
    };

    return labels[state] || state || 'Status unknown';
}


function stateMessage(run) {
    if (run.message) {
        return run.message;
    }

    const release = run.release_id
        ? ` “${run.release_id}”`
        : '';

    switch (run.state) {
        case 'starting':
            return 'The trainer is being reserved.';

        case 'queued':
            return 'The training run is queued.';

        case 'downloading':
            return (
                `Downloading dataset release${release}. ` +
                'The trainer is reserved.'
            );

        case 'validating_dataset':
            return (
                'Download finished. Checking the dataset before training.'
            );

        case 'preparing':
            return (
                'The dataset is ready. Preparing the training process.'
            );

        case 'running':
            return (
                'Model training is in progress. Metrics and raw output ' +
                'will update after each completed epoch.'
            );

        case 'cancelling':
            return (
                'Cancellation requested. Waiting for the active task to stop.'
            );

        case 'uploading':
            return (
                'Training finished. Preserving the challenger checkpoint ' +
                'and diagnostics.'
            );

        case 'completed':
            return (
                'Training completed. The challenger is retained but has ' +
                'not been promoted.'
            );

        case 'cancelled':
            return 'The training run was cancelled.';

        case 'failed':
            return run.error
                ? `Training failed: ${run.error}`
                : (
                    'Training failed. Check the output below for details.'
                );

        default:
            return 'Checking the training run status.';
    }
}


function runIsActive(run) {
    return [
        'starting',
        'queued',
        'downloading',
        'validating_dataset',
        'preparing',
        'running',
        'cancelling',
        'uploading'
    ].includes(run?.state);
}


function setStage(id, state) {
    const element = $(id);

    if (!element) {
        return;
    }

    element.dataset.stageState = state;
}


function renderStages(run) {
    const completed = new Set();
    let active = null;

    switch (run.state) {
        case 'downloading':
        case 'validating_dataset':
            active = 'dataset';
            break;

        case 'preparing':
            completed.add('dataset');
            active = 'preparing';
            break;

        case 'running':
        case 'cancelling':
            completed.add('dataset');
            completed.add('preparing');
            active = 'training';
            break;

        case 'uploading':
            completed.add('dataset');
            completed.add('preparing');
            completed.add('training');
            active = 'saving';
            break;

        case 'completed':
            completed.add('dataset');
            completed.add('preparing');
            completed.add('training');
            completed.add('saving');
            completed.add('ready');
            break;

        case 'failed':
        case 'cancelled':
            if (run.dataset_revision) {
                completed.add('dataset');
            }

            if (run.started_utc) {
                completed.add('preparing');
            }
            break;
    }

    const stages = [
        'dataset',
        'preparing',
        'training',
        'saving',
        'ready'
    ];

    for (const stage of stages) {
        setStage(
            `stage-${stage}`,
            completed.has(stage)
                ? 'complete'
                : active === stage
                    ? 'active'
                    : 'pending'
        );
    }
}


function renderProgress(run) {
    const section = $('training-progress');

    if (!section) {
        return;
    }

    section.hidden = !run;

    if (!run) {
        return;
    }

    const progress = run.progress || {};
    const current = Number(progress.current_epoch || 0);
    const total = Number(progress.total_epochs || run.epochs || 0);
    const percent = Number(progress.percent || 0);

    let label;

    if (run.state === 'completed') {
        label = total
            ? `Training complete · ${current || total} epochs recorded`
            : 'Training complete';

    } else if (run.state === 'uploading') {
        label = 'Training complete · saving challenger';

    } else if (run.state === 'running') {
        label = total
            ? `Epoch ${current} of ${total}`
            : 'Training in progress';

    } else {
        label = stateLabel(run.state);
    }

    $('progress-label').textContent = label;

    $('progress-percent').textContent = (
        run.state === 'completed'
            ? '100%'
            : `${Math.max(0, Math.min(percent, 100)).toFixed(1)}%`
    );

    const displayedPercent = (
        run.state === 'completed'
            ? 100
            : Math.max(0, Math.min(percent, 100))
    );

    $('progress-fill').style.width = (
        `${displayedPercent}%`
    );

    const track = section.querySelector(
        '.rt-progress__track'
    );

    if (track) {
        track.setAttribute(
            'aria-valuenow',
            String(displayedPercent)
        );
    }

    renderStages(run);
}


function setMetric(id, value, places = 4) {
    const element = $(id);

    if (element) {
        element.textContent = formatMetric(
            value,
            places
        );
    }
}


function renderMetrics(run) {
    const section = $('training-metrics');

    if (!section) {
        return;
    }

    const metrics = run?.metrics;
    const best = run?.best_metrics;

    section.hidden = !metrics;

    if (!metrics) {
        return;
    }

    const total = (
        run.progress?.total_epochs
        || run.epochs
        || 0
    );

    $('metric-epoch').textContent = (
        `${metrics.epoch ?? '—'}${total ? ` / ${total}` : ''}`
    );

    $('metric-epoch-detail').textContent = (
        run.state === 'completed'
            ? 'Final completed epoch'
            : 'Latest completed epoch'
    );

    setMetric(
        'metric-box-loss',
        metrics.train_box_loss,
        5
    );

    setMetric(
        'metric-seg-loss',
        metrics.train_seg_loss,
        5
    );

    setMetric(
        'metric-cls-loss',
        metrics.train_cls_loss,
        5
    );

    setMetric(
        'metric-precision',
        metrics.precision
    );

    setMetric(
        'metric-recall',
        metrics.recall
    );

    setMetric(
        'metric-map50',
        metrics.map50
    );

    setMetric(
        'metric-map50-95',
        metrics.map50_95
    );

    $('metric-best').textContent = best
        ? (
            `Best epoch ${best.epoch} · ` +
            `mAP50-95 ${formatMetric(best.map50_95)}`
        )
        : 'Best epoch not available';
}


function commentaryLines(run) {
    const lines = Array.isArray(run.commentary_tail)
        ? [...run.commentary_tail]
        : [];

    const epoch = Number(
        run.progress?.current_epoch || 0
    );

    const total = Number(
        run.progress?.total_epochs || run.epochs || 0
    );

    if (
        run.state === 'running'
        && epoch > 0
        && epoch !== lastObservedEpoch
    ) {
        lastObservedEpoch = epoch;
    }

    if (run.state === 'running' && epoch > 0) {
        const metrics = run.metrics || {};

        lines.push(
            `[LIVE] Epoch ${epoch}${total ? ` of ${total}` : ''} complete · ` +
            `seg_loss=${formatMetric(metrics.train_seg_loss, 5)} · ` +
            `precision=${formatMetric(metrics.precision)} · ` +
            `recall=${formatMetric(metrics.recall)} · ` +
            `mAP50=${formatMetric(metrics.map50)} · ` +
            `mAP50-95=${formatMetric(metrics.map50_95)}`
        );
    }

    return lines;
}


function renderCommentary(run) {
    const element = $('training-commentary');

    if (!element) {
        return;
    }

    const lines = commentaryLines(run);

    if (lines.length) {
        element.textContent = lines.join('\n');
    } else {
        element.textContent = stateMessage(run);
    }

    element.scrollTop = element.scrollHeight;
}


function renderTrainingLog(run) {
    const element = $('training-log');

    if (!element) {
        return;
    }

    if (
        Array.isArray(run.log_tail)
        && run.log_tail.length
    ) {
        element.textContent = (
            run.log_tail.join('\n')
        );

        element.scrollTop = (
            element.scrollHeight
        );

        return;
    }

    const placeholders = {
        starting:
            'Requesting the trainer lock…',

        queued:
            'Training is queued.',

        downloading:
            'Dataset transfer is in progress. Raw training output will ' +
            'appear when the Ultralytics process starts.',

        validating_dataset:
            'Dataset downloaded. Validating release contents…',

        preparing:
            'Preparing the Ultralytics process…',

        running:
            'Training process started. Waiting for output…',

        cancelling:
            'Cancellation requested…',

        uploading:
            'Training output complete. Saving challenger artefacts…',

        completed:
            'Training completed successfully.',

        cancelled:
            'Training was cancelled.',

        failed:
            run.error || 'Training failed.'
    };

    element.textContent = (
        placeholders[run.state]
        || 'Waiting for training output…'
    );
}


function evaluationUrl(run) {
    const params = new URLSearchParams();

    if (run.run_id) {
        params.set(
            'challenger',
            run.run_id
        );
    }

    if (run.release_id) {
        params.set(
            'release',
            run.release_id
        );
    }

    const query = params.toString();

    return query
        ? `/model-evaluation?${query}`
        : '/model-evaluation';
}


function renderReady(run) {
    const section = $('challenger-ready');

    if (!section) {
        return;
    }

    section.hidden = run.state !== 'completed';

    if (run.state !== 'completed') {
        return;
    }

    const best = run.best_metrics || {};

    $('ready-run-id').textContent = (
        run.run_id || '—'
    );

    $('ready-release').textContent = (
        run.release_id || '—'
    );

    $('ready-checkpoint').textContent = (
        run.best_checkpoint || '—'
    );

    $('ready-sha').textContent = (
        run.best_checkpoint_sha256
        || run.training_manifest?.output?.best_pt_sha256
        || '—'
    );

    $('ready-best-epoch').textContent = (
        best.epoch ?? '—'
    );

    $('ready-best-map').textContent = (
        formatMetric(best.map50_95)
    );

    $('open-evaluation').href = (
        evaluationUrl(run)
    );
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

        messageElement.textContent = (
            'No training run is active.'
        );

        startButton.disabled = false;
        cancelButton.disabled = true;

        $('training-progress').hidden = true;
        $('training-metrics').hidden = true;
        $('challenger-ready').hidden = true;

        out(
            'training-status-raw',
            {}
        );

        return;
    }

    stateElement.textContent = stateLabel(
        run.state
    );

    stateElement.dataset.state = (
        run.state || 'unknown'
    );

    idElement.textContent = (
        run.run_id
        || watchedRunId
        || 'Run starting'
    );

    messageElement.textContent = (
        stateMessage(run)
    );

    const currentlyActive = (
        active || runIsActive(run)
    );

    startButton.disabled = currentlyActive;

    cancelButton.disabled = ![
        'downloading',
        'validating_dataset',
        'preparing',
        'running'
    ].includes(run.state);

    renderProgress(run);
    renderMetrics(run);
    renderCommentary(run);
    renderTrainingLog(run);
    renderReady(run);

    out(
        'training-status-raw',
        run
    );
}


async function getRunStatus(runId) {
    return read(
        await fetch(
            `${api}/training-runs/${
                encodeURIComponent(runId)
            }`,
            {
                cache: 'no-store'
            }
        )
    );
}


async function pollActiveRun() {
    if (pollInFlight) {
        return;
    }

    pollInFlight = true;

    try {
        const data = await read(
            await fetch(
                `${api}/training-runs/active`,
                {
                    cache: 'no-store'
                }
            )
        );

        if (data.active) {
            const run = data.run || {
                run_id: data.run_id,
                state: data.state || 'starting'
            };

            watchedRunId = (
                run.run_id
                || data.run_id
                || watchedRunId
            );

            renderRun(
                run,
                true
            );

            return;
        }

        if (watchedRunId) {
            try {
                const run = await getRunStatus(
                    watchedRunId
                );

                renderRun(
                    run,
                    false
                );

            } catch {
                renderRun(
                    null,
                    false
                );
            }

        } else {
            renderRun(
                null,
                false
            );
        }

    } catch (error) {
        $('start-training').disabled = true;

        $('run-state').textContent = (
            'Status unavailable'
        );

        $('run-state').dataset.state = (
            'failed'
        );

        $('run-message').textContent = (
            'Cannot check whether training is active: ' +
            error.message
        );

        $('training-commentary').textContent = (
            `Status error: ${error.message}`
        );

    } finally {
        pollInFlight = false;
    }
}


async function runPreflight() {
    try {
        const result = await read(
            await fetch(
                `${api}/preflight?validation_percent=${
                    encodeURIComponent(
                        $('validation').value
                    )
                }`,
                {
                    cache: 'no-store'
                }
            )
        );

        out(
            'preflight-output',
            result
        );

    } catch (error) {
        out(
            'preflight-output',
            error.message
        );
    }
}


async function buildRelease() {
    try {
        const result = await read(
            await fetch(
                `${api}/releases`,
                {
                    method: 'POST',

                    headers: {
                        'Content-Type':
                            'application/json'
                    },

                    body: JSON.stringify({
                        release_id:
                            $('release-id').value,

                        validation_percent:
                            Number(
                                $('validation').value
                            ),

                        seed:
                            Number(
                                $('seed').value
                            ),

                        note:
                            $('release-note').value
                    })
                }
            )
        );

        out(
            'preflight-output',
            result
        );

        await loadReleases();

    } catch (error) {
        out(
            'preflight-output',
            error.message
        );
    }
}


async function startTraining() {
    const button = $('start-training');

    button.disabled = true;
    lastObservedEpoch = 0;

    $('run-state').textContent = 'Starting';
    $('run-state').dataset.state = 'starting';

    $('run-message').textContent = (
        'Requesting the trainer lock…'
    );

    $('training-commentary').textContent = (
        'Creating a new challenger training run…'
    );

    $('training-log').textContent = (
        'Detailed Ultralytics output will appear when training starts.'
    );

    $('challenger-ready').hidden = true;

    try {
        const run = await read(
            await fetch(
                `${api}/training-runs`,
                {
                    method: 'POST',

                    headers: {
                        'Content-Type':
                            'application/json'
                    },

                    body: JSON.stringify(
                        trainingPayload()
                    )
                }
            )
        );

        watchedRunId = run.run_id;

        renderRun(
            run,
            true
        );

        await pollActiveRun();

    } catch (error) {
        $('run-state').textContent = (
            'Could not start'
        );

        $('run-state').dataset.state = (
            'failed'
        );

        $('run-message').textContent = (
            error.message
        );

        $('training-commentary').textContent = (
            error.message
        );

        await pollActiveRun();
    }
}


async function cancelTraining() {
    if (!watchedRunId) {
        return;
    }

    $('cancel-training').disabled = true;

    try {
        const run = await read(
            await fetch(
                `${api}/training-runs/${
                    encodeURIComponent(
                        watchedRunId
                    )
                }/cancel`,
                {
                    method: 'POST'
                }
            )
        );

        renderRun(
            run,
            true
        );

        await pollActiveRun();

    } catch (error) {
        $('run-message').textContent = (
            `Could not cancel the run: ${error.message}`
        );
    }
}


$('preflight').addEventListener(
    'click',
    runPreflight
);

$('build-release').addEventListener(
    'click',
    buildRelease
);

$('start-training').addEventListener(
    'click',
    startTraining
);

$('cancel-training').addEventListener(
    'click',
    cancelTraining
);


async function initialise() {
    await loadCapability();

    try {
        await loadReleases();

    } catch (error) {
        out(
            'preflight-output',
            `Could not load releases: ${error.message}`
        );
    }

    await pollActiveRun();

    pollTimer = setInterval(
        pollActiveRun,
        3000
    );
}


initialise();