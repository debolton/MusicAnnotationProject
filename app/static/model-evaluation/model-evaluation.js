const api = '/api/model-evaluation';
const $ = id => document.getElementById(id);

let evaluationId = null;
let timer = null;
let last = null;
let pollInFlight = false;


async function read(response) {
    const data = await response.json().catch(() => ({
        detail: 'Invalid response'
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


function escapeHtml(value) {
    return String(value ?? '')
        .replaceAll('&', '&amp;')
        .replaceAll('<', '&lt;')
        .replaceAll('>', '&gt;')
        .replaceAll('"', '&quot;')
        .replaceAll("'", '&#039;');
}


async function lists() {
    const [challengers, releases] = await Promise.all([
        read(
            await fetch(`${api}/challengers`, {
                cache: 'no-store'
            })
        ),
        read(
            await fetch(`${api}/releases`, {
                cache: 'no-store'
            })
        )
    ]);

    $('challenger').innerHTML = challengers
        .map(item => (
            `<option value="${escapeHtml(item.run_id)}">` +
            `${escapeHtml(item.run_id)}</option>`
        ))
        .join('');

    $('release').innerHTML = releases
        .map(item => (
            `<option value="${escapeHtml(item.release_id)}">` +
            `${escapeHtml(item.release_id)}</option>`
        ))
        .join('');
    
    applyRequestedSelection();
}


function number(value) {
    return Number.isFinite(value)
        ? value.toFixed(4)
        : '—';
}


function signed(value) {
    if (!Number.isFinite(value)) {
        return '—';
    }

    return `${value >= 0 ? '+' : ''}${value.toFixed(4)}`;
}


function metric(name, incumbent, challenger) {
    const delta = (
        Number.isFinite(incumbent)
        && Number.isFinite(challenger)
    )
        ? challenger - incumbent
        : null;

    const className = (
        Number.isFinite(delta) && delta >= 0
    )
        ? 'me-pass'
        : 'me-fail';

    return `
        <div class="me-card">
            <span>${escapeHtml(name)}</span>
            <strong>${number(challenger)}</strong>
            <small>
                Incumbent ${number(incumbent)}
                ·
                <span class="${className}">
                    ${signed(delta)}
                </span>
            </small>
        </div>
    `;
}


function stateLabel(state) {
    const labels = {
        queued: 'Queued',
        preparing: 'Preparing evaluation',
        downloading_release: 'Downloading release',
        downloading_challenger: 'Downloading challenger',
        validating_incumbent: 'Validating incumbent',
        incumbent_completed: 'Incumbent complete',
        validating_challenger: 'Validating challenger',
        uploading: 'Saving evidence',
        completed: 'Complete',
        failed: 'Failed'
    };

    return labels[state] || state || 'Unknown';
}


function phaseLabel(data) {
    if (data.message) {
        return data.message;
    }

    const labels = {
        queued: 'Waiting for the evaluation worker',
        preparing: 'Preparing the evaluation workspace',
        downloading_release:
            'Retrieving the immutable validation release',
        downloading_challenger:
            'Retrieving the challenger checkpoint',
        validating_incumbent:
            'Running the frozen incumbent',
        incumbent_completed:
            'Incumbent metrics are available',
        validating_challenger:
            'Running the challenger under identical settings',
        uploading:
            'Preserving metrics, logs and evaluation evidence',
        completed:
            'Incumbent and challenger comparison completed',
        failed:
            'Evaluation stopped before completion'
    };

    return labels[data.state] || 'Evaluation status unavailable';
}


function renderCommentary(data) {
    const element = $('evaluation-commentary');

    if (!element) {
        return;
    }

    if (
        Array.isArray(data.commentary_tail)
        && data.commentary_tail.length
    ) {
        element.textContent = data.commentary_tail.join('\n');
        element.scrollTop = element.scrollHeight;
        return;
    }

    element.textContent = phaseLabel(data);
}


function renderDetailedLog(data) {
    const element = $('evaluation-log');
    const label = $('active-log-name');

    if (!element) {
        return;
    }

    if (label) {
        label.textContent = data.active_log
            ? `Detailed output: ${data.active_log}`
            : 'Detailed output';
    }

    if (
        Array.isArray(data.log_tail)
        && data.log_tail.length
    ) {
        element.textContent = data.log_tail.join('\n');
        element.scrollTop = element.scrollHeight;
        return;
    }

    const placeholders = {
        queued:
            'Evaluation queued. Detailed validation output has not started.',
        preparing:
            'Preparing the evaluation workspace...',
        downloading_release:
            'Downloading the selected immutable release...',
        downloading_challenger:
            'Downloading the challenger checkpoint...',
        validating_incumbent:
            'Starting incumbent validation...',
        incumbent_completed:
            'Incumbent validation completed.',
        validating_challenger:
            'Starting challenger validation...',
        uploading:
            'Validation completed. Saving evidence...',
        completed:
            'Evaluation completed.',
        failed:
            data.error || 'Evaluation failed.'
    };

    element.textContent = (
        placeholders[data.state]
        || 'Waiting for detailed validation output...'
    );
}


function renderIntermediateResults(data) {
    let content = `
        <div class="me-card">
            <span>Current stage</span>
            <strong>${escapeHtml(stateLabel(data.state))}</strong>
            <small>${escapeHtml(phaseLabel(data))}</small>
        </div>
    `;

    if (
        data.incumbent
        && data.incumbent.metrics
        && data.state !== 'completed'
    ) {
        const metrics = data.incumbent.metrics;

        content += `
            <div class="me-card">
                <span>Incumbent validation complete</span>
                <strong>mAP50 ${number(metrics.map50)}</strong>
                <small>
                    mAP50-95 ${number(metrics.map50_95)}
                    · precision ${number(metrics.precision)}
                    · recall ${number(metrics.recall)}
                </small>
            </div>
        `;
    }

    $('results').innerHTML = content;
}


function renderCompletedResults(data) {
    const incumbent = data.incumbent.metrics;
    const challenger = data.challenger.metrics;
    const gate = data.gate;

    $('results').innerHTML =
        metric(
            'Mask precision',
            incumbent.precision,
            challenger.precision
        )
        + metric(
            'Mask recall',
            incumbent.recall,
            challenger.recall
        )
        + metric(
            'Mask mAP50',
            incumbent.map50,
            challenger.map50
        )
        + metric(
            'Mask mAP50-95',
            incumbent.map50_95,
            challenger.map50_95
        )
        + `
            <div class="me-card">
                <span>Gate recommendation</span>
                <strong class="${
                    gate.recommendation
                    === 'eligible_for_adoption'
                        ? 'me-pass'
                        : 'me-fail'
                }">
                    ${
                        escapeHtml(
                            gate.recommendation.replaceAll('_', ' ')
                        )
                    }
                </strong>
            </div>
        `;
}


function stopPolling() {
    if (timer) {
        clearInterval(timer);
        timer = null;
    }
}


function render(data) {
    last = data;

    $('raw').textContent = JSON.stringify(
        data,
        null,
        2
    );

    const stateElement = $('evaluation-state');
    const phaseElement = $('evaluation-phase');

    if (stateElement) {
        stateElement.textContent = stateLabel(
            data.state
        );
        stateElement.dataset.state = (
            data.state || 'unknown'
        );
    }

    if (phaseElement) {
        phaseElement.textContent = phaseLabel(data);
    }

    renderCommentary(data);
    renderDetailedLog(data);

    if (data.state === 'failed') {
        $('results').innerHTML = `
            <div class="me-card">
                <span>Evaluation result</span>
                <strong class="me-fail">
                    Evaluation failed
                </strong>
                <small>
                    ${escapeHtml(
                        data.error
                        || 'Check the running commentary and detailed log.'
                    )}
                </small>
            </div>
        `;

        $('record-decision').disabled = true;
        $('run').disabled = false;

        stopPolling();
        return;
    }

    if (data.state !== 'completed') {
        renderIntermediateResults(data);
        return;
    }

    renderCompletedResults(data);

    $('record-decision').disabled = false;
    $('run').disabled = false;

    stopPolling();
}


async function poll() {
    if (!evaluationId || pollInFlight) {
        return;
    }

    pollInFlight = true;

    try {
        const data = await read(
            await fetch(
                `${api}/evaluations/${
                    encodeURIComponent(evaluationId)
                }`,
                {
                    cache: 'no-store'
                }
            )
        );

        render(data);

    } catch (error) {
        $('evaluation-state').textContent = (
            'Status unavailable'
        );

        $('evaluation-phase').textContent = (
            error.message
        );

        $('evaluation-commentary').textContent = (
            `Could not read evaluation status: ${error.message}`
        );

    } finally {
        pollInFlight = false;
    }
}


function requestBody() {
    return {
        challenger_run_id: $('challenger').value,
        release_id: $('release').value,
        imgsz: +$('imgsz').value,
        batch: +$('batch').value,
        device: $('device').value,

        policy: {
            minimum_map50_delta:
                +$('map50').value,

            minimum_map50_95_delta:
                +$('map5095').value,

            maximum_recall_drop:
                +$('recall-drop').value,

            maximum_precision_drop:
                +$('precision-drop').value,

            maximum_per_source_map50_drop:
                0.02,

            require_all_sets:
                true
        }
    };
}


$('run').onclick = async () => {
    try {
        stopPolling();

        $('run').disabled = true;
        $('record-decision').disabled = true;

        $('evaluation-state').textContent = (
            'Starting'
        );

        $('evaluation-phase').textContent = (
            'Creating evaluation run'
        );

        $('evaluation-commentary').textContent = (
            'Requesting a new incumbent-versus-challenger evaluation...'
        );

        $('evaluation-log').textContent = (
            'Detailed output will appear when validation starts.'
        );

        $('results').innerHTML = `
            <div class="me-card">
                <span>Current stage</span>
                <strong>Starting</strong>
                <small>Creating the evaluation run</small>
            </div>
        `;

        const data = await read(
            await fetch(`${api}/evaluations`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(requestBody())
            })
        );

        evaluationId = data.evaluation_id;

        render(data);

        await poll();

        timer = setInterval(
            poll,
            3000
        );

    } catch (error) {
        $('evaluation-state').textContent = (
            'Could not start'
        );

        $('evaluation-phase').textContent = (
            'Evaluation was not started'
        );

        $('evaluation-commentary').textContent = (
            error.message
        );

        $('run').disabled = false;
    }
};


$('record-decision').onclick = async () => {
    try {
        if (!evaluationId) {
            throw new Error(
                'No completed evaluation is selected.'
            );
        }

        const note = $('decision-note').value.trim();

        if (!note) {
            throw new Error(
                'A decision rationale is required.'
            );
        }

        $('record-decision').disabled = true;

        const data = await read(
            await fetch(`${api}/decisions`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    evaluation_id: evaluationId,
                    decision: $('decision').value,
                    note
                })
            })
        );

        render(data);

    } catch (error) {
        $('evaluation-commentary').textContent += (
            `\nDecision error: ${error.message}`
        );

        $('record-decision').disabled = false;
    }
};


lists().catch(error => {
    $('evaluation-state').textContent = (
        'Configuration error'
    );

    $('evaluation-phase').textContent = (
        'Could not load challengers or releases'
    );

    $('evaluation-commentary').textContent = (
        error.message
    );

    $('evaluation-log').textContent = (
        error.message
    );
});

function applyRequestedSelection() {
    const parameters = new URLSearchParams(
        window.location.search
    );

    const challenger = parameters.get(
        'challenger'
    );

    const release = parameters.get(
        'release'
    );

    if (
        challenger
        && Array.from($('challenger').options)
            .some(option => option.value === challenger)
    ) {
        $('challenger').value = challenger;
    }

    if (
        release
        && Array.from($('release').options)
            .some(option => option.value === release)
    ) {
        $('release').value = release;
    }
}