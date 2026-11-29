const $ = x => document.getElementById(x);

let sid = null;
let batchId = null;
let pageIndex = 0;
let pageCount = 1;
let sourceFilename = null;
let mode = 'pan';
let zoom = 1;
let drawing = false;
let pts = [];
let panning = false;
let last = null;
let correctionPollController = null;

const page = $('page');
const mask = $('mask');
const cv = $('draw');
const ctx = cv.getContext('2d');
const stage = $('stage');
const vp = $('viewport');


/* ============================================================
   STATUS MESSAGES

   Plain text is the default. HTML must be explicitly requested.
   Never pass server/user-controlled error text with { html: true }.
   ============================================================ */

function status(message, options = {}) {
    const element = $('status');

    if (options.html === true) {
        element.innerHTML = message;
    } else {
        element.textContent = message;
    }
}


function showStage(stageName) {
    $('upload').hidden =
        stageName !== 'upload';

    $('review').hidden =
        stageName !== 'review';

    $('whole').hidden =
        stageName !== 'whole';
}


function clearActionState(element) {
    element.classList.remove(
        'completed',
        'warning',
        'failed'
    );
}


function markCompleted(element) {
    clearActionState(element);
    element.classList.add('completed');
}


function markDecision(button, decision) {
    document
        .querySelectorAll('[data-decision]')
        .forEach(clearActionState);

    if (decision === 'approved') {
        button.classList.add('completed');
    } else if (decision === 'return_to_mask') {
        button.classList.add('warning');
    } else if (decision === 'flag_failure') {
        button.classList.add('failed');
    }
}


function setMode(newMode) {
    mode = newMode;

    document.querySelectorAll('[data-mode]').forEach(
        button => {
            button.classList.toggle(
                'active',
                button.dataset.mode === newMode
            );
        }
    );
}


function applyZoom() {
    stage.style.transform = `scale(${zoom})`;

    stage.style.width =
        (page.naturalWidth * zoom) + 'px';

    stage.style.height =
        (page.naturalHeight * zoom) + 'px';
}


function fit() {
    if (!page.naturalWidth) {
        return;
    }

    zoom = Math.min(
        vp.clientWidth / page.naturalWidth,
        (vp.clientHeight - 4) / page.naturalHeight
    );

    applyZoom();
    vp.scrollTo(0, 0);
}


function describeError(data, fallback) {
    if (!data) {
        return fallback;
    }

    if (typeof data === 'string') {
        return data;
    }

    if (typeof data.detail === 'string') {
        return data.detail;
    }

    if (data.detail !== undefined) {
        try {
            return JSON.stringify(data.detail);
        } catch {
            return String(data.detail);
        }
    }

    if (data.message) {
        return String(data.message);
    }

    try {
        return JSON.stringify(data);
    } catch {
        return fallback;
    }
}


async function readResponse(response) {
    const contentType =
        response.headers.get('content-type') || '';

    if (contentType.includes('application/json')) {
        return await response.json();
    }

    const text = await response.text();

    if (!text) {
        return {};
    }

    try {
        return JSON.parse(text);
    } catch {
        return {
            detail: text
        };
    }
}


function cacheBust(url) {
    if (!url) {
        return url;
    }

    return (
        url +
        (url.includes('?') ? '&' : '?') +
        't=' +
        Date.now()
    );
}


function sleep(milliseconds, signal) {
    return new Promise((resolve, reject) => {
        const timer = setTimeout(
            resolve,
            milliseconds
        );

        if (!signal) {
            return;
        }

        if (signal.aborted) {
            clearTimeout(timer);
            reject(
                new DOMException(
                    'Correction polling was cancelled.',
                    'AbortError'
                )
            );
            return;
        }

        signal.addEventListener(
            'abort',
            () => {
                clearTimeout(timer);
                reject(
                    new DOMException(
                        'Correction polling was cancelled.',
                        'AbortError'
                    )
                );
            },
            { once: true }
        );
    });
}


function cancelCorrectionPolling() {
    if (correctionPollController) {
        correctionPollController.abort();
        correctionPollController = null;
    }
}


/* ============================================================
   SESSION CREATION / YOLO
   ============================================================ */

$('generate').onclick = async () => {
    const file = $('file').files[0];

    if (!file) {
        status('Select a page first.');
        return;
    }

    cancelCorrectionPolling();

    const formData = new FormData();
    formData.append('file', file);

    status(
        'Running annotation detector...' +
        '<div class="loader"></div>',
        { html: true }
    );

    try {
        const response = await fetch(
            '/api/session',
            {
                method: 'POST',
                body: formData
            }
        );

        const data = await readResponse(response);

        if (!response.ok) {
            status(
                'Cleanup mask/session creation failed: ' +
                describeError(
                    data,
                    `HTTP ${response.status}`
                )
            );
            return;
        }

        if (
            !data.session_id ||
            !data.image_url ||
            !data.overlay_url
        ) {
            status(
                'Session creation failed: server returned ' +
                'an incomplete response.'
            );
            return;
        }

        sid = data.session_id;
        batchId = data.batch_id || null;
        pageIndex = 0;
        pageCount = data.page_count || 1;
        sourceFilename = file.name;

        clearActionState($('authorise'));
        if ($('package')) clearActionState($('package'));
        if ($('download')) $('download').classList.remove('completed');
        if ($('download')) $('download').hidden = true;
        if ($('download')) $('download').removeAttribute('href');

        document
            .querySelectorAll('[data-decision]')
            .forEach(clearActionState);

        page.onload = () => {
            cv.width = page.naturalWidth;
            cv.height = page.naturalHeight;

            cv.style.width =
                page.naturalWidth + 'px';

            cv.style.height =
                page.naturalHeight + 'px';

            fit();
        };

        page.src = cacheBust(data.image_url);
        mask.src = cacheBust(data.overlay_url);

        markCompleted($('generate'));
        showStage('review');

        status(
            'Review the cleanup mask with ADD / ERASE.'
        );

    } catch (error) {
        status(
            'Cleanup mask/session creation failed: ' +
            error.message
        );
    }
};


/* ============================================================
   VIEW / EDIT CONTROLS
   ============================================================ */

document
    .querySelectorAll('[data-mode]')
    .forEach(
        button => {
            button.onclick = () =>
                setMode(button.dataset.mode);
        }
    );


$('fit').onclick = fit;


$('zin').onclick = () => {
    zoom = Math.min(
        4,
        zoom * 1.25
    );

    applyZoom();
};


$('zout').onclick = () => {
    zoom = Math.max(
        0.15,
        zoom / 1.25
    );

    applyZoom();
};


function point(event) {
    const rect = cv.getBoundingClientRect();

    return [
        (
            event.clientX -
            rect.left
        ) * cv.width / rect.width,

        (
            event.clientY -
            rect.top
        ) * cv.height / rect.height
    ];
}


cv.onpointerdown = event => {
    event.preventDefault();

    cv.setPointerCapture(event.pointerId);

    if (mode === 'pan') {
        panning = true;

        last = [
            event.clientX,
            event.clientY
        ];

        return;
    }

    if (!sid) {
        status('Create a session before editing the mask.');
        return;
    }

    drawing = true;
    pts = [point(event)];
};


cv.onpointermove = event => {
    if (panning) {
        vp.scrollLeft -=
            event.clientX - last[0];

        vp.scrollTop -=
            event.clientY - last[1];

        last = [
            event.clientX,
            event.clientY
        ];

        return;
    }

    if (!drawing) {
        return;
    }

    pts.push(point(event));

    ctx.clearRect(
        0,
        0,
        cv.width,
        cv.height
    );

    ctx.strokeStyle =
        mode === 'add'
            ? '#06f'
            : '#0c5';

    ctx.lineWidth = +$('brush').value;
    ctx.lineCap = 'round';
    ctx.beginPath();

    pts.forEach(
        (p, index) => {
            if (index) {
                ctx.lineTo(...p);
            } else {
                ctx.moveTo(...p);
            }
        }
    );

    ctx.stroke();
};


cv.onpointerup = async () => {
    if (panning) {
        panning = false;
        return;
    }

    if (!drawing) {
        return;
    }

    drawing = false;

    try {
        const response = await fetch(
            `/api/session/${sid}/stroke`,
            {
                method: 'POST',
                headers: {
                    'Content-Type':
                        'application/json'
                },
                body: JSON.stringify({
                    mode: mode,
                    brush: +$('brush').value,
                    points: pts,
                    view_width: cv.width,
                    view_height: cv.height
                })
            }
        );

        const data = await readResponse(response);

        ctx.clearRect(
            0,
            0,
            cv.width,
            cv.height
        );

        if (!response.ok) {
            status(
                'Mask edit failed: ' +
                describeError(
                    data,
                    `HTTP ${response.status}`
                )
            );
            return;
        }

        if (!data.overlay_url) {
            status(
                'Mask edit failed: server returned ' +
                'no overlay URL.'
            );
            return;
        }

        mask.src = cacheBust(data.overlay_url);

        status(
            `Mask revision ${data.revision} saved.`
        );

    } catch (error) {
        ctx.clearRect(
            0,
            0,
            cv.width,
            cv.height
        );

        status(
            'Mask edit failed: ' +
            error.message
        );
    }
};


cv.onpointercancel = () => {
    drawing = false;
    panning = false;
    pts = [];

    ctx.clearRect(
        0,
        0,
        cv.width,
        cv.height
    );
};


/* ============================================================
   UNDO
   ============================================================ */

$('undo').onclick = async () => {
    if (!sid) {
        status('Create a session before using undo.');
        return;
    }

    try {
        const response = await fetch(
            `/api/session/${sid}/undo`,
            {
                method: 'POST'
            }
        );

        const data = await readResponse(response);

        if (!response.ok) {
            status(
                'Undo failed: ' +
                describeError(
                    data,
                    `HTTP ${response.status}`
                )
            );
            return;
        }

        if (!data.overlay_url) {
            status(
                'Undo failed: server returned ' +
                'no overlay URL.'
            );
            return;
        }

        mask.src = cacheBust(data.overlay_url);

        status(
            `Returned to mask revision ${data.revision}.`
        );

    } catch (error) {
        status(
            'Undo failed: ' +
            error.message
        );
    }
};


/* ============================================================
   ASYNCHRONOUS CORRECTION STATUS
   ============================================================ */

async function waitForCorrection(
    statusUrl,
    options = {}
) {
    const pollMilliseconds =
        options.pollMilliseconds ?? 500;

    const maximumPolls =
        options.maximumPolls ?? 1200;

    const signal = options.signal;

    for (
        let attempt = 1;
        attempt <= maximumPolls;
        attempt += 1
    ) {
        if (signal?.aborted) {
            throw new DOMException(
                'Correction polling was cancelled.',
                'AbortError'
            );
        }

        const response = await fetch(
            cacheBust(statusUrl),
            {
                method: 'GET',
                cache: 'no-store',
                signal: signal
            }
        );

        const data = await readResponse(response);

        if (!response.ok) {
            throw new Error(
                'Correction status request failed: ' +
                describeError(
                    data,
                    `HTTP ${response.status}`
                )
            );
        }

        const correctionStatus =
            data.correction_status;

        if (correctionStatus === 'SUCCEEDED') {
            if (
                !data.original_url ||
                !data.corrected_url ||
                !data.a5_n88_url
            ) {
                throw new Error(
                    'Correction completed, but the server ' +
                    'returned incomplete A5-N88 result URLs.'
                );
            }

            return data;
        }

        if (correctionStatus === 'FAILED') {
            const stageName =
                data.last_error_stage ||
                'CORRECTION';

            const errorType =
                data.last_error_type ||
                'CorrectionError';

            const message =
                data.last_error_message ||
                'Background correction failed.';

            throw new Error(
                `${stageName}: ${errorType}: ${message}`
            );
        }

        if (
            correctionStatus !== 'PENDING' &&
            correctionStatus !== 'RUNNING'
        ) {
            throw new Error(
                'Server returned an unexpected ' +
                `correction status: ${correctionStatus}`
            );
        }

        status(
            correctionStatus === 'RUNNING'
                ? (
                    'Running Notebook 87 A1 and ' +
                    'A5-N88 cleanup...' +
                    '<div class="loader"></div>'
                )
                : (
                    'A5-N88 correction is queued...' +
                    '<div class="loader"></div>'
                ),
            { html: true }
        );

        await sleep(
            pollMilliseconds,
            signal
        );
    }

    throw new Error(
        'Correction status polling limit was reached.'
    );
}


function showCorrectionResult(data) {
    markCompleted($('authorise'));
    showStage('whole');

    $('original').src =
        cacheBust(data.original_url);

    $('corrected').src =
        cacheBust(data.corrected_url);

    const diagnostics = [
        [
            'a1',
            'Notebook 87 A1 corrected'
        ],
        [
            'a5_n88',
            'A5-N88 corrected'
        ],
        [
            'operational',
            'Operational corrected'
        ],
        [
            'decisions',
            'A5-N88 decision overlay'
        ]
    ];

    $('diaglinks').innerHTML =
        diagnostics
            .map(
                ([key, label]) =>
                    `<a target="_blank" ` +
                    `rel="noopener" ` +
                    `href="/api/session/${sid}` +
                    `/diagnostic/${key}">` +
                    `${label}</a>`
            )
            .join(' · ');

    const d = data.diagnostics || {};

    const prepared =
        d.prepared_mask_pixels ?? '?';

    const ambiguous =
        d.ambiguous_pixels ?? '?';

    const eligible =
        d.a5_n88_eligible_pixels ?? '?';

    const clean =
        d.a5_n88_clean_pixels ?? '?';

    const changed =
        d.a5_n88_changed_from_a1 ?? '?';

    const drift =
        d.outside_mask_drift ?? '?';

    const regression =
        d.non_clean_a1_regression ?? '?';

    const operationalStage =
        data.operational_stage ||
        'A5_N88';

    status(
        `A5-N88 complete. ` +
        `Operational stage ${operationalStage}; ` +
        `prepared mask ${prepared} px; ` +
        `V7.8 ambiguous ${ambiguous} px; ` +
        `A5-N88 eligible ${eligible} px; ` +
        `CLEAN ${clean} px; ` +
        `changed from A1 ${changed} px; ` +
        `outside-mask drift ${drift} px; ` +
        `non-CLEAN A1 regression ${regression} px.`
    );

    $('whole').scrollIntoView({
        behavior: 'smooth'
    });
}


/* ============================================================
   AUTHORISE MASK / QUEUE NOTEBOOK 87 A1 + A5-N88
   ============================================================ */

$('authorise').onclick = async () => {
    if (!sid) {
        status('Create a session before authorising the mask.');
        return;
    }

    cancelCorrectionPolling();

    clearActionState($('authorise'));
    if ($('package')) clearActionState($('package'));

    if ($('download')) $('download').classList.remove('completed');

    document
        .querySelectorAll('[data-decision]')
        .forEach(clearActionState);

    status(
        'Authorising mask and queueing ' +
        'Notebook 87 A1 / A5-N88 cleanup...' +
        '<div class="loader"></div>',
        { html: true }
    );

    if ($('download')) $('download').hidden = true;
    if ($('download')) $('download').removeAttribute('href');
    $('authorise').disabled = true;

    correctionPollController =
        new AbortController();

    try {
        const response = await fetch(
            `/api/session/${sid}/authorise-mask`,
            {
                method: 'POST',
                signal:
                    correctionPollController.signal
            }
        );

        const queued = await readResponse(response);

        if (!response.ok) {
            status(
                'Correction authorisation failed: ' +
                describeError(
                    queued,
                    `HTTP ${response.status}`
                )
            );
            return;
        }

        const statusUrl =
            queued.status_url ||
            `/api/session/${sid}/status`;

        status(
            'A5-N88 correction is queued...' +
            '<div class="loader"></div>',
            { html: true }
        );

        const completed =
            await waitForCorrection(
                statusUrl,
                {
                    signal:
                        correctionPollController.signal
                }
            );

        showCorrectionResult(completed);

    } catch (error) {
        if (error.name === 'AbortError') {
            return;
        }

        status(
            'Correction failed: ' +
            error.message
        );

    } finally {
        $('authorise').disabled = false;
        correctionPollController = null;
    }
};


/* ============================================================
   WHOLE-PAGE REVIEW DECISION
   ============================================================ */

document
    .querySelectorAll('[data-decision]')
    .forEach(
        button => {
            button.onclick = async () => {
                if (!sid) {
                    status(
                        'Create a session before saving a review decision.'
                    );
                    return;
                }

                const decision =
                    button.dataset.decision;

                if ($('download')) $('download').hidden = true;
                if ($('download')) $('download').removeAttribute('href');

                status(
                    `Saving whole-page decision: ${decision}...` +
                    '<div class="loader"></div>',
                    { html: true }
                );

                const approved =
                    decision === 'approved';

                button.disabled = true;

                try {
                    const response = await fetch(
                        `/api/session/${sid}/approval`,
                        {
                            method: 'POST',
                            headers: {
                                'Content-Type':
                                    'application/json'
                            },
                            body: JSON.stringify({
                                status: decision,
                                note: $('note').value,
                                mask_status:
                                    approved
                                        ? 'approved'
                                        : 'rejected',
                                a1_status:
                                    approved
                                        ? 'approved'
                                        : 'rejected',
                                a5_n88_status:
                                    approved
                                        ? 'approved'
                                        : 'rejected'
                            })
                        }
                    );

                    const data =
                        await readResponse(response);

                    if (!response.ok) {
                        status(
                            'Whole-page decision failed: ' +
                            describeError(
                                data,
                                `HTTP ${response.status}`
                            )
                        );
                        return;
                    }

                    if (decision === 'return_to_mask') {
                        const transitionResponse =
                            await fetch(
                                data.return_to_mask_url ||
                                `/api/session/${sid}/return-to-mask`,
                                {
                                    method: 'POST'
                                }
                            );

                        const transition =
                            await readResponse(
                                transitionResponse
                            );

                        if (!transitionResponse.ok) {
                            status(
                                'Return to mask failed: ' +
                                describeError(
                                    transition,
                                    `HTTP ${transitionResponse.status}`
                                )
                            );
                            return;
                        }

                        if (transition.overlay_url) {
                            mask.src = cacheBust(
                                transition.overlay_url
                            );
                        }

                        clearActionState($('authorise'));
                        if ($('package')) clearActionState($('package'));

                        $('download').classList.remove(
                            'completed'
                        );

                        document
                            .querySelectorAll('[data-decision]')
                            .forEach(clearActionState);

                        showStage('review');

                        status(
                            'Correction invalidated. ' +
                            'The mask is unlocked for further review.'
                        );

                        $('review').scrollIntoView({
                            behavior: 'smooth'
                        });

                        return;
                    }

                    markDecision(button, decision);

                    if (decision === 'approved') {
                        if (data.pdf_url) {
                            status('Approved. Evidence saved. Downloading CLEAN PDF...<div class="loader"></div>', { html: true });
                            await downloadCleanPdf(data.pdf_url, data.pdf_filename);
                            status(`Approved. Evidence saved and ${data.pdf_filename} downloaded.`);
                        } else {
                            status(`Approved. Evidence saved. ${data.approved_page_count || 1} of ${data.page_count || pageCount} pages approved.`);
                        }
                        const nextButton = ensureNextPageButton();
                        nextButton.textContent = data.batch_complete ? 'Next batch' : 'Next page';
                        nextButton.hidden = false;
                        if (data.batch_complete) nextButton.onclick = resetForNextUpload;
                        else nextButton.onclick = loadNextPage;
                    } else {
                        status(`Whole-page decision saved: ${data.status}.`);
                    }

                } catch (error) {
                    status(
                        'Whole-page decision failed: ' +
                        error.message
                    );

                } finally {
                    button.disabled = false;
                }
            };
        }
    );


/* ============================================================
   CLEAN PDF DOWNLOAD / NEXT PAGE
   ============================================================ */

function ensureNextPageButton() {
    let button = $('next-page');
    if (button) return button;
    button = document.createElement('button');
    button.id = 'next-page';
    button.type = 'button';
    button.textContent = 'Next page';
    button.hidden = true;
    const host = $('whole') || document.body;
    host.appendChild(button);
    button.onclick = loadNextPage;
    return button;
}

async function downloadCleanPdf(url, filename) {
    const response = await fetch(url, { cache: 'no-store' });
    if (!response.ok) {
        const data = await readResponse(response);
        throw new Error(describeError(data, `HTTP ${response.status}`));
    }
    const blob = await response.blob();
    if (!blob.size) throw new Error('The CLEAN PDF is empty.');
    const objectUrl = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = objectUrl;
    link.download = filename || 'cleaned_pages_CLEAN.pdf';
    link.style.display = 'none';
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
}

function loadSessionPage(data) {
    sid = data.page_id || data.session_id;
    pageIndex = Number(data.page_index ?? pageIndex);
    clearActionState($('authorise'));
    document.querySelectorAll('[data-decision]').forEach(clearActionState);
    page.onload = () => {
        cv.width = page.naturalWidth;
        cv.height = page.naturalHeight;
        cv.style.width = page.naturalWidth + 'px';
        cv.style.height = page.naturalHeight + 'px';
        fit();
    };
    page.src = cacheBust(`/api/session/${sid}/image`);
    mask.src = cacheBust(`/api/session/${sid}/overlay?rev=0`);
    showStage('review');
    status(`Page ${pageIndex + 1} of ${pageCount}: review the cleanup mask.`);
    $('review').scrollIntoView({ behavior: 'smooth' });
}

async function loadNextPage() {
    if (!batchId) {
        resetForNextUpload();
        return;
    }
    const response = await fetch(
        `/api/batch/${batchId}/next-mask?after_index=${pageIndex}`,
        { cache: 'no-store' }
    );
    const data = await readResponse(response);
    if (!response.ok) {
        status('Next page failed: ' + describeError(data, `HTTP ${response.status}`));
        return;
    }
    if (!data.page) {
        status('The next page is still processing. Try Next page again shortly.');
        return;
    }
    ensureNextPageButton().hidden = true;
    loadSessionPage(data.page);
}

function resetForNextUpload() {
    cancelCorrectionPolling();
    sid = null;
    batchId = null;
    pageIndex = 0;
    pageCount = 1;
    sourceFilename = null;
    $('file').value = '';
    page.removeAttribute('src');
    mask.removeAttribute('src');
    $('original').removeAttribute('src');
    $('corrected').removeAttribute('src');
    $('note').value = '';
    $('diaglinks').innerHTML = '';
    ensureNextPageButton().hidden = true;
    document.querySelectorAll('[data-decision]').forEach(clearActionState);
    clearActionState($('authorise'));
    showStage('upload');
    status('Select the next file or batch.');
}

/* ============================================================
   INITIAL UI STATE
   ============================================================ */

setMode('pan');
showStage('upload');

if ($('download')) $('download').hidden = true;
if ($('download')) $('download').removeAttribute('href');


/* ============================================================
   PRESENTATION ENHANCEMENTS
   These listeners do not alter endpoint paths, payloads or response handling.
   ============================================================ */

(() => {
    const fileInput = document.getElementById('file');
    const fileName = document.getElementById('file-name');
    const brush = document.getElementById('brush');
    const brushValue = document.getElementById('brush-value');
    const statusElement = document.getElementById('status');
    const steps = document.querySelectorAll('.step');

    if (fileInput && fileName) {
        fileInput.addEventListener('change', () => {
            const selected =
                fileInput.files && fileInput.files[0];

            fileName.textContent = selected
                ? `${selected.name} · ${(selected.size / 1048576).toFixed(2)} MB`
                : 'PDF, PNG, JPG, TIFF or other supported image';
        });
    }

    if (brush && brushValue) {
        const updateBrush = () => {
            brushValue.value = brush.value;
        };

        brush.addEventListener(
            'input',
            updateBrush
        );

        updateBrush();
    }

    const syncPresentation = () => {
        if (statusElement) {
            const busy = Boolean(
                statusElement.querySelector('.loader')
            );

            statusElement.classList.toggle(
                'is-busy',
                busy
            );
        }

        const review = document.getElementById('review');
        const whole = document.getElementById('whole');
        const download = document.getElementById('next-page');

        let active = 0;

        if (review && !review.hidden) {
            active = 1;
        }

        if (whole && !whole.hidden) {
            active = 2;
        }

        if (download && !download.hidden) {
            active = 3;
        }

        steps.forEach(
            (step, index) =>
                step.classList.toggle(
                    'step--active',
                    index === active
                )
        );
    };

    if (statusElement) {
        new MutationObserver(
            syncPresentation
        ).observe(
            statusElement,
            {
                childList: true,
                subtree: true,
                characterData: true
            }
        );
    }

    new MutationObserver(
        syncPresentation
    ).observe(
        document.body,
        {
            attributes: true,
            subtree: true,
            attributeFilter: ['hidden']
        }
    );

    syncPresentation();
})();
