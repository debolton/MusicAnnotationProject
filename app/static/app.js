const $ = x => document.getElementById(x);

let sid = null;
let batchId = null;
let pageIndex = 0;
let pageCount = 1;
let sourceFilename = null;
let workflowPhase = 'upload';
let maskSessionIds = [];
let correctionReviewIndex = -1;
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

    /*
     * Ordinary information, success and error messages clear any previous
     * blocking waiting pop-over. waitingStatus() calls status() first and
     * then opens the pop-over again, so genuine waits remain visible.
     */
    if (!element.querySelector('.loader')) {
        hideWaiting();
    }
}


function showWaiting(title, message) {
    const popover = $('waiting-popover');

    if (!popover) {
        return;
    }

    const titleElement = $('waiting-popover-title');
    const messageElement = $('waiting-popover-message');

    if (titleElement) {
        titleElement.textContent = title || 'Processing';
    }

    if (messageElement) {
        messageElement.textContent = message || 'Please wait…';
    }

    popover.hidden = false;
}


function hideWaiting() {
    const popover = $('waiting-popover');

    if (popover) {
        popover.hidden = true;
    }
}


function waitingStatus(message, title = 'Processing') {
    status(
        message + '<div class="loader"></div>',
        { html: true }
    );

    showWaiting(title, message);
}


function showStage(stageName) {
    workflowPhase = stageName;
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
    const scaledWidth =
        page.naturalWidth * zoom;

    const scaledHeight =
        page.naturalHeight * zoom;

    stage.style.transform =
        `scale(${zoom})`;

    stage.style.width =
        scaledWidth + 'px';

    stage.style.height =
        scaledHeight + 'px';

    const availableWidth =
        vp.clientWidth;

    const leftGutter = Math.max(
        0,
        (
            availableWidth -
            scaledWidth
        ) / 2
    );

    stage.style.marginLeft =
        leftGutter + 'px';

    stage.style.marginRight =
        leftGutter + 'px';
}


function fitWidth() {
    if (!page.naturalWidth) {
        return;
    }

    const targetWidth =
        vp.clientWidth * 0.90;

    zoom = Math.min(
        1,
        targetWidth /
        page.naturalWidth
    );

    applyZoom();

    vp.scrollTo(
        0,
        0
    );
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
   RESTART INCOMPLETE BATCHES
   ============================================================ */

const restartBatchesButton =
    $('restart-batches');

const incompleteBatchesList =
    $('incomplete-batches');


function orderedBatchPages(
    batch
) {
    const pages =
        Array.isArray(batch?.pages)
            ? batch.pages
            : [];

    return [...pages].sort(
        (left, right) =>
            Number(left.page_index) -
            Number(right.page_index)
    );
}


function formatBatchDate(
    value
) {
    if (!value) {
        return '';
    }

    const date =
        new Date(value);

    if (Number.isNaN(date.getTime())) {
        return '';
    }

    return date.toLocaleString(
        'en-GB',
        {
            dateStyle: 'medium',
            timeStyle: 'short'
        }
    );
}


function describeBatchProgress(
    batch
) {
    const pageTotal =
        Number(batch.page_count) || 0;

    switch (batch.progress_state) {
        case 'MASK_REVIEW_READY':
            return (
                `${batch.mask_authorised || 0} of ` +
                `${pageTotal} masks authorised`
            );

        case 'MASK_PREPARING':
            return (
                `${batch.yolo_complete || 0} of ` +
                `${pageTotal} masks prepared`
            );

        case 'CORRECTION_PENDING':
        case 'CORRECTION_RUNNING':
            return (
                `${batch.correction_complete || 0} of ` +
                `${pageTotal} corrections complete`
            );

        case 'CORRECTION_REVIEW_READY':
            return (
                `${batch.approved || 0} of ` +
                `${pageTotal} corrected pages approved`
            );

        default:
            return (
                `${batch.approved || 0} of ` +
                `${pageTotal} pages approved`
            );
    }
}


function createIncompleteBatchRow(
    batch
) {
    const row =
        document.createElement(
            'article'
        );

    row.className =
        'batch-list-item';

    const details =
        document.createElement(
            'div'
        );

    details.className =
        'batch-list-item__details';

    const name =
        document.createElement(
            'strong'
        );

    name.textContent =
        batch.source_filename ||
        'Unnamed batch';

    const progress =
        document.createElement(
            'span'
        );

    progress.textContent =
        describeBatchProgress(
            batch
        );

    const updated =
        document.createElement(
            'small'
        );

    const updatedText =
        formatBatchDate(
            batch.updated_utc
        );

    updated.textContent =
        updatedText
            ? `Last updated ${updatedText}`
            : '';

    details.append(
        name,
        progress
    );

    if (updated.textContent) {
        details.appendChild(
            updated
        );
    }

    const resume =
        document.createElement(
            'button'
        );

    resume.type =
        'button';

    resume.className =
        'button';

    resume.textContent =
        'Resume batch';

    resume.addEventListener(
        'click',
        () => {
            resumeBatch(
                batch.batch_id,
                resume
            );
        }
    );

    row.append(
        details,
        resume
    );

    return row;
}


async function showIncompleteBatches() {
    if (
        !restartBatchesButton ||
        !incompleteBatchesList
    ) {
        return;
    }

    restartBatchesButton.disabled =
        true;

    incompleteBatchesList.hidden =
        false;

    waitingStatus(
        'Finding incomplete batches...',
        'Loading batches'
    );

    try {
        const response = await fetch(
            '/api/batches?active_only=true',
            {
                method: 'GET',
                cache: 'no-store'
            }
        );

        const data =
            await readResponse(
                response
            );

        if (!response.ok) {
            throw new Error(
                describeError(
                    data,
                    `HTTP ${response.status}`
                )
            );
        }

        const batches =
            Array.isArray(data.batches)
                ? data.batches
                : [];

        incompleteBatchesList
            .replaceChildren();

        if (!batches.length) {
            const empty =
                document.createElement(
                    'p'
                );

            empty.className =
                'batch-list__empty';

            empty.textContent =
                'There are no incomplete batches.';

            incompleteBatchesList
                .appendChild(
                    empty
                );

            status(
                'There are no incomplete batches.'
            );

            return;
        }

        incompleteBatchesList
            .append(
                ...batches.map(
                    createIncompleteBatchRow
                )
            );

        status(
            `${batches.length} incomplete ` +
            `batch${batches.length === 1 ? '' : 'es'} available.`
        );

    } catch (error) {
        const message =
            document.createElement(
                'p'
            );

        message.className =
            'batch-list__error';

        message.textContent =
            'Could not retrieve incomplete batches: ' +
            error.message;

        incompleteBatchesList
            .replaceChildren(
                message
            );

        status(
            message.textContent
        );

    } finally {
        restartBatchesButton.disabled =
            false;
    }
}

/* Determine the resume point */

function determineBatchResumePoint(
    batch
) {
    const pages =
        orderedBatchPages(
            batch
        );

    if (!pages.length) {
        throw new Error(
            'The batch contains no page records.'
        );
    }

    const failed =
        pages.find(
            item =>
                item.yolo_status === 'FAILED' ||
                item.correction_status === 'FAILED'
        );

    if (failed) {
        const pageNumber =
            Number(failed.page_index) + 1;

        throw new Error(
            `Page ${pageNumber} failed during ` +
            `${failed.last_error_stage || 'processing'}: ` +
            `${failed.last_error_message || 'No error detail was recorded.'}`
        );
    }

    /*
     * First resume any mask that is already available
     * for human review.
     */
    const maskReady =
        pages.find(
            item =>
                item.mask_review_status === 'READY' ||
                item.mask_review_status === 'IN_PROGRESS'
        );

    if (maskReady) {
        return {
            phase: 'mask-review',
            page: maskReady
        };
    }

    /*
     * If mask preparation has not finished, restore the
     * review screen and poll for the next available mask.
     */
    const maskPreparing =
        pages.find(
            item =>
                item.yolo_status === 'PENDING' ||
                item.yolo_status === 'RUNNING'
        );

    if (maskPreparing) {
        return {
            phase: 'mask-preparing',
            page: maskPreparing
        };
    }

    /*
     * All masks may be authorised while one or more
     * background corrections are still queued/running.
     */
    const correctionProcessing =
        pages.find(
            item =>
                item.mask_review_status === 'AUTHORISED' &&
                (
                    item.correction_status === 'PENDING' ||
                    item.correction_status === 'RUNNING'
                )
        );

    if (correctionProcessing) {
        return {
            phase: 'correction-processing',
            page: correctionProcessing
        };
    }

    /*
     * Resume the first corrected page awaiting a
     * human decision.
     */
    const correctionReady =
        pages.find(
            item =>
                item.correction_status === 'SUCCEEDED' &&
                item.correction_review_status === 'READY'
        );

    if (correctionReady) {
        return {
            phase: 'correction-review',
            page: correctionReady
        };
    }

    /*
     * A batch returned as active should ordinarily have
     * one of the states above. Anything else is treated
     * as inconsistent rather than guessed.
     */
    throw new Error(
        'The batch is active, but no resumable page state was found.'
    );
}

/* Resume the selected batch */

async function resumeBatch(
    selectedBatchId,
    button
) {
    if (!selectedBatchId) {
        status(
            'The selected batch has no batch ID.'
        );

        return;
    }

    button.disabled =
        true;

    cancelCorrectionPolling();

    waitingStatus(
        'Restoring the selected batch...',
        'Restarting batch'
    );

    try {
        const response = await fetch(
            `/api/batch/${
                encodeURIComponent(
                    selectedBatchId
                )
            }`,
            {
                method: 'GET',
                cache: 'no-store'
            }
        );

        const batch =
            await readResponse(
                response
            );

        if (!response.ok) {
            throw new Error(
                describeError(
                    batch,
                    `HTTP ${response.status}`
                )
            );
        }

        const pages =
            orderedBatchPages(
                batch
            );

        batchId =
            batch.batch_id;

        sourceFilename =
            batch.source_filename || null;

        pageCount =
            Number(batch.page_count) ||
            pages.length;

        maskSessionIds =
            pages
                .filter(
                    item =>
                        item.mask_review_status ===
                        'AUTHORISED'
                )
                .map(
                    item =>
                        item.page_id
                )
                .filter(Boolean);

        const resumePoint =
            determineBatchResumePoint(
                batch
            );

        /*
         * A restored server-side batch does not repopulate
         * the local browser file input.
         */
        $('file').value = '';

        const fileName =
            $('file-name');

        if (fileName) {
            fileName.textContent =
                batch.source_filename ||
                'Restored incomplete batch';
        }

        await openBatchResumePoint(
            batch,
            resumePoint
        );

    } catch (error) {
        status(
            'Batch restart failed: ' +
            error.message
        );

    } finally {
        button.disabled =
            false;
    }
}

/* Open the correct workflow stage */

async function openBatchResumePoint(
    batch,
    resumePoint
) {
    const pages =
        orderedBatchPages(
            batch
        );

    const selectedPage =
        resumePoint.page;

    pageIndex =
        Number(
            selectedPage.page_index
        );

    sid =
        selectedPage.page_id;

    switch (resumePoint.phase) {
        case 'mask-review':
            loadSessionPage({
                page_id:
                    selectedPage.page_id,

                page_index:
                    selectedPage.page_index,

                image_url:
                    `/api/session/${selectedPage.page_id}/image`,

                overlay_url:
                    `/api/session/${selectedPage.page_id}/overlay`
            });

            return;

        case 'mask-preparing':
            showStage(
                'review'
            );

            waitingStatus(
                `Preparing mask ${pageIndex + 1} ` +
                `of ${pageCount}...`,
                'Preparing mask'
            );

            /*
             * Reuse the existing batch polling logic.
             * after_index must be one less than the page
             * being awaited.
             */
            pageIndex =
                Math.max(
                    -1,
                    pageIndex - 1
                );

            await loadNextMaskAutomatically();

            return;

        case 'correction-processing':
            /*
             * Restore all page IDs in batch order because
             * correction review navigation relies on this.
             */
            maskSessionIds =
                pages
                    .map(
                        item =>
                            item.page_id
                    )
                    .filter(Boolean);

            correctionReviewIndex =
                pages.findIndex(
                    item =>
                        item.page_id ===
                        selectedPage.page_id
                );

            await loadCorrectionAt(
                correctionReviewIndex
            );

            return;

        case 'correction-review':
            maskSessionIds =
                pages
                    .map(
                        item =>
                            item.page_id
                    )
                    .filter(Boolean);

            correctionReviewIndex =
                pages.findIndex(
                    item =>
                        item.page_id ===
                        selectedPage.page_id
                );

            await loadCorrectionAt(
                correctionReviewIndex
            );

            return;

        default:
            throw new Error(
                `Unsupported resume phase: ${
                    resumePoint.phase
                }`
            );
    }
}

/* Attach the button */

if (restartBatchesButton) {
    restartBatchesButton.addEventListener(
        'click',
        showIncompleteBatches
    );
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

    waitingStatus(
        'Running annotation detector...',
        'Preparing mask'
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
        maskSessionIds = [sid];
        correctionReviewIndex = -1;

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

            fitWidth();
        };

        page.src = cacheBust(data.image_url);
        mask.src = cacheBust(data.overlay_url);

        markCompleted($('generate'));
        showStage('review');

        status(
            pageCount > 1
                ? `Mask review 1 of ${pageCount}. Review with ADD / ERASE.`
                : 'Review the cleanup mask with ADD / ERASE.'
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


$('fit').onclick = fitWidth;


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
                !data.corrected_url
            ) {
                throw new Error(
                    'Correction completed, but the server ' +
                    'returned incomplete result URLs.'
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

        waitingStatus(
            correctionStatus === 'RUNNING'
                ? 'Running cleanup'
                : 'Correction is queued.',
            correctionStatus === 'RUNNING'
                ? 'Running cleanup'
                : 'Correction is queued.'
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
    hideWaiting();
    markCompleted($('authorise'));
    showStage('whole');
    $('original').src = cacheBust(data.original_url);
    $('corrected').src = cacheBust(data.corrected_url);
    document.querySelectorAll('[data-decision]').forEach(clearActionState);
    ensureNextPageButton().hidden = true;
    status(
        pageCount > 1
            ? `Cleanup review ${correctionReviewIndex + 1} of ${pageCount}.`
            : 'Cleanup complete. Review the corrected page.'
    );
    $('whole').scrollIntoView({ behavior: 'smooth' });
}

async function correctionStatusFor(sessionId, options = {}) {
    return await waitForCorrection(
        `/api/session/${sessionId}/status`,
        options
    );
}

async function loadCorrectionAt(index) {
    if (index < 0 || index >= maskSessionIds.length) {
        throw new Error('No correction page is available at that position.');
    }
    cancelCorrectionPolling();
    correctionReviewIndex = index;
    sid = maskSessionIds[index];
    $('note').value = '';
    correctionPollController = new AbortController();
    waitingStatus(
        `Preparing cleanup review ${index + 1} of ${pageCount}...`,
        'Preparing corrected page'
    );
    try {
        const completed = await correctionStatusFor(sid, {
            signal: correctionPollController.signal
        });
        showCorrectionResult(completed);
    } finally {
        correctionPollController = null;
    }
}

async function beginCorrectionReview() {
    if (!maskSessionIds.length) {
        throw new Error('The batch contains no reviewed masks.');
    }
    waitingStatus(
        'All masks are authorised. Preparing the first cleanup review...',
        'Preparing corrected page'
    );
    await loadCorrectionAt(0);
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
    document.querySelectorAll('[data-decision]').forEach(clearActionState);
    $('authorise').disabled = true;
    waitingStatus(
        pageCount > 1
            ? `Authorising mask ${pageIndex + 1} of ${pageCount} and queueing cleanup...`
            : 'Authorising mask and queueing cleanup...',
        'Authorising mask'
    );
    try {
        const response = await fetch(
            `/api/session/${sid}/authorise-mask`,
            { method: 'POST' }
        );
        const queued = await readResponse(response);
        if (!response.ok) {
            status(
                'Correction authorisation failed: ' +
                describeError(queued, `HTTP ${response.status}`)
            );
            return;
        }
        markCompleted($('authorise'));
        const hasNextMask = await loadNextMaskAutomatically();
        if (!hasNextMask) {
            await beginCorrectionReview();
        }
    } catch (error) {
        if (error.name !== 'AbortError') {
            status('Mask authorisation failed: ' + error.message);
        }
    } finally {
        $('authorise').disabled = false;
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

                waitingStatus(
                    `Saving whole-page decision: ${decision}...`,
                    'Saving decision'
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

                        if ($('download')) $('download').classList.remove('completed');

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
                            waitingStatus(
                                'Approved. Evidence saved. Downloading CLEAN PDF...',
                                'Downloading CLEAN PDF'
                            );
                            await downloadCleanPdf(data.pdf_url, data.pdf_filename);
                            status(`Approved. Evidence saved and ${data.pdf_filename} downloaded.`);
                        } else {
                            status(`Approved. Evidence saved. ${data.approved_page_count || 1} of ${data.page_count || pageCount} pages approved.`);
                        }
                        const nextButton = ensureNextPageButton();
                        nextButton.textContent = data.batch_complete ? 'Next batch' : 'Next page';
                        nextButton.hidden = false;
                        if (data.batch_complete) nextButton.onclick = resetForNextUpload;
                        else nextButton.onclick = loadNextCorrection;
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
    button.onclick = loadNextCorrection;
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
    hideWaiting();
    sid = data.page_id || data.session_id;
    pageIndex = Number(data.page_index ?? pageIndex);
    if (!maskSessionIds.includes(sid)) {
        maskSessionIds.push(sid);
    }
    clearActionState($('authorise'));
    document.querySelectorAll('[data-decision]').forEach(clearActionState);
    page.onload = () => {
        cv.width = page.naturalWidth;
        cv.height = page.naturalHeight;
        cv.style.width = page.naturalWidth + 'px';
        cv.style.height = page.naturalHeight + 'px';
        fitWidth();
    };
    page.src = cacheBust(data.image_url || `/api/session/${sid}/image`);
    mask.src = cacheBust(data.overlay_url || `/api/session/${sid}/overlay?rev=0`);
    showStage('review');
    status(`Mask review ${pageIndex + 1} of ${pageCount}.`);
    $('review').scrollIntoView({ behavior: 'smooth' });
}

async function loadNextMaskAutomatically() {
    if (!batchId) {
        throw new Error(
            'The current page is not attached to a batch.'
        );
    }

    waitingStatus(
        `Mask ${pageIndex + 1} of ${pageCount} authorised. ` +
        'Preparing the next mask...',
        'Preparing next mask'
    );

    while (true) {
        const nextResponse = await fetch(
            `/api/batch/${batchId}/next-mask` +
            `?after_index=${pageIndex}`,
            {
                method: 'GET',
                cache: 'no-store'
            }
        );

        const nextData = await readResponse(
            nextResponse
        );

        if (!nextResponse.ok) {
            throw new Error(
                'Next mask request failed: ' +
                describeError(
                    nextData,
                    `HTTP ${nextResponse.status}`
                )
            );
        }

        if (nextData.page) {
            loadSessionPage(
                nextData.page
            );
            return true;
        }

        const batchResponse = await fetch(
            `/api/batch/${batchId}`,
            {
                method: 'GET',
                cache: 'no-store'
            }
        );

        const batch = await readResponse(
            batchResponse
        );

        if (!batchResponse.ok) {
            throw new Error(
                'Batch status request failed: ' +
                describeError(
                    batch,
                    `HTTP ${batchResponse.status}`
                )
            );
        }

        const pages = Array.isArray(batch.pages)
            ? batch.pages
            : [];

        if (!pages.length) {
            throw new Error(
                'Batch status contains no page records.'
            );
        }

        pageCount = Number(
            batch.page_count || pages.length
        );

        const orderedPages = [...pages].sort(
            (left, right) =>
                Number(left.page_index) -
                Number(right.page_index)
        );

        maskSessionIds = orderedPages
            .filter(
                item =>
                    item.mask_review_status ===
                    'AUTHORISED'
            )
            .map(
                item =>
                    item.page_id ||
                    item.session_id
            )
            .filter(Boolean);

        const allMasksAuthorised =
            orderedPages.every(
                item =>
                    item.mask_review_status ===
                    'AUTHORISED'
            );

        if (allMasksAuthorised) {
            maskSessionIds = orderedPages
                .map(
                    item =>
                        item.page_id ||
                        item.session_id
                )
                .filter(Boolean);

            return false;
        }

        const failedPage = orderedPages.find(
            item =>
                item.yolo_status === 'FAILED'
        );

        if (failedPage) {
            throw new Error(
                `Mask preparation failed for page ` +
                `${Number(failedPage.page_index) + 1}: ` +
                (
                    failedPage.last_error_message ||
                    'YOLO preparation failed.'
                )
            );
        }

        const remaining = orderedPages.filter(
            item =>
                item.mask_review_status !==
                'AUTHORISED'
        ).length;

        waitingStatus(
            `Mask ${pageIndex + 1} of ${pageCount} authorised. ` +
            `${remaining} mask` +
            `${remaining === 1 ? '' : 's'} remaining. ` +
            'Preparing the next page...',
            'Preparing next mask'
        );

        await sleep(400);
    }
}

async function loadNextCorrection() {
    const nextIndex = correctionReviewIndex + 1;
    if (nextIndex >= maskSessionIds.length) {
        status('All corrected pages have been reviewed.');
        return;
    }
    ensureNextPageButton().hidden = true;
    await loadCorrectionAt(nextIndex);
}

function resetForNextUpload() {
    hideWaiting();
    cancelCorrectionPolling();

    sid = null;
    batchId = null;
    pageIndex = 0;
    pageCount = 1;
    sourceFilename = null;
    workflowPhase = 'upload';
    maskSessionIds = [];
    correctionReviewIndex = -1;

    /*
     * Clear both the real file input and the
     * filename presented by the custom uploader.
     */
    $('file').value = '';

    const fileName =
        $('file-name');

    if (fileName) {
        fileName.textContent =
            'PDF, PNG, JPG, TIFF or other supported image';
    }

    page.removeAttribute(
        'src'
    );

    mask.removeAttribute(
        'src'
    );

    $('original').removeAttribute(
        'src'
    );

    $('corrected').removeAttribute(
        'src'
    );

    $('note').value = '';

    ensureNextPageButton().hidden =
        true;

    document
        .querySelectorAll('[data-decision]')
        .forEach(clearActionState);

    clearActionState(
        $('authorise')
    );

    /*
     * Generate belongs to the previous batch too.
     */
    clearActionState(
        $('generate')
    );

    setMode(
        'pan'
    );

    showStage(
        'upload'
    );

    status(
        'Select the next file or batch.'
    );
}

/* ============================================================
   FULL-SIZE PAGE INSPECTION
   ============================================================ */

const imageLightbox =
    $('image-lightbox');

const imageLightboxImage =
    $('image-lightbox-image');

const imageLightboxClose =
    $('image-lightbox-close');

let imageLightboxNative =
    false;


function setImageLightboxMode(
    native
) {
    if (
        !imageLightbox ||
        !imageLightboxImage
    ) {
        return;
    }

    imageLightboxNative =
        Boolean(native);

    imageLightbox.classList.toggle(
        'image-lightbox--native',
        imageLightboxNative
    );

    imageLightboxImage.title =
        imageLightboxNative
            ? 'Click to fit image to screen'
            : 'Click to inspect at native 100%';

    imageLightboxImage.setAttribute(
        'aria-label',
        imageLightboxNative
            ? 'Full-size page at native resolution. Click to fit to screen.'
            : 'Page fitted to screen. Click to inspect at native resolution.'
    );
}


function openImageLightbox(
    sourceImage
) {
    if (
        !imageLightbox ||
        !imageLightboxImage ||
        !sourceImage ||
        !sourceImage.src
    ) {
        return;
    }

    imageLightboxImage.src =
        sourceImage.src;

    imageLightboxImage.alt =
        sourceImage.alt ||
        'Page inspection';

    /*
     * Always open fitted to the available screen.
     */
    setImageLightboxMode(
        false
    );

    imageLightbox.hidden =
        false;

    document.body.classList.add(
        'lightbox-open'
    );

    /*
     * Always start at the top of the fitted page.
     */
    imageLightbox.scrollTo(
        0,
        0
    );

    if (imageLightboxClose) {
        imageLightboxClose.focus();
    }
}


function closeImageLightbox() {
    if (
        !imageLightbox ||
        !imageLightboxImage
    ) {
        return;
    }

    imageLightbox.hidden =
        true;

    imageLightboxImage.removeAttribute(
        'src'
    );

    setImageLightboxMode(
        false
    );

    document.body.classList.remove(
        'lightbox-open'
    );
}


function toggleImageLightboxSize(
    event
) {
    event.stopPropagation();

    const becomingNative =
        !imageLightboxNative;

    setImageLightboxMode(
        becomingNative
    );

    /*
     * Native mode starts at the top-left because the browser
     * is now showing the actual pixels and the page may be
     * larger than the viewport.
     *
     * Returning to fitted mode restores the whole page.
     */
    imageLightbox.scrollTo({
        top: 0,
        left: 0,
        behavior: becomingNative
            ? 'auto'
            : 'smooth'
    });
}


/*
 * Open either Step 3 comparison image.
 */
[
    $('original'),
    $('corrected')
]
    .filter(Boolean)
    .forEach(
        image => {
            image.tabIndex = 0;

            image.setAttribute(
                'role',
                'button'
            );

            image.addEventListener(
                'click',
                () => {
                    openImageLightbox(
                        image
                    );
                }
            );

            image.addEventListener(
                'keydown',
                event => {
                    if (
                        event.key === 'Enter' ||
                        event.key === ' '
                    ) {
                        event.preventDefault();

                        openImageLightbox(
                            image
                        );
                    }
                }
            );
        }
    );


/*
 * Clicking the enlarged page toggles:
 *
 *     fit-to-screen
 *          ↕
 *     native 100%
 */
if (imageLightboxImage) {
    imageLightboxImage.tabIndex = 0;

    imageLightboxImage.setAttribute(
        'role',
        'button'
    );

    imageLightboxImage.addEventListener(
        'click',
        toggleImageLightboxSize
    );

    imageLightboxImage.addEventListener(
        'keydown',
        event => {
            if (
                event.key === 'Enter' ||
                event.key === ' '
            ) {
                event.preventDefault();

                toggleImageLightboxSize(
                    event
                );
            }
        }
    );
}


/*
 * Explicit close button.
 */
if (imageLightboxClose) {
    imageLightboxClose.addEventListener(
        'click',
        closeImageLightbox
    );
}


/*
 * Clicking the dark backdrop closes the lightbox.
 * Clicking the page itself does not.
 */
if (imageLightbox) {
    imageLightbox.addEventListener(
        'click',
        event => {
            if (
                event.target ===
                imageLightbox
            ) {
                closeImageLightbox();
            }
        }
    );
}


/*
 * Escape always closes the lightbox.
 */
document.addEventListener(
    'keydown',
    event => {
        if (
            event.key === 'Escape' &&
            imageLightbox &&
            !imageLightbox.hidden
        ) {
            closeImageLightbox();
        }
    }
);

/* ============================================================
   INITIAL UI STATE
   ============================================================ */

setMode('pan');
hideWaiting();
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
        const nextButton = document.getElementById('next-page');

        let active = 0;

        if (review && !review.hidden) {
            active = 1;
        }

        if (whole && !whole.hidden) {
            active = 2;
        }

        if (workflowPhase === 'whole') {
            active = 2;
        }
        if (nextButton && !nextButton.hidden && nextButton.textContent === 'Next batch') {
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
