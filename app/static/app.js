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
let maskPollController = null;
let correctionPollController = null;

const page = $('page');
const mask = $('mask');
const cv = $('draw');
const ctx = cv.getContext('2d');
const stage = $('stage');
const vp = $('viewport');

function status(message, options = {}) {
    const element = $('status');
    if (options.html === true) element.innerHTML = message;
    else element.textContent = message;
    if (!element.querySelector('.loader')) hideWaiting();
}

function showWaiting(title, message) {
    const popover = $('waiting-popover');
    if (!popover) return;
    const titleElement = $('waiting-popover-title');
    const messageElement = $('waiting-popover-message');
    if (titleElement) titleElement.textContent = title || 'Processing';
    if (messageElement) messageElement.textContent = message || 'Please wait…';
    popover.hidden = false;
}

function hideWaiting() {
    const popover = $('waiting-popover');
    if (popover) popover.hidden = true;
}

function waitingStatus(message, title = 'Processing') {
    status(message + '<div class="loader"></div>', { html: true });
    showWaiting(title, message);
}

function sleep(milliseconds, signal) {
    return new Promise((resolve, reject) => {
        const timer = setTimeout(resolve, milliseconds);
        if (!signal) return;
        if (signal.aborted) {
            clearTimeout(timer);
            reject(new DOMException('Polling was cancelled.', 'AbortError'));
            return;
        }
        signal.addEventListener('abort', () => {
            clearTimeout(timer);
            reject(new DOMException('Polling was cancelled.', 'AbortError'));
        }, { once: true });
    });
}

function cancelMaskPolling() {
    if (maskPollController) {
        maskPollController.abort();
        maskPollController = null;
    }
}

function cancelCorrectionPolling() {
    if (correctionPollController) {
        correctionPollController.abort();
        correctionPollController = null;
    }
}

function cancelWorkflowPolling() {
    cancelMaskPolling();
    cancelCorrectionPolling();
}


function returnToUploadForLater() {
    hideWaiting();
    cancelWorkflowPolling();

    sid = null;
    batchId = null;
    pageIndex = 0;
    pageCount = 1;
    sourceFilename = null;
    maskSessionIds = [];
    correctionReviewIndex = -1;

    page.removeAttribute('src');
    mask.removeAttribute('src');
    $('original').removeAttribute('src');
    $('corrected').removeAttribute('src');
    ctx.clearRect(0, 0, cv.width, cv.height);

    showStage('upload');
    status('Batch left for later. Resume it from “Browse incomplete batches”.');
    window.scrollTo({ top: 0, behavior: 'smooth' });
}

const backToStart = $('back-to-start');
if (backToStart) {
    backToStart.onclick = returnToUploadForLater;
}

const waitingDismiss = $('waiting-popover-dismiss');
if (waitingDismiss) {
    waitingDismiss.onclick = returnToUploadForLater;
}

function showStage(stageName) {
    workflowPhase = stageName;
    $('upload').hidden = stageName !== 'upload';
    $('review').hidden = stageName !== 'review';
    $('whole').hidden = stageName !== 'whole';
    const actions = $('workflow-actions');
    if (actions) actions.hidden = stageName === 'upload';
}

function clearActionState(element) {
    if (element) element.classList.remove('completed', 'warning', 'failed');
}

function markCompleted(element) {
    if (!element) return;
    clearActionState(element);
    element.classList.add('completed');
}

function markDecision(button, decision) {
    document.querySelectorAll('[data-decision]').forEach(clearActionState);
    if (decision === 'approved') button.classList.add('completed');
    else if (decision === 'return_to_mask') button.classList.add('warning');
    else if (decision === 'flag_failure') button.classList.add('failed');
}

function setMode(newMode) {
    mode = newMode;
    document.querySelectorAll('[data-mode]').forEach(button => {
        button.classList.toggle('active', button.dataset.mode === newMode);
    });
}

function applyZoom() {
    const scaledWidth = page.naturalWidth * zoom;
    const scaledHeight = page.naturalHeight * zoom;
    stage.style.transform = `scale(${zoom})`;
    stage.style.width = scaledWidth + 'px';
    stage.style.height = scaledHeight + 'px';
    const leftGutter = Math.max(0, (vp.clientWidth - scaledWidth) / 2);
    stage.style.marginLeft = leftGutter + 'px';
    stage.style.marginRight = leftGutter + 'px';
}

function fitWidth() {
    if (!page.naturalWidth) return;
    zoom = Math.min(1, vp.clientWidth * 0.90 / page.naturalWidth);
    applyZoom();
    vp.scrollTo(0, 0);
}

function describeError(data, fallback) {
    if (!data) return fallback;
    if (typeof data === 'string') return data;
    if (typeof data.detail === 'string') return data.detail;
    if (data.detail !== undefined) {
        if (data.detail && typeof data.detail.message === 'string') {
            const batchSuffix = data.detail.batch_id
                ? ` Batch: ${data.detail.batch_id}.`
                : '';
            return data.detail.message + batchSuffix;
        }
        try { return JSON.stringify(data.detail); }
        catch { return String(data.detail); }
    }
    if (data.message) return String(data.message);
    try { return JSON.stringify(data); }
    catch { return fallback; }
}

async function readResponse(response) {
    const contentType = response.headers.get('content-type') || '';
    if (contentType.includes('application/json')) return await response.json();
    const text = await response.text();
    if (!text) return {};
    try { return JSON.parse(text); }
    catch { return { detail: text }; }
}

function cacheBust(url) {
    if (!url) return url;
    return url + (url.includes('?') ? '&' : '?') + 't=' + Date.now();
}

/* ============================================================
   RESTART / DELETE INCOMPLETE BATCHES
   ============================================================ */

const restartBatchesButton = $('restart-batches');
const incompleteBatchesList = $('incomplete-batches');

function orderedBatchPages(batch) {
    const pages = Array.isArray(batch?.pages) ? batch.pages : [];
    return [...pages].sort((left, right) =>
        Number(left.page_index) - Number(right.page_index)
    );
}

function formatBatchDate(value) {
    if (!value) return '';
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return '';
    return date.toLocaleString('en-GB', {
        dateStyle: 'medium',
        timeStyle: 'short'
    });
}

function describeBatchProgress(batch) {
    return {
        masksDrafted: Number(batch.yolo_complete) || 0,
        masksAuthorised: Number(batch.mask_authorised) || 0,
        cleanPagesPrepared: Number(batch.correction_complete) || 0,
        cleanPagesApproved: Number(batch.approved) || 0,
        pageTotal: Number(batch.page_count) || 0
    };
}

function createIncompleteBatchRow(batch) {
    const row = document.createElement('article');
    row.className = 'batch-list-item';

    const details = document.createElement('div');
    details.className = 'batch-list-item__details';

    const name = document.createElement('strong');
    name.textContent = batch.source_filename || 'Unnamed batch';

    const progress = describeBatchProgress(batch);
    const progressList = document.createElement('div');
    progressList.className = 'batch-progress';

    const maskDraftProgress = document.createElement('span');
    maskDraftProgress.textContent = `${progress.masksDrafted} of ${progress.pageTotal} masks prepared`;

    const maskReviewProgress = document.createElement('span');
    maskReviewProgress.textContent = `${progress.masksAuthorised} of ${progress.pageTotal} masks authorised`;

    const cleanPreparedProgress = document.createElement('span');
    cleanPreparedProgress.textContent = `${progress.cleanPagesPrepared} of ${progress.pageTotal} clean pages prepared`;

    const cleanApprovedProgress = document.createElement('span');
    cleanApprovedProgress.textContent = `${progress.cleanPagesApproved} of ${progress.pageTotal} clean pages approved`;

    progressList.append(
        maskDraftProgress,
        maskReviewProgress,
        cleanPreparedProgress,
        cleanApprovedProgress
    );

    maskDraftProgress.classList.toggle(
        'is-complete',
        progress.pageTotal > 0 && progress.masksDrafted === progress.pageTotal
    );
    maskReviewProgress.classList.toggle(
        'is-complete',
        progress.pageTotal > 0 && progress.masksAuthorised === progress.pageTotal
    );
    cleanPreparedProgress.classList.toggle(
        'is-complete',
        progress.pageTotal > 0 && progress.cleanPagesPrepared === progress.pageTotal
    );
    cleanApprovedProgress.classList.toggle(
        'is-complete',
        progress.pageTotal > 0 && progress.cleanPagesApproved === progress.pageTotal
    );

    const updated = document.createElement('small');
    const updatedText = formatBatchDate(batch.updated_utc);
    updated.textContent = updatedText ? `Last updated ${updatedText}` : '';

    details.append(name, progressList);
    if (updated.textContent) details.appendChild(updated);

    const actions = document.createElement('div');
    actions.className = 'batch-list-item__actions';

    const resume = document.createElement('button');
    resume.type = 'button';
    resume.className = 'button';
    resume.textContent = 'Resume batch';
    resume.addEventListener('click', () => resumeBatch(batch.batch_id, resume));

    const deleteButton = document.createElement('button');
    deleteButton.type = 'button';
    deleteButton.className = 'button batch-delete-button';
    deleteButton.textContent = 'Delete';
    deleteButton.addEventListener('click', () => openDeleteBatchDialog(batch, row));

    actions.append(resume, deleteButton);
    row.append(details, actions);
    return row;
}

async function showIncompleteBatches() {
    if (!restartBatchesButton || !incompleteBatchesList) return;
    restartBatchesButton.disabled = true;
    incompleteBatchesList.hidden = false;
    waitingStatus('Finding incomplete batches...', 'Loading batches');

    try {
        const response = await fetch('/api/batches?active_only=true', {
            method: 'GET',
            cache: 'no-store'
        });
        const data = await readResponse(response);
        if (!response.ok) throw new Error(describeError(data, `HTTP ${response.status}`));

        const batches = Array.isArray(data.batches) ? data.batches : [];
        incompleteBatchesList.replaceChildren();

        if (!batches.length) {
            const empty = document.createElement('p');
            empty.className = 'batch-list__empty';
            empty.textContent = 'There are no incomplete batches.';
            incompleteBatchesList.appendChild(empty);
            status('There are no incomplete batches.');
            return;
        }

        incompleteBatchesList.append(...batches.map(createIncompleteBatchRow));
        status(`${batches.length} incomplete batch${batches.length === 1 ? '' : 'es'} available.`);
    } catch (error) {
        const message = document.createElement('p');
        message.className = 'batch-list__error';
        message.textContent = 'Could not retrieve incomplete batches: ' + error.message;
        incompleteBatchesList.replaceChildren(message);
        status(message.textContent);
    } finally {
        restartBatchesButton.disabled = false;
    }
}

const recentCleanFiles = $('recent-clean-files');
const refreshRecentCleanButton = $('refresh-recent-clean');

async function loadRecentCleanFiles() {
    if (!recentCleanFiles) return;

    if (refreshRecentCleanButton) {
        refreshRecentCleanButton.disabled = true;
    }

    try {
        const response = await fetch('/api/batches/recent-clean?limit=10', {
            method: 'GET',
            cache: 'no-store'
        });
        const data = await readResponse(response);

        if (!response.ok) {
            throw new Error(describeError(data, `HTTP ${response.status}`));
        }

        const files = Array.isArray(data.files) ? data.files : [];
        recentCleanFiles.replaceChildren();

        if (!files.length) {
            const empty = document.createElement('p');
            empty.className = 'recent-clean-empty';
            empty.textContent = 'No recent CLEAN PDFs are available.';
            recentCleanFiles.appendChild(empty);
            return;
        }

        for (const file of files) {
            const row = document.createElement('div');
            row.className = 'recent-clean-item';

            const details = document.createElement('div');
            details.className = 'recent-clean-item__details';

            const name = document.createElement('strong');
            name.textContent = file.filename || 'CLEAN PDF';

            const meta = document.createElement('small');
            const date = file.created_utc
                ? new Date(file.created_utc).toLocaleString()
                : '';
            const pages = Number(file.page_count) || 0;
            meta.textContent = [
                date,
                pages ? `${pages} page${pages === 1 ? '' : 's'}` : ''
            ].filter(Boolean).join(' · ');

            const link = document.createElement('a');
            link.className = 'button button--primary';
            link.href = file.download_url;
            link.textContent = 'Download again';

            details.append(name, meta);
            row.append(details, link);
            recentCleanFiles.appendChild(row);
        }
    } catch (error) {
        recentCleanFiles.replaceChildren();

        const message = document.createElement('p');
        message.className = 'recent-clean-error';
        message.textContent =
            'Could not load recent CLEAN PDFs: ' + error.message;
        recentCleanFiles.appendChild(message);
    } finally {
        if (refreshRecentCleanButton) {
            refreshRecentCleanButton.disabled = false;
        }
    }
}

if (refreshRecentCleanButton) {
    refreshRecentCleanButton.addEventListener('click', loadRecentCleanFiles);
}

const recentCleanFiles = $('recent-clean-files');
const refreshRecentCleanButton = $('refresh-recent-clean');

async function loadRecentCleanFiles() {
    if (!recentCleanFiles) return;

    if (refreshRecentCleanButton) {
        refreshRecentCleanButton.disabled = true;
    }

    try {
        const response = await fetch('/api/batches/recent-clean?limit=10', {
            method: 'GET',
            cache: 'no-store'
        });
        const data = await readResponse(response);

        if (!response.ok) {
            throw new Error(
                describeError(data, `HTTP ${response.status}`)
            );
        }

        const files = Array.isArray(data.files) ? data.files : [];
        recentCleanFiles.replaceChildren();

        if (!files.length) {
            const empty = document.createElement('p');
            empty.className = 'recent-clean-empty';
            empty.textContent = 'No recent CLEAN PDFs are available.';
            recentCleanFiles.appendChild(empty);
            return;
        }

        for (const file of files) {
            const row = document.createElement('div');
            row.className = 'recent-clean-item';

            const details = document.createElement('div');
            details.className = 'recent-clean-item__details';

            const name = document.createElement('strong');
            name.textContent = file.filename || 'CLEAN PDF';

            const meta = document.createElement('small');
            const date = file.created_utc
                ? new Date(file.created_utc).toLocaleString()
                : '';
            const pages = Number(file.page_count) || 0;
            meta.textContent = [
                date,
                pages ? `${pages} page${pages === 1 ? '' : 's'}` : ''
            ].filter(Boolean).join(' · ');

            const link = document.createElement('a');
            link.className = 'button button--primary';
            link.href = file.download_url;
            link.textContent = 'Download again';

            details.append(name, meta);
            row.append(details, link);
            recentCleanFiles.appendChild(row);
        }
    } catch (error) {
        recentCleanFiles.replaceChildren();

        const message = document.createElement('p');
        message.className = 'recent-clean-error';
        message.textContent =
            'Could not load recent CLEAN PDFs: ' + error.message;
        recentCleanFiles.appendChild(message);
    } finally {
        if (refreshRecentCleanButton) {
            refreshRecentCleanButton.disabled = false;
        }
    }
}

if (refreshRecentCleanButton) {
    refreshRecentCleanButton.addEventListener(
        'click',
        loadRecentCleanFiles
    );
}

const deleteBatchDialog = $('delete-batch-dialog');
const deleteBatchName = $('delete-batch-name');
const deleteBatchError = $('delete-batch-error');
const confirmDeleteBatchButton = $('confirm-delete-batch');
const cancelDeleteBatchButton = $('cancel-delete-batch');
let pendingBatchDeletion = null;

function openDeleteBatchDialog(batch, row) {
    if (!deleteBatchDialog || !confirmDeleteBatchButton || !cancelDeleteBatchButton) return;
    pendingBatchDeletion = { batch, row };
    if (deleteBatchName) deleteBatchName.textContent = batch.source_filename || 'Unnamed batch';
    if (deleteBatchError) {
        deleteBatchError.hidden = true;
        deleteBatchError.textContent = '';
    }
    confirmDeleteBatchButton.disabled = false;
    cancelDeleteBatchButton.disabled = false;
    deleteBatchDialog.showModal();
}

function closeDeleteBatchDialog() {
    if (deleteBatchDialog?.open) deleteBatchDialog.close();
    pendingBatchDeletion = null;
}

async function deleteSelectedBatch() {
    if (!pendingBatchDeletion || !confirmDeleteBatchButton || !cancelDeleteBatchButton) return;

    const { batch, row } = pendingBatchDeletion;
    confirmDeleteBatchButton.disabled = true;
    cancelDeleteBatchButton.disabled = true;

    if (deleteBatchError) {
        deleteBatchError.hidden = true;
        deleteBatchError.textContent = '';
    }
    if (deleteBatchDialog?.open) deleteBatchDialog.close();

    waitingStatus(`Deleting ${batch.source_filename || 'batch'}...`, 'Deleting incomplete batch');

    try {
        const response = await fetch(`/api/batch/${encodeURIComponent(batch.batch_id)}`, {
            method: 'DELETE',
            cache: 'no-store',
            headers: { Accept: 'application/json' }
        });
        const result = await readResponse(response);
        if (!response.ok) throw new Error(describeError(result, `HTTP ${response.status}`));

        pendingBatchDeletion = null;
        await showIncompleteBatches();

        const failures = Array.isArray(result.cleanup_failures) ? result.cleanup_failures : [];
        if (result.deletion_pending) {
            status(
                `Deletion requested for ${result.source_filename || batch.source_filename}. ` +
                'The running job will be discarded when it returns.'
            );
        } else {
            status(failures.length
                ? `Deleted batch: ${result.source_filename || batch.source_filename}. ${failures.length} runtime-session folder${failures.length === 1 ? '' : 's'} could not be removed.`
                : `Deleted incomplete batch: ${result.source_filename || batch.source_filename}.`
            );
        }
    } catch (error) {
        hideWaiting();
        pendingBatchDeletion = { batch, row };
        if (deleteBatchError) {
            deleteBatchError.textContent = 'Batch could not be deleted: ' + error.message;
            deleteBatchError.hidden = false;
        }
        confirmDeleteBatchButton.disabled = false;
        cancelDeleteBatchButton.disabled = false;
        if (deleteBatchDialog && !deleteBatchDialog.open) deleteBatchDialog.showModal();
        status('Batch could not be deleted: ' + error.message);
    }
}

if (confirmDeleteBatchButton) confirmDeleteBatchButton.addEventListener('click', deleteSelectedBatch);
if (cancelDeleteBatchButton) cancelDeleteBatchButton.addEventListener('click', closeDeleteBatchDialog);
if (deleteBatchDialog) {
    deleteBatchDialog.addEventListener('cancel', event => {
        event.preventDefault();
        closeDeleteBatchDialog();
    });
}

function determineBatchResumePoint(batch) {
    const pages = orderedBatchPages(batch);
    if (!pages.length) {
        throw new Error('The batch contains no page records.');
    }

    // Returning to mask review intentionally leaves correction_status=FAILED
    // while the mask is editable. Resume that mask before checking failures.
    const maskReady = pages.find(item =>
        item.yolo_status === 'SUCCEEDED' &&
        (
            item.mask_review_status === 'READY' ||
            item.mask_review_status === 'IN_PROGRESS'
        )
    );
    if (maskReady) {
        return { phase: 'mask-review', page: maskReady };
    }

    const failed = pages.find(item =>
        item.yolo_status === 'FAILED' ||
        item.correction_status === 'FAILED'
    );
    if (failed) {
        const pageNumber = Number(failed.page_index) + 1;
        throw new Error(
            `Page ${pageNumber} failed during ` +
            `${failed.last_error_stage || 'processing'}: ` +
            `${failed.last_error_message || 'No error detail was recorded.'}`
        );
    }

    const maskPreparing = pages.find(item =>
        item.yolo_status === 'PENDING' ||
        item.yolo_status === 'RUNNING'
    );
    if (maskPreparing) {
        return {
            phase: batch.auto_authorise_masks
                ? 'auto-authorising'
                : 'mask-preparing',
            page: maskPreparing
        };
    }

    const correctionReady = pages.find(item =>
        item.correction_status === 'SUCCEEDED' &&
        item.correction_review_status === 'READY'
    );
    if (correctionReady) {
        return { phase: 'correction-review', page: correctionReady };
    }

    const correctionProcessing = pages.find(item =>
        item.mask_review_status === 'AUTHORISED' &&
        (
            item.correction_status === 'PENDING' ||
            item.correction_status === 'RUNNING'
        )
    );
    if (correctionProcessing) {
        return { phase: 'correction-processing', page: correctionProcessing };
    }

    const allReviewed = pages.every(item =>
        item.correction_review_status === 'APPROVED' ||
        item.correction_review_status === 'REJECTED'
    );
    if (allReviewed) {
        
        return { phase: 'complete', page: pages[pages.length - 1] };
    }

    throw new Error('The batch is active, but no resumable page state was found.');
}

async function resumeBatch(selectedBatchId, button) {
    if (!selectedBatchId) {
        status('The selected batch has no batch ID.');
        return;
    }

    button.classList.add('processing');
    button.disabled = true;
    cancelWorkflowPolling();
    waitingStatus('Restoring the selected batch...', 'Restarting batch');

    try {
        const response = await fetch(`/api/batch/${encodeURIComponent(selectedBatchId)}`, {
            method: 'GET',
            cache: 'no-store'
        });
        const batch = await readResponse(response);
        if (!response.ok) throw new Error(describeError(batch, `HTTP ${response.status}`));

        const pages = orderedBatchPages(batch);
        batchId = batch.batch_id;
        sourceFilename = batch.source_filename || null;
        pageCount = Number(batch.page_count) || pages.length;
        maskSessionIds = pages.map(item => item.page_id).filter(Boolean);

        const resumePoint = determineBatchResumePoint(batch);
        $('file').value = '';
        const fileName = $('file-name');
        if (fileName) fileName.textContent = batch.source_filename || 'Restored incomplete batch';
        await openBatchResumePoint(batch, resumePoint);
    } catch (error) {
        status('Batch restart failed: ' + error.message);
    } finally {
        button.classList.remove('processing');
        button.disabled = false;
    }
}

async function openBatchResumePoint(batch, resumePoint) {
    const pages = orderedBatchPages(batch);
    const selectedPage = resumePoint.page;
    pageIndex = Number(selectedPage.page_index);
    sid = selectedPage.page_id;

    switch (resumePoint.phase) {
        case 'mask-review':
            loadSessionPage({
                ...selectedPage,
                image_url: `/api/session/${selectedPage.page_id}/image`,
                overlay_url: `/api/session/${selectedPage.page_id}/overlay`
            });
            return;

        case 'mask-preparing':
            showStage('review');
            waitingStatus(`Preparing mask ${pageIndex + 1} of ${pageCount}...`, 'Preparing mask');
            pageIndex = Number(selectedPage.page_index) - 1;
            await loadNextMaskAutomatically();
            return;

        case 'correction-processing':
        case 'correction-review':
            maskSessionIds = pages.map(item => item.page_id).filter(Boolean);
            correctionReviewIndex = pages.findIndex(item => item.page_id === selectedPage.page_id);
            if (correctionReviewIndex < 0) {
                throw new Error('Could not locate the resumed correction page.');
            }
            await loadCorrectionAt(correctionReviewIndex);
            return;

        case 'complete':
            resetForNextUpload();
            status('All corrected pages have been reviewed. Select the next file or batch.');
            return;

        case 'auto-authorising':
            await waitForAutoAuthorisedBatch(batch.batch_id);
            await beginCorrectionReview();
            return;

        default:
            throw new Error(`Unsupported resume phase: ${resumePoint.phase}`);
    }
}

if (restartBatchesButton) restartBatchesButton.addEventListener('click', showIncompleteBatches);

/* ============================================================
   SESSION CREATION / QUEUED YOLO
   ============================================================ */

async function waitForFirstMask(selectedBatchId, options = {}) {
    const pollMilliseconds = options.pollMilliseconds ?? 400;
    const maximumPolls = options.maximumPolls ?? 1200;
    const signal = options.signal;

    for (let attempt = 1; attempt <= maximumPolls; attempt += 1) {
        if (signal?.aborted) {
            throw new DOMException('Mask polling was cancelled.', 'AbortError');
        }

        const nextResponse = await fetch(
            `/api/batch/${encodeURIComponent(selectedBatchId)}/next-mask?after_index=-1`,
            { method: 'GET', cache: 'no-store', signal }
        );
        const nextData = await readResponse(nextResponse);
        if (!nextResponse.ok) {
            throw new Error(
                'First mask request failed: ' +
                describeError(nextData, `HTTP ${nextResponse.status}`)
            );
        }
        if (nextData.page) return nextData.page;

        const batchResponse = await fetch(
            `/api/batch/${encodeURIComponent(selectedBatchId)}`,
            { method: 'GET', cache: 'no-store', signal }
        );
        const batch = await readResponse(batchResponse);
        if (!batchResponse.ok) {
            throw new Error(
                'Batch status request failed: ' +
                describeError(batch, `HTTP ${batchResponse.status}`)
            );
        }

        const pages = orderedBatchPages(batch);
        if (!pages.length) throw new Error('The new batch contains no page records.');
        pageCount = Number(batch.page_count) || pages.length;

        const failedPage = pages.find(item => item.yolo_status === 'FAILED');
        if (failedPage) {
            throw new Error(
                `Mask preparation failed for page ${Number(failedPage.page_index) + 1}: ` +
                `${failedPage.last_error_message || 'YOLO preparation failed.'}`
            );
        }

        const firstPage = pages[0];
        waitingStatus(
            firstPage.yolo_status === 'RUNNING'
                ? `Preparing mask 1 of ${pageCount}...`
                : `Mask 1 of ${pageCount} is queued...`,
            firstPage.yolo_status === 'RUNNING'
                ? 'Preparing first mask'
                : 'First mask queued'
        );
        await sleep(pollMilliseconds, signal);
    }

    throw new Error('First-mask polling limit was reached.');
}

async function waitForAutoAuthorisedBatch(
    selectedBatchId,
    options = {}
) {
    const pollMilliseconds = options.pollMilliseconds ?? 400;
    const maximumPolls = options.maximumPolls ?? 1200;
    const signal = options.signal;

    for (let attempt = 1; attempt <= maximumPolls; attempt += 1) {
        if (signal?.aborted) {
            throw new DOMException(
                'Auto-authorisation polling was cancelled.',
                'AbortError'
            );
        }

        const response = await fetch(
            `/api/batch/${encodeURIComponent(selectedBatchId)}`,
            {
                method: 'GET',
                cache: 'no-store',
                signal,
            }
        );
        const batch = await readResponse(response);

        if (!response.ok) {
            throw new Error(
                'Batch status request failed: ' +
                describeError(batch, `HTTP ${response.status}`)
            );
        }

        const pages = orderedBatchPages(batch);
        if (!pages.length) {
            throw new Error(
                'The batch contains no page records.'
            );
        }

        pageCount =
            Number(batch.page_count) ||
            pages.length;

        const failedPage = pages.find(
            item =>
                item.yolo_status === 'FAILED' ||
                item.correction_status === 'FAILED'
        );

        if (failedPage) {
            throw new Error(
                `Processing failed for page ` +
                `${Number(failedPage.page_index) + 1}: ` +
                `${failedPage.last_error_message || 'No error detail was recorded.'}`
            );
        }

        maskSessionIds = pages
            .filter(
                item =>
                    item.mask_review_status === 'AUTHORISED'
            )
            .map(
                item =>
                    item.page_id ||
                    item.session_id
            )
            .filter(Boolean);

        if (
            pages.every(
                item =>
                    item.mask_review_status === 'AUTHORISED'
            )
        ) {
            return pages;
        }

        waitingStatus(
            `Preparing and auto-authorising masks: ` +
            `${maskSessionIds.length} of ` +
            `${pages.length} complete...`,
            'Auto-authorising masks'
        );

        await sleep(pollMilliseconds, signal);
    }

    throw new Error(
        'Auto-authorisation polling limit was reached.'
    );
}

$('generate').onclick = async () => {
    const file = $('file').files[0];
    if (!file) {
        status('Select a page first.');
        return;
    }

    const autoAuthoriseMasks =
        Boolean($('auto-authorise-masks')?.checked);

    cancelWorkflowPolling();

    const formData = new FormData();
    formData.append('file', file);
    formData.append(
        'auto_authorise_masks',
        autoAuthoriseMasks ? 'true' : 'false'
    );

    const generateButton = $('generate');
    clearActionState(generateButton);
    generateButton.classList.add('processing');
    generateButton.disabled = true;
    waitingStatus('Uploading and preparing the batch...', 'Creating batch');

    try {
        const response = await fetch('/api/session', {
            method: 'POST',
            body: formData
        });
        const data = await readResponse(response);
        if (!response.ok) {
            throw new Error(describeError(data, `HTTP ${response.status}`));
        }
        if (
            !data.session_id ||
            !data.batch_id ||
            !data.image_url ||
            !data.status_url ||
            !data.next_mask_url
        ) {
            throw new Error('The server returned an incomplete batch response.');
        }

        sid = data.session_id;
        batchId = data.batch_id;
        pageIndex = -1;
        pageCount = Number(data.page_count) || 1;
        sourceFilename = data.source_filename || file.name;
        maskSessionIds = [];
        correctionReviewIndex = -1;

        if (autoAuthoriseMasks) {
            maskPollController = new AbortController();
            const controller = maskPollController;

            try {
                waitingStatus(
                    'Masks will be auto-authorised. Preparing corrected pages...',
                    'Preparing cleanup'
                );

                await waitForAutoAuthorisedBatch(batchId, {
                    signal: controller.signal
                });

                if (controller.signal.aborted) return;

                markCompleted(generateButton);
                await beginCorrectionReview();
            } finally {
                if (maskPollController === controller) {
                    maskPollController = null;
                }
            }

            return;
        }

        clearActionState($('authorise'));
        if ($('package')) clearActionState($('package'));
        if ($('download')) {
            $('download').classList.remove('completed');
            $('download').hidden = true;
            $('download').removeAttribute('href');
        }
        document.querySelectorAll('[data-decision]').forEach(clearActionState);

        page.onload = () => {
            cv.width = page.naturalWidth;
            cv.height = page.naturalHeight;
            cv.style.width = page.naturalWidth + 'px';
            cv.style.height = page.naturalHeight + 'px';
            fitWidth();
        };
        page.src = cacheBust(data.image_url);
        mask.removeAttribute('src');
        showStage('review');

        waitingStatus(
            pageCount > 1
                ? `Upload accepted. Preparing mask 1 of ${pageCount}...`
                : 'Upload accepted. Preparing the draft mask...',
            'Preparing first mask'
        );

        maskPollController = new AbortController();
        const controller = maskPollController;
        const firstPage = await waitForFirstMask(batchId, {
            signal: controller.signal
        });

        if (controller.signal.aborted) {
            throw new DOMException('Mask polling was cancelled.', 'AbortError');
        }

        loadSessionPage({
            ...firstPage,
            image_url: `/api/session/${firstPage.page_id}/image`,
            overlay_url: `/api/session/${firstPage.page_id}/overlay?rev=0`
        });
        markCompleted(generateButton);
    } catch (error) {
        if (error.name === 'AbortError') return;
        generateButton.classList.add('failed');
        status('Batch creation or first-mask preparation failed: ' + error.message);
    } finally {
        maskPollController = null;
        generateButton.classList.remove('processing');
        generateButton.disabled = false;
    }
};

/* ============================================================
   VIEW / EDIT CONTROLS
   ============================================================ */

document.querySelectorAll('[data-mode]').forEach(button => {
    button.onclick = () => setMode(button.dataset.mode);
});
$('fit').onclick = fitWidth;
$('zin').onclick = () => { zoom = Math.min(4, zoom * 1.25); applyZoom(); };
$('zout').onclick = () => { zoom = Math.max(0.15, zoom / 1.25); applyZoom(); };

function point(event) {
    const rect = cv.getBoundingClientRect();
    return [
        (event.clientX - rect.left) * cv.width / rect.width,
        (event.clientY - rect.top) * cv.height / rect.height
    ];
}

cv.onpointerdown = event => {
    event.preventDefault();
    cv.setPointerCapture(event.pointerId);
    if (mode === 'pan') {
        panning = true;
        last = [event.clientX, event.clientY];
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
        vp.scrollLeft -= event.clientX - last[0];
        vp.scrollTop -= event.clientY - last[1];
        last = [event.clientX, event.clientY];
        return;
    }
    if (!drawing) return;
    pts.push(point(event));
    ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.strokeStyle = mode === 'add' ? '#06f' : '#0c5';
    ctx.lineWidth = +$('brush').value;
    ctx.lineCap = 'round';
    ctx.beginPath();
    pts.forEach((p, index) => index ? ctx.lineTo(...p) : ctx.moveTo(...p));
    ctx.stroke();
};

cv.onpointerup = async () => {
    if (panning) {
        panning = false;
        return;
    }
    if (!drawing) return;
    drawing = false;

    try {
        const response = await fetch(`/api/session/${sid}/stroke`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                mode,
                brush: +$('brush').value,
                points: pts,
                view_width: cv.width,
                view_height: cv.height
            })
        });
        const data = await readResponse(response);
        ctx.clearRect(0, 0, cv.width, cv.height);
        if (!response.ok) {
            status('Mask edit failed: ' + describeError(data, `HTTP ${response.status}`));
            return;
        }
        if (!data.overlay_url) {
            status('Mask edit failed: server returned no overlay URL.');
            return;
        }
        mask.src = cacheBust(data.overlay_url);
        status(`Mask revision ${data.revision} saved.`);
    } catch (error) {
        ctx.clearRect(0, 0, cv.width, cv.height);
        status('Mask edit failed: ' + error.message);
    }
};

cv.onpointercancel = () => {
    drawing = false;
    panning = false;
    pts = [];
    ctx.clearRect(0, 0, cv.width, cv.height);
};

$('undo').onclick = async () => {
    if (!sid) {
        status('Create a session before using undo.');
        return;
    }
    try {
        const response = await fetch(`/api/session/${sid}/undo`, { method: 'POST' });
        const data = await readResponse(response);
        if (!response.ok) {
            status('Undo failed: ' + describeError(data, `HTTP ${response.status}`));
            return;
        }
        if (!data.overlay_url) {
            status('Undo failed: server returned no overlay URL.');
            return;
        }
        mask.src = cacheBust(data.overlay_url);
        status(`Returned to mask revision ${data.revision}.`);
    } catch (error) {
        status('Undo failed: ' + error.message);
    }
};

/* ============================================================
   MASK QUEUE / PAGE LOADING
   ============================================================ */

function loadSessionPage(data) {
    hideWaiting();
    sid = data.page_id || data.session_id;
    pageIndex = Number(data.page_index ?? pageIndex);
    if (!maskSessionIds.includes(sid)) maskSessionIds.push(sid);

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
        throw new Error('The current page is not attached to a batch.');
    }

    cancelMaskPolling();
    maskPollController = new AbortController();
    const controller = maskPollController;
    const signal = controller.signal;

    waitingStatus(
        pageIndex >= 0
            ? `Mask ${pageIndex + 1} of ${pageCount} authorised. Preparing the next mask...`
            : `Preparing mask 1 of ${pageCount}...`,
        'Preparing next mask'
    );

    try {
        while (true) {
            if (signal.aborted) {
                throw new DOMException('Mask polling was cancelled.', 'AbortError');
            }

            const nextResponse = await fetch(
                `/api/batch/${encodeURIComponent(batchId)}/next-mask?after_index=${pageIndex}`,
                { method: 'GET', cache: 'no-store', signal }
            );
            const nextData = await readResponse(nextResponse);
            if (!nextResponse.ok) {
                throw new Error(
                    'Next mask request failed: ' +
                    describeError(nextData, `HTTP ${nextResponse.status}`)
                );
            }
            if (nextData.page) {
                loadSessionPage(nextData.page);
                return true;
            }

            const batchResponse = await fetch(
                `/api/batch/${encodeURIComponent(batchId)}`,
                { method: 'GET', cache: 'no-store', signal }
            );
            const batch = await readResponse(batchResponse);
            if (!batchResponse.ok) {
                throw new Error(
                    'Batch status request failed: ' +
                    describeError(batch, `HTTP ${batchResponse.status}`)
                );
            }

            const orderedPages = orderedBatchPages(batch);
            if (!orderedPages.length) throw new Error('Batch status contains no page records.');

            pageCount = Number(batch.page_count) || orderedPages.length;
            maskSessionIds = orderedPages
                .filter(item => item.mask_review_status === 'AUTHORISED')
                .map(item => item.page_id || item.session_id)
                .filter(Boolean);

            if (orderedPages.every(item => item.mask_review_status === 'AUTHORISED')) {
                maskSessionIds = orderedPages
                    .map(item => item.page_id || item.session_id)
                    .filter(Boolean);
                return false;
            }

            const failedPage = orderedPages.find(item => item.yolo_status === 'FAILED');
            if (failedPage) {
                throw new Error(
                    `Mask preparation failed for page ${Number(failedPage.page_index) + 1}: ` +
                    `${failedPage.last_error_message || 'YOLO preparation failed.'}`
                );
            }

            const remaining = orderedPages.filter(
                item => item.mask_review_status !== 'AUTHORISED'
            ).length;

            waitingStatus(
                pageIndex >= 0
                    ? `Mask ${pageIndex + 1} of ${pageCount} authorised. ` +
                      `${remaining} mask${remaining === 1 ? '' : 's'} remaining. ` +
                      'Preparing the next page...'
                    : `Preparing mask 1 of ${pageCount}...`,
                'Preparing next mask'
            );
            await sleep(400, signal);
        }
    } finally {
        if (maskPollController === controller) maskPollController = null;
    }
}

/* ============================================================
   CORRECTION STATUS / REVIEW
   ============================================================ */

async function waitForCorrection(statusUrl, options = {}) {
    const pollMilliseconds = options.pollMilliseconds ?? 500;
    const maximumPolls = options.maximumPolls ?? 1200;
    const signal = options.signal;

    for (let attempt = 1; attempt <= maximumPolls; attempt += 1) {
        if (signal?.aborted) {
            throw new DOMException('Correction polling was cancelled.', 'AbortError');
        }

        const response = await fetch(cacheBust(statusUrl), {
            method: 'GET',
            cache: 'no-store',
            signal
        });
        const data = await readResponse(response);
        if (!response.ok) {
            throw new Error(
                'Correction status request failed: ' +
                describeError(data, `HTTP ${response.status}`)
            );
        }

        const correctionStatus = data.correction_status;
        if (correctionStatus === 'SUCCEEDED') {
            if (!data.original_url || !data.corrected_url) {
                throw new Error('Correction completed, but the server returned incomplete result URLs.');
            }
            return data;
        }
        if (correctionStatus === 'FAILED') {
            throw new Error(
                `${data.last_error_stage || 'CORRECTION'}: ` +
                `${data.last_error_type || 'CorrectionError'}: ` +
                `${data.last_error_message || 'Background correction failed.'}`
            );
        }
        if (correctionStatus !== 'PENDING' && correctionStatus !== 'RUNNING') {
            throw new Error(`Server returned an unexpected correction status: ${correctionStatus}`);
        }

        waitingStatus(
            correctionStatus === 'RUNNING' ? 'Running cleanup' : 'Correction is queued.',
            correctionStatus === 'RUNNING' ? 'Running cleanup' : 'Correction is queued.'
        );
        await sleep(pollMilliseconds, signal);
    }

    throw new Error('Correction status polling limit was reached.');
}

function showCorrectionResult(data) {
    hideWaiting();
    $('authorise').classList.remove('processing');
    markCompleted($('authorise'));
    showStage('whole');
    $('original').src = cacheBust(data.original_url);
    $('corrected').src = cacheBust(data.corrected_url);
    document.querySelectorAll('[data-decision]').forEach(clearActionState);
    status(pageCount > 1
        ? `Cleanup review ${correctionReviewIndex + 1} of ${pageCount}.`
        : 'Cleanup complete. Review the corrected page.'
    );
    $('whole').scrollIntoView({ behavior: 'smooth' });
}

async function correctionStatusFor(sessionId, options = {}) {
    return await waitForCorrection(`/api/session/${sessionId}/status`, options);
}

async function loadCorrectionAt(index) {
    if (index < 0 || index >= maskSessionIds.length) {
        throw new Error('No correction page is available at that position.');
    }

    cancelCorrectionPolling();
    correctionReviewIndex = index;
    pageIndex = index;
    sid = maskSessionIds[index];
    $('note').value = '';
    correctionPollController = new AbortController();
    const controller = correctionPollController;

    waitingStatus(`Preparing cleanup review ${index + 1} of ${pageCount}...`, 'Preparing corrected page');
    try {
        const completed = await correctionStatusFor(sid, {
            signal: controller.signal
        });
        showCorrectionResult(completed);
    } finally {
        if (correctionPollController === controller) correctionPollController = null;
    }
}

async function beginCorrectionReview() {
    cancelMaskPolling();
    if (!maskSessionIds.length) {
        throw new Error('The batch contains no reviewed masks.');
    }
    waitingStatus(
        'All masks are authorised. Preparing the first cleanup review...',
        'Preparing corrected page'
    );
    await loadNextCorrection();
}

$('authorise').onclick = async () => {
    if (!sid) {
        status('Create a session before authorising the mask.');
        return;
    }

    cancelCorrectionPolling();
    clearActionState($('authorise'));
    document.querySelectorAll('[data-decision]').forEach(clearActionState);
    $('authorise').classList.add('processing');
    $('authorise').disabled = true;
    waitingStatus(
        pageCount > 1
            ? `Authorising mask ${pageIndex + 1} of ${pageCount} and queueing cleanup...`
            : 'Authorising mask and queueing cleanup...',
        'Authorising mask'
    );

    try {
        const response = await fetch(`/api/session/${sid}/authorise-mask`, { method: 'POST' });
        const queued = await readResponse(response);
        if (!response.ok) {
            status('Correction authorisation failed: ' + describeError(queued, `HTTP ${response.status}`));
            return;
        }
        markCompleted($('authorise'));
        const hasNextMask = await loadNextMaskAutomatically();
        if (!hasNextMask) await beginCorrectionReview();
    } catch (error) {
        if (error.name !== 'AbortError') {
            status('Mask authorisation failed: ' + error.message);
        }
    } finally {
        $('authorise').classList.remove('processing');
        $('authorise').disabled = false;
    }
};

/* ============================================================
   WHOLE-PAGE REVIEW DECISION
   ============================================================ */

document.querySelectorAll('[data-decision]').forEach(button => {
    button.onclick = async () => {
        if (!sid) {
            status('Create a session before saving a review decision.');
            return;
        }

        const decision = button.dataset.decision;
        if ($('download')) {
            $('download').hidden = true;
            $('download').removeAttribute('href');
        }

        waitingStatus(`Saving whole-page decision: ${decision}...`, 'Saving decision');
        const approved = decision === 'approved';
        button.disabled = true;

        try {
            const response = await fetch(`/api/session/${sid}/approval`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    status: decision,
                    note: $('note').value,
                    mask_status: approved ? 'approved' : 'rejected',
                    a1_status: approved ? 'approved' : 'rejected',
                    a5_n88_status: approved ? 'approved' : 'rejected'
                })
            });
            const data = await readResponse(response);
            if (!response.ok) {
                status('Whole-page decision failed: ' + describeError(data, `HTTP ${response.status}`));
                return;
            }

            if (decision === 'return_to_mask') {
                const transitionResponse = await fetch(
                    data.return_to_mask_url || `/api/session/${sid}/return-to-mask`,
                    { method: 'POST' }
                );
                const transition = await readResponse(transitionResponse);
                if (!transitionResponse.ok) {
                    status(
                        'Return to mask failed: ' +
                        describeError(transition, `HTTP ${transitionResponse.status}`)
                    );
                    return;
                }

                clearActionState($('authorise'));
                if ($('package')) clearActionState($('package'));
                if ($('download')) {
                    $('download').classList.remove('completed');
                }
                document.querySelectorAll('[data-decision]').forEach(clearActionState);

                loadSessionPage({
                    page_id: sid,
                    page_index: pageIndex,
                    image_url: `/api/session/${sid}/image`,
                    overlay_url:
                        transition.overlay_url ||
                        `/api/session/${sid}/overlay?rev=0`
                });

                status('Correction invalidated. The mask is unlocked for further review.');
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
                }

                await loadNextCorrection();
            } else if (decision === 'flag_failure') {
                status(`Correction failure recorded: ${data.status}.`);
                await loadNextCorrection();
            }
 
        } catch (error) {
            status('Whole-page decision failed: ' + error.message);
        } finally {
            button.classList.remove('processing');
            button.disabled = false;
        }
    };
});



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

async function loadNextCorrection() {
    if (!batchId) {
        throw new Error('The current correction is not attached to a batch.');
    }

    cancelCorrectionPolling();
    correctionPollController = new AbortController();
    const controller = correctionPollController;
    const signal = controller.signal;

    waitingStatus(
        'Finding the next corrected page requiring review...',
        'Preparing next page'
    );

    try {
        while (true) {
            const response = await fetch(
                `/api/batch/${encodeURIComponent(batchId)}`,
                {
                    method: 'GET',
                    cache: 'no-store',
                    signal
                }
            );
            const batch = await readResponse(response);

            if (!response.ok) {
                throw new Error(
                    describeError(batch, `HTTP ${response.status}`)
                );
            }

            const pages = orderedBatchPages(batch);
            if (!pages.length) {
                throw new Error('The batch contains no page records.');
            }

            pageCount = Number(batch.page_count) || pages.length;
            maskSessionIds = pages
                .map(item => item.page_id)
                .filter(Boolean);

            const nextPage = pages.find(item =>
                item.correction_status === 'SUCCEEDED' &&
                item.correction_review_status === 'READY'
            );

            if (nextPage) {
                const nextIndex = pages.findIndex(
                    item => item.page_id === nextPage.page_id
                );

                if (nextIndex < 0) {
                    throw new Error('Could not locate the next correction page.');
                }

                if (correctionPollController === controller) {
                    correctionPollController = null;
                }

                await loadCorrectionAt(nextIndex);
                return;
            }

            const failedPage = pages.find(
                item => item.correction_status === 'FAILED'
            );

            if (failedPage) {
                throw new Error(
                    `Correction failed for page ${Number(failedPage.page_index) + 1}: ` +
                    `${failedPage.last_error_message || 'No error detail was recorded.'}`
                );
            }

            const allReviewed = pages.every(item =>
                item.correction_review_status === 'APPROVED' ||
                item.correction_review_status === 'REJECTED'
            );

            if (allReviewed) {
                resetForNextUpload();
                status(
                    'All pages in this batch have been reviewed. ' +
                    'You can start another upload.'
                );
                return;            
            }

            const processingPage = pages.find(item =>
                item.correction_status === 'PENDING' ||
                item.correction_status === 'RUNNING'
            );

            if (!processingPage) {
                throw new Error(
                    'No corrected page is available for review, but the batch is not complete.'
                );
            }

            waitingStatus(
                `Waiting for cleanup page ${Number(processingPage.page_index) + 1} of ${pageCount}...`,
                'Preparing corrected page'
            );

            await sleep(500, signal);
        }
    } catch (error) {
        if (error.name !== 'AbortError') {
            hideWaiting();
            status('Could not load the next corrected page: ' + error.message);
        }
    } finally {
        if (correctionPollController === controller) {
            correctionPollController = null;
        }
    }
}

function resetForNextUpload() {
    hideWaiting();
    cancelWorkflowPolling();
    sid = null;
    batchId = null;
    pageIndex = 0;
    pageCount = 1;
    sourceFilename = null;
    workflowPhase = 'upload';
    maskSessionIds = [];
    correctionReviewIndex = -1;
    $('file').value = '';
    const fileName = $('file-name');
    if (fileName) fileName.textContent = 'PDF, PNG, JPG, TIFF or other supported image';
    page.removeAttribute('src');
    mask.removeAttribute('src');
    $('original').removeAttribute('src');
    $('corrected').removeAttribute('src');
    $('note').value = '';
    ctx.clearRect(0, 0, cv.width, cv.height);
    document.querySelectorAll('[data-decision]').forEach(clearActionState);
    clearActionState($('authorise'));
    clearActionState($('generate'));
    setMode('pan');
    showStage('upload');
    status('Select the next file or batch.');
    loadRecentCleanFiles();
}

/* ============================================================
   FULL-SIZE PAGE INSPECTION
   ============================================================ */

const imageLightbox = $('image-lightbox');
const imageLightboxImage = $('image-lightbox-image');
const imageLightboxClose = $('image-lightbox-close');
let imageLightboxNative = false;

function setImageLightboxMode(native) {
    if (!imageLightbox || !imageLightboxImage) return;
    imageLightboxNative = Boolean(native);
    imageLightbox.classList.toggle('image-lightbox--native', imageLightboxNative);
    imageLightboxImage.title = imageLightboxNative
        ? 'Click to fit image to screen'
        : 'Click to inspect at native 100%';
    imageLightboxImage.setAttribute(
        'aria-label',
        imageLightboxNative
            ? 'Full-size page at native resolution. Click to fit to screen.'
            : 'Page fitted to screen. Click to inspect at native resolution.'
    );
}

function openImageLightbox(sourceImage) {
    if (!imageLightbox || !imageLightboxImage || !sourceImage?.src) return;
    imageLightboxImage.src = sourceImage.src;
    imageLightboxImage.alt = sourceImage.alt || 'Page inspection';
    setImageLightboxMode(false);
    imageLightbox.hidden = false;
    document.body.classList.add('lightbox-open');
    imageLightbox.scrollTo(0, 0);
    if (imageLightboxClose) imageLightboxClose.focus();
}

function closeImageLightbox() {
    if (!imageLightbox || !imageLightboxImage) return;
    imageLightbox.hidden = true;
    imageLightboxImage.removeAttribute('src');
    setImageLightboxMode(false);
    document.body.classList.remove('lightbox-open');
}

function toggleImageLightboxSize(event) {
    event.stopPropagation();
    const becomingNative = !imageLightboxNative;
    setImageLightboxMode(becomingNative);
    imageLightbox.scrollTo({
        top: 0,
        left: 0,
        behavior: becomingNative ? 'auto' : 'smooth'
    });
}

[$('original'), $('corrected')].filter(Boolean).forEach(image => {
    image.tabIndex = 0;
    image.setAttribute('role', 'button');
    image.addEventListener('click', () => openImageLightbox(image));
    image.addEventListener('keydown', event => {
        if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            openImageLightbox(image);
        }
    });
});

if (imageLightboxImage) {
    imageLightboxImage.tabIndex = 0;
    imageLightboxImage.setAttribute('role', 'button');
    imageLightboxImage.addEventListener('click', toggleImageLightboxSize);
    imageLightboxImage.addEventListener('keydown', event => {
        if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            toggleImageLightboxSize(event);
        }
    });
}
if (imageLightboxClose) imageLightboxClose.addEventListener('click', closeImageLightbox);
if (imageLightbox) {
    imageLightbox.addEventListener('click', event => {
        if (event.target === imageLightbox) closeImageLightbox();
    });
}

document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && imageLightbox && !imageLightbox.hidden) {
        closeImageLightbox();
    }
});

/* ============================================================
   INITIAL UI / PRESENTATION
   ============================================================ */

setMode('pan');
hideWaiting();
showStage('upload');
loadRecentCleanFiles();
if ($('download')) {
    $('download').hidden = true;
    $('download').removeAttribute('href');
}

(() => {
    const fileInput = $('file');
    const fileName = $('file-name');
    const brush = $('brush');
    const brushValue = $('brush-value');
    const statusElement = $('status');
    const steps = document.querySelectorAll('.step');

    if (fileInput && fileName) {
        fileInput.addEventListener('change', () => {
            const selected = fileInput.files && fileInput.files[0];
            fileName.textContent = selected
                ? `${selected.name} · ${(selected.size / 1048576).toFixed(2)} MB`
                : 'PDF, PNG, JPG, TIFF or other supported image';
        });
    }

    if (brush && brushValue) {
        const updateBrush = () => { brushValue.value = brush.value; };
        brush.addEventListener('input', updateBrush);
        updateBrush();
    }

    const syncPresentation = () => {
        if (statusElement) {
            statusElement.classList.toggle(
                'is-busy',
                Boolean(statusElement.querySelector('.loader'))
            );
        }
        const review = $('review');
        const whole = $('whole');
        let active = 0;
        if (review && !review.hidden) active = 1;
        if (whole && !whole.hidden) active = 2;
        if (workflowPhase === 'whole') active = 2;
        steps.forEach((step, index) => step.classList.toggle('step--active', index === active));
    };

    if (statusElement) {
        new MutationObserver(syncPresentation).observe(statusElement, {
            childList: true,
            subtree: true,
            characterData: true
        });
    }
    new MutationObserver(syncPresentation).observe(document.body, {
        attributes: true,
        subtree: true,
        attributeFilter: ['hidden']
    });
    syncPresentation();
})();
