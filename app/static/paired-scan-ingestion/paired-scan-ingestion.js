'use strict';

(() => {
  const BASE = '/api/paired-scan-ingestion';
  const $ = id => document.getElementById(id);
  const INTENDED_USE_LABELS = {
    model_training: 'General model training',
    pprint_final_cnn: 'P-print Final CNN',
    pprint_calibration: 'P-print calibration',
    pprint_threshold: 'P-print threshold selection',
    pprint_comparison: 'P-print incumbent comparison'
  };

  const state = {
    batch: null,
    page: null,
    editor: null
  };

  let dirty = false;
  let qa = null;
  let qaUndo = [];
  let qaRedo = [];
  let qaDrawing = false;
  let qaLast = null;
  let qaPanning = false;
  let qaPanStart = null;
  let qaLastHover = null;
  let qaRenderPending = false;
  let qaBusy = false;
  let finishing = false;
  let batchLoadVersion = 0;
  let batchPollTimer = null;

  // ============================================================
  // General helpers
  // ============================================================

  function message(text, error = false) {
    const el = $('psi-message');
    if (!el) return;

    el.textContent = text;
    el.classList.toggle('error', error);
  }

  async function busy(button, task) {
    if (button.disabled) return;

    button.disabled = true;

    try {
      await task();
    } catch (error) {
      message(error.message || String(error), true);
    } finally {
      button.disabled = false;
    }
  }

  async function api(path, options = {}) {
    const response = await fetch(BASE + path, {
      credentials: 'same-origin',
      cache: 'no-store',
      ...options
    });

    const data = await response.json().catch(() => ({}));

    if (!response.ok) {
      throw new Error(
        typeof data.detail === 'string'
          ? data.detail
          : JSON.stringify(data.detail || data)
      );
    }

    return data;
  }

  const json = (method, body) => ({
    method,
    headers: {
      'Content-Type': 'application/json'
    },
    body: JSON.stringify(body)
  });

  function url(page, kind) {
    if (!state.batch) {
      throw new Error('No batch selected');
    }

    return (
      `${BASE}/batches/${state.batch.batch_id}` +
      `/pages/${encodeURIComponent(page)}` +
      `/image/${kind}?v=${Date.now()}`
    );
  }

  function badge(text, klass) {
    const span = document.createElement('span');
    span.className = `psi-badge ${klass}`;
    span.textContent = text;
    return span;
  }

  function updateFinish() {
    const batch = state.batch;
    const button = $('psi-finish');
    const status = $('psi-finish-status');
    if (!batch) {
      button.disabled = true;
      status.textContent = 'Select a batch to see its publication status.';
      return;
    }

    const total = batch.pages.length;
    const remaining = batch.pages.filter(page => page.status !== 'REVIEWED').length;
    const publishable = ['DRAFT', 'PREPARED'].includes(batch.state);
    button.disabled = finishing || !publishable || !total || remaining > 0;
    if (!publishable) {
      status.textContent = `This batch cannot be published in its ${batch.state} state.`;
    } else if (!total) {
      status.textContent = 'This batch has no pages to publish.';
    } else if (remaining) {
      status.textContent = `${remaining} of ${total} page(s) still need registration or mask approval.`;
    } else {
      status.textContent = batch.state === 'PREPARED'
        ? 'All pages are approved. The prepared batch is ready to publish.'
        : 'All pages are approved. The batch is ready to finish and publish.';
    }
  }

  function clearBatch(summary) {
    clearTimeout(batchPollTimer);
    batchPollTimer = null;
    state.batch = null;
    state.page = null;
    $('psi-rows').replaceChildren();
    $('psi-summary').textContent = summary;
    $('psi-resume').hidden = true;
    updateFinish();
  }

  // ============================================================
  // Batch listing
  // ============================================================

  async function listBatches(preferred) {
    const result = await api('/batches');
    const select = $('psi-batches');

    const previous = preferred || select.value;

    select.replaceChildren(
      new Option('Select batch', '')
    );

    const activeBatches = (result.batches || []).filter(
      batch => batch.state !== 'PUBLISHED'
    );
    activeBatches.sort((a, b) => a.name.localeCompare(b.name, undefined, {sensitivity: 'base'}) || a.batch_id.localeCompare(b.batch_id));

    for (const batch of activeBatches) {
      select.add(
        new Option(
          `${batch.name} · ${INTENDED_USE_LABELS[batch.intended_use] || 'Unspecified'} (${batch.pages} pages, ${batch.state})`,
          batch.batch_id
        )
      );
    }

    if (activeBatches.some(
      batch => batch.batch_id === previous
    )) {
      select.value = previous;
    }

    if (select.value) {
      await loadBatch();
    } else {
      batchLoadVersion++;
      clearBatch('No batch selected.');
    }
  }

  // ============================================================
  // Load batch and review queue
  // ============================================================

  async function loadBatch() {
    clearTimeout(batchPollTimer);
    batchPollTimer = null;
    const selected = $('psi-batches').value;
    const version = ++batchLoadVersion;
    const preservePage = Boolean(selected && state.batch?.batch_id === selected);
    if (!preservePage) {
      clearBatch(selected ? 'Loading batch...' : 'No batch selected.');
    }

    if (!selected) return;

    let batch;
    try {
      batch = await api(`/batches/${selected}`);
    } catch (error) {
      if (version !== batchLoadVersion || selected !== $('psi-batches').value) return;
      $('psi-summary').textContent = 'Could not load batch.';
      throw error;
    }

    if (version !== batchLoadVersion || selected !== $('psi-batches').value) return;

    state.batch = batch;

    const resumeButton = $('psi-resume');

    if (resumeButton) {
      resumeButton.hidden = !(
        batch.state === 'DRAFT' &&
        !['QUEUED', 'RUNNING'].includes(batch.processing_state) &&
        batch.pages.some(
          page => ['UPLOADED', 'TILED_PENDING'].includes(page.status)
        )
      );
    }

    const reviewedCount = batch.pages.filter(
      page => page.status === 'REVIEWED'
    ).length;

    $('psi-summary').textContent =
      `${batch.name} · ${batch.source_group} · ${INTENDED_USE_LABELS[batch.intended_use] || 'Unspecified'} · ` +
      `${batch.pages.length} page(s) · ` +
      `${batch.state} · ${reviewedCount}/${batch.pages.length} reviewed · ` +
      `Processing: ${(batch.processing_state || 'DRAFT').replaceAll('_', ' ').toLowerCase()}` +
      (batch.statistics ? ` (${batch.statistics.completed}/${batch.statistics.total} processed)` : '');

    const rows = $('psi-rows');
    rows.replaceChildren();

    for (const page of batch.pages) {
      const row = document.createElement('tr');

      function cell(value) {
        const td = document.createElement('td');
        td.textContent = value;
        row.append(td);
        return td;
      }

      const identity = cell(page.page);
      if (page.files?.clean?.name && page.files?.returned?.name) {
        const sources = document.createElement('small');
        sources.style.display = 'block';
        sources.textContent = `Clean: ${page.files.clean.name} · Returned: ${page.files.returned.name}`;
        identity.append(sources);
      }

      // Registration column
      const registration = document.createElement('td');

      const failed = [
        'REGISTRATION_FAILED',
        'RESCUE_REQUIRED'
      ].includes(page.status);
      const processingFailed = page.status === 'FAILED_OTHER';
      const pending = ['UPLOADED', 'TILED_PENDING'].includes(page.status) || !page.registration;

      const registrationText = failed
        ? (page.pending_tiled_proposal ? 'Tiled proposal ready' : 'Manual rescue needed')
        : processingFailed ? 'Failed' : pending ? 'Pending' : 'Processed';

      const registrationClass = failed || processingFailed ? 'fail' : pending ? 'warn' : 'ok';

      registration.append(
        badge(registrationText, registrationClass)
      );

      if (
        page.registration?.inlier_percentage != null
      ) {
        registration.append(
          ` · ${page.registration.inlier_percentage}% inliers`
        );
      }

      row.append(registration);

      // Review status column
      const status = document.createElement('td');

      status.append(
        badge(
          page.status.toLowerCase().replaceAll('_', ' ').replace(/^./, char => char.toUpperCase()),
          page.status === 'REVIEWED'
            ? 'ok'
            : page.status.includes('FAILED')
              ? 'fail'
              : 'warn'
        )
      );

      row.append(status);

      // Actions column
      const action = document.createElement('td');
      const actions = document.createElement('div');
      actions.className = 'psi-row-actions';

      const reviewButton = document.createElement('button');
      reviewButton.type = 'button';
      reviewButton.textContent = 'Review';

      reviewButton.disabled = ![
        'REVIEWED',
        'NEEDS_REVIEW'
      ].includes(page.status);

      reviewButton.addEventListener('click', event =>
        busy(event.currentTarget, () => inspect(page.page))
      );

      actions.append(reviewButton);

      if (failed && !page.pending_tiled_proposal && !page.failure?.tiled_attempted) {
        const retryButton = document.createElement('button');
        retryButton.type = 'button';
        retryButton.textContent = 'Try option 2';
        retryButton.disabled = ['RUNNING', 'QUEUED'].includes(batch.processing_state);
        retryButton.addEventListener('click', event => busy(event.currentTarget, async () => {
          await api(`/batches/${batch.batch_id}/pages/${encodeURIComponent(page.page)}/retry-alignment`, {method: 'POST'});
          await loadBatch();
          message('Tiled registration queued. Refresh after processing finishes.');
        }));
        actions.append(retryButton);
      }

      if ([
        'REGISTRATION_REVIEW',
        'RESCUE_REQUIRED',
        'REGISTRATION_FAILED'
      ].includes(page.status)) {
        const rescueButton = document.createElement('button');

        rescueButton.type = 'button';
        rescueButton.textContent = page.status === 'REGISTRATION_REVIEW' ? 'Review registration' :
          page.pending_tiled_proposal ? 'Review option 2' : 'Option 3: manual rescue';

        rescueButton.addEventListener('click', () => {
          window.dispatchEvent(
            new CustomEvent(page.status === 'REGISTRATION_REVIEW' ? 'mart:registration-review-page' : 'mart:rescue-page', {
              detail: {
                batch_id: batch.batch_id,
                page: page.page
              }
            })
          );
        });

        actions.append(rescueButton);
      }

      action.append(actions);
      row.append(action);
      rows.append(row);
    }

    // Batch publication eligibility
    updateFinish();

    if (['QUEUED', 'RUNNING'].includes(batch.processing_state)) {
      batchPollTimer = setTimeout(() => {
        loadBatch().catch(error => message(`Could not refresh processing status: ${error.message}. Use Refresh to try again.`, true));
      }, 3000);
    }
  }

  // ============================================================
  // Direct review entry
  // ============================================================

  async function inspect(page) {
    if (qaBusy) {
      throw new Error('A mask operation is already running');
    }

    state.page = page;

    await qaOpen();
  }

  // ============================================================
  // Mask QA editor
  // ============================================================

  const qaCanvas = $('psi-qa-canvas');
  const qaCtx = qaCanvas.getContext('2d', {
    willReadFrequently: true
  });

  const qaStage = qaCanvas.parentElement;
  qaStage.classList.add('psi-qa-whole-stage');

  const cursor = document.createElement('div');
  cursor.className = 'psi-qa-brush-cursor';
  cursor.hidden = true;

  qaStage.append(cursor);

  function qaStatus(text) {
    $('psi-qa-state').textContent = text;
  }

  // Hide legacy tile controls.
  for (const id of [
    'psi-qa-prev',
    'psi-qa-next',
    'psi-qa-tile',
    'psi-qa-position'
  ]) {
    const element = $(id);

    if (element) {
      const wrapper = element.closest('label');
      (wrapper || element).hidden = true;
    }
  }

  const zoomControl = $('psi-qa-zoom');

  if (zoomControl) {
    zoomControl.hidden = true;

    const label = zoomControl.closest('label');
    if (label) label.hidden = true;
  }

  // ============================================================
  // Zoom controls
  // ============================================================

  const zoomTools = document.createElement('span');
  zoomTools.className = 'psi-qa-zoomtools';

  zoomTools.innerHTML = `
    <button type="button" id="psi-qa-zoomout">−</button>
    <span id="psi-qa-zoomread" aria-live="polite">Fit</span>
    <button type="button" id="psi-qa-zoomin">+</button>
    <button type="button" id="psi-qa-fit">Fit width</button>
  `;

  const qaToolbar =
    $('psi-qa-tool')?.closest('.psi-qa-toolbar') ||
    $('psi-qa-save')?.parentElement;

  if (qaToolbar) {
    qaToolbar.append(zoomTools);
  } else {
    qaStage.parentElement.insertBefore(
      zoomTools,
      qaStage
    );
  }

  function qaSetZoom(value, anchor = null) {
    if (!qa) return;

    const oldScale = qa.scale;
    const nextScale = Math.max(
      0.08,
      Math.min(8, value)
    );

    let imageX = 0;
    let imageY = 0;

    if (anchor) {
      const rect = qaCanvas.getBoundingClientRect();

      imageX = (anchor.x - rect.left) / oldScale;
      imageY = (anchor.y - rect.top) / oldScale;
    }

    qa.scale = nextScale;

    qaCanvas.style.width = `${qa.w * nextScale}px`;
    qaCanvas.style.height = `${qa.h * nextScale}px`;

    $('psi-qa-zoomread').textContent =
      `${Math.round(nextScale * 100)}%`;

    if (anchor) {
      const rect = qaCanvas.getBoundingClientRect();

      qaStage.scrollLeft +=
        rect.left + imageX * nextScale - anchor.x;

      qaStage.scrollTop +=
        rect.top + imageY * nextScale - anchor.y;
    }

    qaCursorUpdate();
  }

  function qaFit() {
    if (!qa) return;

    const availableWidth = Math.max(
      100,
      qaStage.clientWidth - 32
    );

    const scale = Math.min(
      0.9 * availableWidth / qa.w,
      1
    );

    qaSetZoom(scale);

    qaStage.scrollTop = 0;
    qaStage.scrollLeft = 0;
  }

  // ============================================================
  // Mask history
  // ============================================================

  function qaSnapshot() {
    if (!qa) return;

    qaUndo.push(qa.mask.slice());

    if (qaUndo.length > 25) {
      qaUndo.shift();
    }

    qaRedo = [];
  }

  // ============================================================
  // Render authoritative mask over image
  // ============================================================

  function qaRender() {
    if (!qa) return;

    qaCtx.clearRect(0, 0, qa.w, qa.h);
    qaCtx.drawImage(qa.image, 0, 0);

    const pixels = qaCtx.getImageData(
      0,
      0,
      qa.w,
      qa.h
    );

    const alpha =
      Number($('psi-qa-alpha').value) / 100;

    for (let i = 0; i < qa.mask.length; i++) {
      if (!qa.mask[i]) continue;

      const k = i * 4;

      pixels.data[k] = Math.round(
        pixels.data[k] * (1 - alpha) +
        235 * alpha
      );

      pixels.data[k + 1] = Math.round(
        pixels.data[k + 1] * (1 - alpha) +
        42 * alpha
      );

      pixels.data[k + 2] = Math.round(
        pixels.data[k + 2] * (1 - alpha) +
        55 * alpha
      );
    }

    qaCtx.putImageData(pixels, 0, 0);

    $('psi-qa-details').textContent =
      `${qa.w} × ${qa.h} original pixels · ` +
      (dirty ? 'Unsaved changes' : 'Saved mask loaded');
  }

  // ============================================================
  // Image loading
  // ============================================================

  async function qaImage(kind) {
    const image = new Image();

    image.src = url(state.page, kind);

    await image.decode();

    return image;
  }

  async function qaOpen() {
    if (!state.page || !state.batch) {
      throw new Error('Select a page first');
    }

    const record = state.batch.pages.find(
      page => page.page === state.page
    );

    if (!record) {
      throw new Error('Page not found in selected batch');
    }

    if (![
      'REVIEWED',
      'NEEDS_REVIEW'
    ].includes(record.status)) {
      throw new Error(
        'Page is not eligible for mask review'
      );
    }

    if (!record.registration_review?.accepted) {
      throw new Error(
        'Registration must be accepted before mask review'
      );
    }

    const image = await qaImage('returned');

    let maskImage;

    try {
      maskImage = await qaImage('reviewed');
    } catch (_) {
      maskImage = await qaImage('candidate');
    }

    if (
      maskImage.naturalWidth !== image.naturalWidth ||
      maskImage.naturalHeight !== image.naturalHeight
    ) {
      throw new Error(
        'Mask and aligned page dimensions differ'
      );
    }

    const canvas = document.createElement('canvas');

    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;

    const context = canvas.getContext('2d', {
      willReadFrequently: true
    });

    context.drawImage(
      maskImage,
      0,
      0,
      canvas.width,
      canvas.height
    );

    const data = context.getImageData(
      0,
      0,
      canvas.width,
      canvas.height
    ).data;

    const mask = new Uint8Array(
      canvas.width * canvas.height
    );

    for (let i = 0; i < mask.length; i++) {
      mask[i] = data[i * 4] > 127 ? 255 : 0;
    }

    qa = {
      image,
      mask,
      w: canvas.width,
      h: canvas.height,
      scale: 1
    };

    qaUndo = [];
    qaRedo = [];
    dirty = false;

    qaCanvas.width = qa.w;
    qaCanvas.height = qa.h;

    $('psi-qa-page').textContent = state.page;

    const notes = $('psi-qa-notes');
    if (notes) notes.value = '';

    $('psi-qa').hidden = false;

    qaStatus('Ready');
    qaRender();

    requestAnimationFrame(qaFit);
  }

  // ============================================================
  // Brush and cursor
  // ============================================================

  function qaPoint(event) {
    const rect = qaCanvas.getBoundingClientRect();

    return {
      x: (event.clientX - rect.left) / qa.scale,
      y: (event.clientY - rect.top) / qa.scale
    };
  }

  function qaBrushDiameter() {
    return Math.max(
      1,
      Number($('psi-qa-brush').value) || 8
    );
  }

  function qaCursorUpdate(event) {
    if (event) {
      qaLastHover = {
        x: event.clientX,
        y: event.clientY
      };
    }

    if (
      !qa ||
      !qaLastHover ||
      $('psi-qa-tool').value === 'pan'
    ) {
      cursor.hidden = true;
      return;
    }

    const rect = qaCanvas.getBoundingClientRect();

    const x = qaLastHover.x;
    const y = qaLastHover.y;

    if (
      x < rect.left ||
      x > rect.right ||
      y < rect.top ||
      y > rect.bottom
    ) {
      cursor.hidden = true;
      return;
    }

    const diameter =
      qaBrushDiameter() * qa.scale;

    cursor.hidden = false;

    cursor.classList.toggle(
      'erase',
      $('psi-qa-tool').value === 'erase'
    );

    cursor.style.width = `${diameter}px`;
    cursor.style.height = `${diameter}px`;
    cursor.style.left = `${x}px`;
    cursor.style.top = `${y}px`;
  }

  function qaScheduleRender() {
    if (qaRenderPending) return;

    qaRenderPending = true;

    requestAnimationFrame(() => {
      qaRenderPending = false;

      if (qa) {
        qaRender();
      }
    });
  }

  function qaStroke(a, b) {
    if (!qa || qaBusy) return;

    const radius = qaBrushDiameter() / 2;

    const paint =
      $('psi-qa-tool').value === 'erase'
        ? 0
        : 255;

    const dx = b.x - a.x;
    const dy = b.y - a.y;

    const steps = Math.max(
      1,
      Math.ceil(
        Math.hypot(dx, dy) /
        Math.max(1, radius / 2)
      )
    );

    for (let s = 0; s <= steps; s++) {
      const x = a.x + dx * s / steps;
      const y = a.y + dy * s / steps;

      for (
        let yy = Math.max(0, Math.floor(y - radius));
        yy <= Math.min(qa.h - 1, Math.ceil(y + radius));
        yy++
      ) {
        for (
          let xx = Math.max(0, Math.floor(x - radius));
          xx <= Math.min(qa.w - 1, Math.ceil(x + radius));
          xx++
        ) {
          if (
            (xx + 0.5 - x) ** 2 +
            (yy + 0.5 - y) ** 2 <= radius ** 2
          ) {
            qa.mask[yy * qa.w + xx] = paint;
          }
        }
      }
    }

    dirty = true;

    qaScheduleRender();
    qaStatus('Unsaved edits');
  }

  // ============================================================
  // Pointer controls
  // ============================================================

  qaCanvas.addEventListener('auxclick', event => {
    if (event.button === 1) {
      event.preventDefault();
    }
  });

  qaCanvas.addEventListener('pointerdown', event => {
    if (!qa || qaBusy) return;

    qaCanvas.setPointerCapture(event.pointerId);

    if (
      $('psi-qa-tool').value === 'pan' ||
      event.button === 1
    ) {
      qaPanning = true;

      qaPanStart = {
        x: event.clientX,
        y: event.clientY,
        left: qaStage.scrollLeft,
        top: qaStage.scrollTop
      };

      event.preventDefault();
      return;
    }

    if (event.button !== 0) return;

    qaSnapshot();

    qaDrawing = true;
    qaLast = qaPoint(event);

    qaStroke(qaLast, qaLast);

    event.preventDefault();
  });

  qaCanvas.addEventListener('pointermove', event => {
    qaCursorUpdate(event);

    if (qaPanning && qaPanStart) {
      qaStage.scrollLeft =
        qaPanStart.left +
        qaPanStart.x -
        event.clientX;

      qaStage.scrollTop =
        qaPanStart.top +
        qaPanStart.y -
        event.clientY;

      return;
    }

    if (!qaDrawing || qaBusy) return;

    const next = qaPoint(event);

    qaStroke(qaLast, next);
    qaLast = next;
  });

  for (const eventName of [
    'pointerup',
    'pointercancel',
    'lostpointercapture'
  ]) {
    qaCanvas.addEventListener(eventName, () => {
      qaDrawing = false;
      qaPanning = false;
      qaLast = null;
      qaPanStart = null;
    });
  }

  qaCanvas.addEventListener('pointerleave', () => {
    cursor.hidden = true;
  });

  qaCanvas.addEventListener(
    'wheel',
    event => {
      if (!qa) return;

      event.preventDefault();

      qaSetZoom(
        qa.scale * (
          event.deltaY < 0
            ? 1.15
            : 1 / 1.15
        ),
        {
          x: event.clientX,
          y: event.clientY
        }
      );
    },
    {passive: false}
  );

  // ============================================================
  // Toolbar events
  // ============================================================

  $('psi-qa-zoomin').addEventListener(
    'click',
    () => qaSetZoom(qa.scale * 1.25)
  );

  $('psi-qa-zoomout').addEventListener(
    'click',
    () => qaSetZoom(qa.scale / 1.25)
  );

  $('psi-qa-fit').addEventListener(
    'click',
    qaFit
  );

  $('psi-qa-brush').addEventListener(
    'input',
    () => qaCursorUpdate()
  );

  $('psi-qa-tool').addEventListener(
    'change',
    () => {
      qaCanvas.style.cursor =
        $('psi-qa-tool').value === 'pan'
          ? 'grab'
          : 'none';

      qaCursorUpdate();
    }
  );

  $('psi-qa-alpha').addEventListener(
    'input',
    qaRender
  );

  // ============================================================
  // Save reviewed mask
  // ============================================================

  async function qaSave() {
    if (!qa) {
      throw new Error('Open mask editor first');
    }

    const canvas = document.createElement('canvas');

    canvas.width = qa.w;
    canvas.height = qa.h;

    const context = canvas.getContext('2d');
    const pixels = context.createImageData(
      qa.w,
      qa.h
    );

    for (let i = 0; i < qa.mask.length; i++) {
      const k = i * 4;

      pixels.data[k] = qa.mask[i];
      pixels.data[k + 1] = qa.mask[i];
      pixels.data[k + 2] = qa.mask[i];
      pixels.data[k + 3] = 255;
    }

    context.putImageData(pixels, 0, 0);

    const blob = await new Promise(resolve =>
      canvas.toBlob(resolve, 'image/png')
    );

    if (!blob) {
      throw new Error('PNG encoding failed');
    }

    const form = new FormData();

    form.append(
      'mask',
      blob,
      'reviewed-mask.png'
    );

    const saved = await api(
      `/batches/${state.batch.batch_id}` +
      `/pages/${encodeURIComponent(state.page)}/mask`,
      {
        method: 'PUT',
        body: form
      }
    );

    // Mandatory confirmation from backend.
    if (!saved || !saved.mask_sha256) {
      throw new Error(
        'Mask save was not verified by the server'
      );
    }

    dirty = false;
    qaUndo = [];
    qaRedo = [];

    qaStatus('Saved to batch manifest');
    qaRender();

    await loadBatch();

    return saved;
  }

  // ============================================================
  // Close and approve
  // ============================================================

  function qaClose() {
    $('psi-qa').hidden = true;

    qa = null;
    dirty = false;
    cursor.hidden = true;
  }

  $('psi-qa-cancel').addEventListener(
    'click',
    () => {
      if (qaBusy) return;

      if (
        dirty &&
        !confirm('Discard unsaved edits?')
      ) {
        return;
      }

      qaClose();
    }
  );

  $('psi-qa-approve').addEventListener(
    'click',
    async event => {
      if (qaBusy) return;

      const button = event.currentTarget;
      const cancelButton = $('psi-qa-cancel');

      qaBusy = true;
      button.disabled = true;
      cancelButton.disabled = true;

      try {
        if (!qa || !state.batch || !state.page) {
          throw new Error('No mask is open');
        }

        qaStatus('Saving reviewed mask...');

        const saved = await qaSave();

        if (!saved?.mask_sha256) {
          throw new Error(
            'Mask save was not verified'
          );
        }

        qaStatus('Recording approval...');

        const notes =
          $('psi-qa-notes')?.value.trim() || '';

        const result = await api(
          `/batches/${state.batch.batch_id}` +
          `/pages/${encodeURIComponent(state.page)}/review`,
          json('POST', {
            approved: true,
            notes: notes.length >= 5
              ? notes
              : 'Mask visually reviewed in paired-scan editor'
          })
        );

        if (result.status !== 'REVIEWED') {
          throw new Error(
            'Server did not confirm page approval'
          );
        }

        // Refresh before closing.
        await loadBatch();

        const approvedPage = state.batch.pages.find(
          page => page.page === state.page
        );

        if (approvedPage?.status !== 'REVIEWED') {
          throw new Error(
            'Page approval was not confirmed in batch manifest'
          );
        }

        qaClose();

      } catch (error) {
        qaStatus('Approval failed');
        message(error.message || String(error), true);

      } finally {
        qaBusy = false;
        button.disabled = false;
        cancelButton.disabled = false;
      }
    }
  );

  // ============================================================
  // Save without approval
  // ============================================================

  $('psi-qa-save').addEventListener(
    'click',
    event => busy(
      event.currentTarget,
      qaSave
    )
  );

  // ============================================================
  // Undo, redo and reload
  // ============================================================

  $('psi-qa-undo').addEventListener(
    'click',
    () => {
      if (!qa || qaBusy || !qaUndo.length) return;

      qaRedo.push(qa.mask.slice());
      qa.mask = qaUndo.pop();

      dirty = true;
      qaRender();
    }
  );

  $('psi-qa-redo').addEventListener(
    'click',
    () => {
      if (!qa || qaBusy || !qaRedo.length) return;

      qaUndo.push(qa.mask.slice());
      qa.mask = qaRedo.pop();

      dirty = true;
      qaRender();
    }
  );

  $('psi-qa-reset').addEventListener(
    'click',
    event => busy(
      event.currentTarget,
      async () => {
        if (qaBusy) return;

        if (
          dirty &&
          !confirm('Discard unsaved edits and reload?')
        ) {
          return;
        }

        await qaOpen();
      }
    )
  );

  document.addEventListener('keydown', event => {
    if (
      $('psi-qa').hidden ||
      !event.ctrlKey ||
      qaBusy
    ) {
      return;
    }

    const key = event.key.toLowerCase();

    if (key === 'z') {
      event.preventDefault();
      $('psi-qa-undo').click();
    }

    if (key === 'y') {
      event.preventDefault();
      $('psi-qa-redo').click();
    }
  });

  // ============================================================
  // Resume background processing
  // ============================================================

  $('psi-resume').addEventListener(
    'click',
    event => busy(
      event.currentTarget,
      async () => {
        if (!state.batch) {
          throw new Error('Select a batch');
        }

        const batchId = state.batch.batch_id;
        await api(
          `/batches/${batchId}/resume`,
          {method: 'POST'}
        );

        if ($('psi-batches').value === batchId) {
          await loadBatch();
          if ($('psi-batches').value === batchId) {
            message('Processing requested.');
          }
        }
      }
    )
  );

  // ============================================================
  // Batch controls
  // ============================================================

  $('psi-refresh').addEventListener(
    'click',
    event => busy(
      event.currentTarget,
      () => listBatches()
    )
  );

  $('psi-batches').addEventListener(
    'change',
    () => loadBatch().catch(
      error => message(error.message, true)
    )
  );

  // ============================================================
  // Finish batch
  // ============================================================

  $('psi-finish').addEventListener(
    'click',
    async () => {
      if (finishing || $('psi-finish').disabled) return;
      finishing = true;
      updateFinish();
      try {
        if (!state.batch) {
          throw new Error('Select a batch first');
        }

        const batch = state.batch;

        if (
          batch.pages.length === 0 ||
          !batch.pages.every(
            page => page.status === 'REVIEWED'
          )
        ) {
          throw new Error(
            'All pages must be reviewed before finishing.'
          );
        }

        if (!confirm(
          'Finish and publish this batch? The reviewed evidence will be locked and published as an immutable record.'
        )) {
          return;
        }

        const result = await api(
          `/batches/${batch.batch_id}/finish`,
          {method: 'POST'}
        );

        if (result.state !== 'PUBLISHED') {
          throw new Error(
            'The backend did not confirm publication.'
          );
        }

        await listBatches();

        message(
          `Batch published successfully: ${result.pages} pages.`
        );
      } catch (error) {
        message(error.message || String(error), true);
      } finally {
        finishing = false;
        updateFinish();
      }
    }
  );

  // ============================================================
  // Initialise
  // ============================================================

  listBatches(new URLSearchParams(location.search).get('batch')).catch(
    error => message(error.message, true)
  );

})();