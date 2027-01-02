'use strict';

const api = '/api/training-library';

/* ============================================================
   Application state
   ============================================================ */

let state = {
  revision: null,
  items: [],
  pages: [],
  returned: 0,
  totals: {}
};

let active = null;
let activePage = null;
let activePagePreviewReady = false;

const staged = new Map();
const stagedPages = new Map();
const stagedPageTiles = new Map();
const correctedMasks = new Map();
const cardNodes = new Map();

window.correctedMasks = correctedMasks;

const $ = id => document.getElementById(id);

let stagedRevision = null;
let saveBusy = false;
let loadSequence = 0;
let searchTimer = null;

/* ============================================================
   General helpers
   ============================================================ */

const {read, esc} = AppCommon;

function displayFilename(path) {
  const clean = String(path || '')
    .split('/')
    .filter(Boolean)
    .pop();

  return clean || 'Unknown file';
}

function truncateSource(value) {
  const source = String(value || '').trim();

  return source.length <= 8
    ? source
    : `${source.slice(0, 5)}...`;
}

function revisionToken() {
  return encodeURIComponent(
    state.revision || 'unversioned'
  );
}

function fileUrl(path) {
  if (!path) return '';

  return (
    `${api}/file` +
    `?path=${encodeURIComponent(path)}` +
    `&revision=${revisionToken()}`
  );
}

function overlayUrl(item) {
  if (item.has_overlay) {
    return (
      `${api}/items/${encodeURIComponent(item.id)}` +
      `/annotated-preview` +
      `?alpha=.48` +
      `&revision=${revisionToken()}`
    );
  }

  return fileUrl(item.image_path);
}

function maskUrl(item) {
  return (
    `${api}/items/${encodeURIComponent(item.id)}` +
    `/mask-preview` +
    `?revision=${revisionToken()}`
  );
}

function msg(text) {
  const node = $('library-status');

  if (node) {
    node.textContent = text;
  }
}

function newRequestId() {
  if (globalThis.crypto?.randomUUID) {
    return crypto.randomUUID();
  }

  return (
    `review-${Date.now()}-` +
    Math.random().toString(16).slice(2)
  );
}

function hasStagedWork() {
  return staged.size > 0 || stagedPages.size > 0 || correctedMasks.size > 0;
}

function clearStagedWork() {
  staged.clear();
  stagedPages.clear();
  stagedPageTiles.clear();
  correctedMasks.clear();
  stagedRevision = null;
}

function rememberStagedRevision() {
  if (!hasStagedWork()) {
    stagedRevision = null;
    return;
  }

  if (stagedRevision === null) {
    stagedRevision = state.revision;
  }
}

function stagedRevisionMatches() {
  return (
    !hasStagedWork() ||
    stagedRevision === state.revision
  );
}

/* ============================================================
   Library loading
   ============================================================ */

async function load() {
  const sequence = ++loadSequence;

  const limit =
    $('library-limit')?.value || '50';

  const status =
    $('library-filter')?.value || 'all';

  const query =
    $('library-search')?.value?.trim() || '';

  msg(`Loading first ${limit} matching items from HF…`);

  try {
    const [nextState, pageState] = await Promise.all([
      read(await fetch(
        `${api}/items` +
        `?limit=${encodeURIComponent(limit)}` +
        `&status=${encodeURIComponent(status)}` +
        `&q=${encodeURIComponent(query)}`,
        {
          cache: 'no-store'
        }
      )),
      read(await fetch(
        `${api}/source-pages` +
        `?limit=${encodeURIComponent(limit)}` +
        `&status=${encodeURIComponent($('page-filter')?.value || 'all')}` +
        `&q=${encodeURIComponent(query)}`,
        {cache: 'no-store'}
      ))
    ]);

    // Ignore stale responses from earlier searches.
    if (sequence !== loadSequence) {
      return;
    }

    if (pageState.revision !== nextState.revision) {
      throw new Error('The repository changed while whole-page QA was loading. Refresh and try again.');
    }

    // Never silently discard staged corrections.
    if (
      hasStagedWork() &&
      stagedRevision !== nextState.revision
    ) {
      msg(
        'The Hugging Face revision has changed. ' +
        'Your staged work is retained, but saving is blocked ' +
        'until the revision conflict is resolved. ' +
        'Do not discard the corrections.'
      );

      updateSummary();
      return;
    }

    state = {...nextState, pages: pageState.pages || [], pageTotals: pageState.totals || {}};

    renderGrid();
    renderPageGrid();
    updateSummary();

    msg(
      `Loaded ` +
      `${pageState.returned ?? state.pages.length} page(s) ` +
      `from ${pageState.total_pages ?? 'the'} ` +
      `total at revision ${state.revision || 'unknown'}.` +
      (
        hasStagedWork()
          ? ' Unsaved staged work has been preserved.'
          : ''
      )
    );

  } catch (error) {
    if (sequence !== loadSequence) {
      return;
    }

    msg(
      `Training library unavailable: ${error.message}`
    );
  }
}

function sourcePagePreviewUrl(page) {
  return `${api}/source-pages/${encodeURIComponent(page.id)}/preview` +
    `?revision=${revisionToken()}`;
}

function sourcePageMarkup(page) {
  const status = page.protected ? 'protected' : page.status;
  const shownStatus = correctedMasks.has(page.id) ? 'corrected' : stagedPages.get(page.id) || status;
  return `
    <article class="training-card source-page-card" data-page-id="${esc(page.id)}">
      <div class="training-card__imagewrap">
        ${page.preview_ready ? `<img loading="lazy" src="${esc(sourcePagePreviewUrl(page))}"
          alt="Whole-page annotation preview for ${esc(page.sample_id || page.id)}">
        <p class="training-card__issue" hidden>Whole-page preview could not be loaded. Refresh and check the page's source images and masks.</p>` : ''}
      </div>
      <div class="training-card__body">
        <div class="training-card__path" title="${esc(page.sample_id || page.id)}">
          ${esc(page.sample_id || displayFilename(page.items?.[0]?.image_path))}
        </div>
        <div class="training-card__meta">
          ${Number(page.tile_count) || 0} training tile(s)
          ${page.source_group ? ` · ${esc(page.source_group)}` : ''}
        </div>
        <div class="training-card__actions">
          <span class="status-pill status-pill--${esc(shownStatus)}">
            ${esc(String(shownStatus).replaceAll('_', ' '))}
          </span>
          <button type="button" data-action="review-page"
            class="training-card__review" ${page.protected || !page.preview_ready ? 'disabled' : ''}>
            Review whole page
          </button>
        </div>
        ${page.protected ? '<p class="protected-warning">Protected evidence cannot be re-approved.</p>' : ''}
        ${!page.preview_ready ? `<p class="training-card__issue">Whole page cannot be safely composed; page provenance, tile coordinates or expected tile coverage is incomplete${page.expected_tile_count ? ` (${page.tile_count} of ${page.expected_tile_count} tiles found)` : ''}.</p>` : ''}
      </div>
    </article>
  `;
}

function renderPageGrid() {
  const grid = $('source-page-grid');
  if (!grid) return;
  grid.innerHTML = state.pages.map(sourcePageMarkup).join('');
  grid.querySelectorAll('img').forEach(image => {
    image.addEventListener('error', () => {
      image.nextElementSibling.hidden = false;
      image.remove();
    }, {once: true});
  });
  grid.onclick = event => {
    const button = event.target.closest('button[data-action="review-page"]');
    if (!button) return;
    const card = button.closest('[data-page-id]');
    const page = state.pages.find(candidate => candidate.id === card?.dataset.pageId);
    if (page) openSourcePage(page);
  };
}

function openSourcePage(page) {
  activePage = page;
  const dialog = $('source-page-dialog');
  const image = $('source-page-preview');
  const details = $('source-page-details');
  if (!dialog || !image) {
    msg('Whole-page review dialog is missing from the page.');
    return;
  }
  activePagePreviewReady = false;
  $('approve-source-page').disabled = true;
  $('quarantine-source-page').disabled = true;
  $('correct-source-page').disabled = true;
  $('source-page-title').textContent = page.sample_id || page.id;
  image.alt = `Whole-page image and mask for ${page.sample_id || page.id}`;
  image.src = sourcePagePreviewUrl(page);
  image.onload = () => {
    activePagePreviewReady = true;
    details.textContent = `${image.naturalWidth} × ${image.naturalHeight} pixels · ${page.tile_count} training tiles`;
    $('approve-source-page').disabled = page.protected;
    $('quarantine-source-page').disabled = page.protected;
    $('correct-source-page').disabled = page.protected;
  };
  image.onerror = () => {
    activePagePreviewReady = false;
    details.textContent = 'Whole-page preview could not be composed.';
  };
  dialog.showModal();
}

function stagePageDisposition(status) {
  if (!activePage || activePage.protected || saveBusy) return;
  if (!activePagePreviewReady) {
    msg('Page review is disabled until the complete image and mask preview has loaded.');
    return;
  }
  if (!stagedRevisionMatches()) {
    msg('The staged revision does not match the current library. Resolve the conflict before changing decisions.');
    return;
  }
  if (correctedMasks.has(activePage.id) || pageHasTileWork(activePage)) {
    msg('This page has staged corrections or tile decisions. Save or discard them before staging a page decision.');
    return;
  }
  stagedPages.set(activePage.id, status);
  stagedPageTiles.set(activePage.id, activePage.items.map(item => item.id));
  rememberStagedRevision();
  renderPageGrid();
  updateSummary();
  $('source-page-dialog').close();
  msg(`Whole page staged for ${status}. Its tile records will be updated when you save.`);
}
window.stagePageDisposition = stagePageDisposition;

function pageHasTileWork(page) {
  return page.items.some(item => staged.has(item.id) || correctedMasks.has(item.id));
}

function tileHasStagedPage(id) {
  return [...stagedPageTiles.values()].some(ids => ids.includes(id));
}

function correctSourcePage() {
  if (!activePage || activePage.protected || !activePagePreviewReady || saveBusy) return;
  if (pageHasTileWork(activePage) || stagedPages.has(activePage.id)) {
    msg('Save or discard this page’s staged decisions before correcting the whole page.');
    return;
  }
  $('source-page-dialog').close();
  openReview(activePage.id, {...activePage, isPage: true});
}
window.correctSourcePage = correctSourcePage;

/* ============================================================
   Card rendering
   ============================================================ */

function issueMarkup(issue) {
  const text = String(issue || '').trim();

  if (
    !text ||
    text.toLowerCase() === 'unreviewed'
  ) {
    return '';
  }

  return `
    <p class="training-card__issue">
      ${esc(text)}
    </p>
  `;
}

function cardMarkup(item) {
  const protectedWarning = item.protected
    ? `
      <p class="protected-warning">
        Protected evidence: excluded from batch decisions.
      </p>
    `
    : '';

  return `
    <article
      class="training-card"
      data-item-id="${esc(item.id)}"
    >
      <div class="training-card__imagewrap">
        <img
          loading="lazy"
          src="${esc(overlayUrl(item))}"
          alt="${esc(item.image_path)}"
          data-fallback-src="${esc(fileUrl(item.image_path))}"
        >
      </div>

      <div class="training-card__body">
        <div
          class="training-card__path"
          title="${esc(item.image_path)}"
        >
          ${esc(displayFilename(item.image_path))}
        </div>

        <div class="training-card__meta">
          <span
            title="${esc(item.source_group)}"
            class="training-card__source"
          >
            ${esc(truncateSource(item.source_group))}
          </span>

          · ${esc(item.role)}
        </div>

        <div class="training-card__actions">
          <span
            class="status-pill status-pill--${esc(item.status)}"
            data-role="status"
          >
            ${esc(
              (item.status || 'needs_review')
                .replaceAll('_', ' ')
            )}
          </span>

          <button
            type="button"
            data-action="review"
            class="training-card__review"
          >
            Review
          </button>
        </div>

        ${issueMarkup(item.issue)}
        ${protectedWarning}
      </div>
    </article>
  `;
}

function renderGrid() {
  const grid = $('library-grid');

  if (!grid) return;
  if (!$('tile-records')?.open) {
    grid.innerHTML = '';
    cardNodes.clear();
    return;
  }

  grid.innerHTML =
    state.items.map(cardMarkup).join('');

  cardNodes.clear();

  grid
    .querySelectorAll('.training-card')
    .forEach(card => {
      cardNodes.set(
        card.dataset.itemId,
        card
      );
    });

  grid
    .querySelectorAll(
      '.training-card__imagewrap img'
    )
    .forEach(image => {
      image.addEventListener(
        'error',
        () => {
          const fallback =
            image.dataset.fallbackSrc;

          if (
            fallback &&
            image.src !== fallback
          ) {
            image.src = fallback;
          }
        },
        { once: true }
      );
    });

  grid.onclick = event => {
    const button =
      event.target.closest(
        'button[data-action]'
      );

    if (!button) return;

    const card =
      button.closest('.training-card');

    if (!card) return;

    const id = card.dataset.itemId;

    if (button.dataset.action === 'review') {
      openReview(id);
    }
  };

  // Restore visual indicators for staged work.
  for (const id of cardNodes.keys()) {
    updateCardState(id);
  }
}

/* ============================================================
   Review disposition
   ============================================================ */

function cycle(id) {
  const item =
    state.items.find(candidate =>
      candidate.id === id
    );

  if (!item || item.protected) {
    msg(
      'Protected regression/independent evidence ' +
      'cannot be batch-disposed.'
    );

    return;
  }

  if (saveBusy) return;
  if (tileHasStagedPage(id)) {
    msg('Save or discard the staged whole-page review before changing a child tile.');
    return;
  }

  if (!stagedRevisionMatches()) {
    msg(
      'The staged revision does not match the current library. ' +
      'Resolve the conflict before changing decisions.'
    );
    return;
  }

  const current = staged.get(id);

  if (!current) {
    staged.set(id, 'approved');
  } else if (current === 'approved') {
    staged.set(id, 'quarantined');
  } else {
    staged.delete(id);
  }

  rememberStagedRevision();

  updateCardState(id);
  updateSummary();
}

function updateCardState(id) {
  const item =
    state.items.find(candidate =>
      candidate.id === id
    );

  const card = cardNodes.get(id);

  if (!item || !card) return;

  const disposition = staged.get(id);
  const corrected = correctedMasks.has(id);

  const stateName =
    corrected || disposition === 'approved'
      ? 'approved'
      : disposition === 'quarantined'
        ? 'quarantined'
        : 'neutral';

  card.classList.toggle(
    'is-staged-approve',
    stateName === 'approved'
  );

  card.classList.toggle(
    'is-staged-reject',
    stateName === 'quarantined'
  );

  const check =
    card.querySelector('.tri-check');

  if (check) {
    check.className =
      `tri-check tri-check--${stateName}`;

    check.textContent =
      stateName === 'approved'
        ? '✓'
        : stateName === 'quarantined'
          ? '×'
          : '';
  }

  const badge =
    card.querySelector(
      '[data-role="status"]'
    );

  if (badge) {
    const badgeState =
      stateName === 'neutral'
        ? item.status
        : stateName;

    badge.className =
      `status-pill status-pill--${badgeState}`;

    badge.textContent =
      corrected
        ? 'STAGED CORRECTION'
        : disposition === 'approved'
          ? 'STAGED APPROVAL'
          : disposition === 'quarantined'
            ? 'STAGED QUARANTINE'
            : (
              item.status || 'needs_review'
            ).replaceAll('_', ' ');
  }
}

function updateSummary() {
  const values = [...staged.values()];

  const approved = values.filter(
    value => value === 'approved'
  ).length;

  const quarantined = values.filter(
    value => value === 'quarantined'
  ).length;
  const pageValues = [...stagedPages.values()];
  const approvedPages = pageValues.filter(value => value === 'approved').length;
  const quarantinedPages = pageValues.filter(value => value === 'quarantined').length;

  if ($('staged-count')) {
    $('staged-count').textContent =
      `${approved} approval(s), ` +
      `${quarantined} quarantine(s), ` +
      `${approvedPages} whole-page approval(s), ` +
      `${quarantinedPages} whole-page quarantine(s), ` +
      `${correctedMasks.size} corrected mask(s) staged`;
  }

  if ($('save-staged')) {
    $('save-staged').disabled =
      saveBusy ||
      !hasStagedWork() ||
      !stagedRevisionMatches();
  }

  if ($('count-all')) {
    $('count-all').textContent =
      state.pageTotals?.all ??
      0;
  }

  if ($('count-review')) {
    $('count-review').textContent =
      state.pageTotals?.needs_review ?? 0;
  }

  if ($('count-approved')) {
    $('count-approved').textContent =
      state.pageTotals?.approved ?? 0;
  }

  if ($('count-quarantined')) {
    $('count-quarantined').textContent =
      state.pageTotals?.quarantined ?? 0;
  }
}

/* ============================================================
   Mask editor state
   ============================================================ */

const editor = {
  canvas: null,
  ctx: null,

  image: null,
  mask: null,
  original: null,
  overlay: null,
  overlayPixels: null,
  maskSource: null,

  history: [],
  future: [],

  tool: 'paint',
  brush: 18,
  opacity: 0.48,

  zoom: 1,
  panX: 0,
  panY: 0,

  mode: 'idle',
  last: null,
  lastPoint: null,

  boundCanvas: null,
  observedStage: null,
  resizeObserver: null,
  resizeTimer: null,

  displayWidth: 0,
  displayHeight: 0,

  loadToken: 0,

  maskEdited: false,
  loading: false
};

const EDITOR_DEFAULTS = Object.freeze({
  tool: 'paint',
  brush: 18,
  opacityPercent: 48,
  zoom: 1,
  panX: 0,
  panY: 0
});

const EDITOR_LAYOUT_MINIMUM = Object.freeze({
  width: 300,
  height: 180
});

/* ============================================================
   Mask dirty-state tracking

   A mask is edited only when its current pixels differ
   from the original loaded mask.
   ============================================================ */

function masksEqual(first, second) {
  if (!first || !second) {
    return false;
  }

  if (first.length !== second.length) {
    return false;
  }

  for (
    let index = 0;
    index < first.length;
    index += 1
  ) {
    if (first[index] !== second[index]) {
      return false;
    }
  }

  return true;
}

function refreshMaskEditedState() {
  editor.maskEdited =
    !!editor.mask &&
    !!editor.original &&
    !masksEqual(
      editor.mask,
      editor.original
    );

  updateStageCorrectionButton();

  return editor.maskEdited;
}

/* ============================================================
   Layout ownership
   ============================================================ */

function applyEditorLayoutContract() {
  const dialog = $('review-dialog');

  const layout =
    dialog?.querySelector(
      '.mask-editor-layout'
    );

  const body =
    dialog?.querySelector(
      '.mask-editor-dialog__body'
    );

  const wrapper =
    dialog?.querySelector(
      '.mask-editor-stage-wrap'
    );

  const stage =
    $('mask-editor-stage');

  if (
    !dialog ||
    !layout ||
    !body ||
    !wrapper ||
    !stage
  ) {
    throw new Error(
      'Mask editor dialog markup is incomplete.'
    );
  }

  const geometryProperties = [
    'position',
    'inset',
    'top',
    'right',
    'bottom',
    'left',
    'display',
    'flex',
    'flex-direction',
    'width',
    'height',
    'min-width',
    'min-height',
    'max-width',
    'max-height',
    'margin',
    'padding',
    'overflow',
    'box-sizing'
  ];

  for (
    const element of [
      dialog,
      layout,
      body,
      wrapper,
      stage
    ]
  ) {
    for (const property of geometryProperties) {
      element.style.removeProperty(property);
    }

    if (
      !element.getAttribute('style')?.trim()
    ) {
      element.removeAttribute('style');
    }
  }
}

/* ============================================================
   Editor controls and status
   ============================================================ */

function resetEditorControls() {
  editor.tool = EDITOR_DEFAULTS.tool;
  editor.brush = EDITOR_DEFAULTS.brush;

  editor.opacity =
    EDITOR_DEFAULTS.opacityPercent / 100;

  editor.zoom = EDITOR_DEFAULTS.zoom;
  editor.panX = EDITOR_DEFAULTS.panX;
  editor.panY = EDITOR_DEFAULTS.panY;

  editor.mode = 'idle';
  editor.last = null;
  editor.lastPoint = null;

  for (
    const id of [
      'mask-paint',
      'mask-erase',
      'mask-pan'
    ]
  ) {
    $(id)?.classList.toggle(
      'is-active',
      id === 'mask-paint'
    );
  }

  if ($('mask-brush')) {
    $('mask-brush').value =
      String(EDITOR_DEFAULTS.brush);
  }

  if ($('mask-brush-value')) {
    $('mask-brush-value').textContent =
      `${EDITOR_DEFAULTS.brush}px`;
  }

  if ($('mask-zoom-value')) {
    $('mask-zoom-value').textContent =
      '100%';
  }

  updateEditorButtons();
}

function setEditorError(message = '') {
  const box = $('mask-editor-error');

  if (!box) return;

  box.textContent = message;
  box.hidden = !message;
}

function setEditorNotice(message = '') {
  const box = $('mask-editor-notice');

  if (!box) return;

  box.textContent = message;
  box.hidden = !message;
}

function maskHasPixels() {
  return (
    !!editor.mask &&
    editor.mask.some(Boolean)
  );
}

function updateStageCorrectionButton(
  busy = editor.loading
) {
  const button =
    $('stage-mask-correction');

  if (!button) return;

  button.disabled =
    busy ||
    !editor.mask ||
    !editor.maskEdited ||
    !!active?.protected ||
    saveBusy ||
    !stagedRevisionMatches();
}

function setEditorBusy(
  busy,
  text = ''
) {
  editor.loading = busy;

  const loading =
    $('mask-editor-loading');

  if (loading) {
    loading.hidden = !busy;

    loading.textContent =
      text ||
      'Loading image and mask…';
  }

  updateStageCorrectionButton(busy);
}

function editorRasterSize() {
  if (!editor.image) {
    return {
      width: 0,
      height: 0
    };
  }

  return {
    width: editor.image.naturalWidth,
    height: editor.image.naturalHeight
  };
}

/* ============================================================
   Layout validation
   ============================================================ */

function editorStageRect() {
  const stage =
    $('mask-editor-stage');

  if (!stage) {
    throw new Error(
      'Mask editor stage is missing from the page.'
    );
  }

  return stage.getBoundingClientRect();
}

function stageIsUsable(rect) {
  return (
    Number.isFinite(rect.width) &&
    Number.isFinite(rect.height) &&
    rect.width >=
      EDITOR_LAYOUT_MINIMUM.width &&
    rect.height >=
      EDITOR_LAYOUT_MINIMUM.height
  );
}

function waitForEditorLayout(
  callback,
  token,
  attempt = 0
) {
  const dialog =
    $('review-dialog');

  if (
    token !== editor.loadToken ||
    !dialog?.open
  ) {
    return;
  }

  applyEditorLayoutContract();

  void dialog.offsetHeight;

  const rect = editorStageRect();

  if (stageIsUsable(rect)) {
    callback(rect);
    return;
  }

  if (attempt >= 60) {
    setEditorBusy(false);

    setEditorError(
      'The editor did not receive a usable review area. ' +
      `The stage measured ` +
      `${Math.round(rect.width)} × ` +
      `${Math.round(rect.height)} px.`
    );

    return;
  }

  requestAnimationFrame(() => {
    waitForEditorLayout(
      callback,
      token,
      attempt + 1
    );
  });
}

/* ============================================================
   Canvas initialisation and resizing
   ============================================================ */

function ensureEditorCanvas() {
  const canvas =
    $('mask-editor-canvas');

  const stage =
    $('mask-editor-stage');

  if (!canvas || !stage) {
    throw new Error(
      'Mask editor markup is missing from the page.'
    );
  }

  editor.canvas = canvas;

  editor.ctx = canvas.getContext(
    '2d',
    {
      willReadFrequently: true
    }
  );

  if (!editor.ctx) {
    throw new Error(
      'This browser could not create the mask-editing canvas.'
    );
  }

  if (editor.boundCanvas !== canvas) {
    bindCanvasEvents(canvas);
  }

  if (
    editor.resizeObserver &&
    editor.observedStage !== stage
  ) {
    editor.resizeObserver.disconnect();
    editor.resizeObserver = null;
    editor.observedStage = null;
  }

  if (!editor.resizeObserver) {
    editor.resizeObserver =
      new ResizeObserver(entries => {
        if (
          !$('review-dialog')?.open ||
          !editor.image
        ) {
          return;
        }

        const entry =
          entries.find(candidate =>
            candidate.target === stage
          );

        if (!entry) return;

        const nextWidth =
          Math.floor(
            entry.contentRect.width
          );

        const nextHeight =
          Math.floor(
            entry.contentRect.height
          );

        if (
          nextWidth === editor.displayWidth &&
          nextHeight === editor.displayHeight
        ) {
          return;
        }

        clearTimeout(editor.resizeTimer);

        editor.resizeTimer =
          setTimeout(() => {
            if (
              resizeDisplayCanvas() &&
              editor.image
            ) {
              fitEditor();
            }
          }, 50);
      });

    editor.resizeObserver.observe(stage);
    editor.observedStage = stage;
  }
}

function resizeDisplayCanvas() {
  const stage =
    $('mask-editor-stage');

  if (
    !stage ||
    !editor.canvas ||
    !editor.ctx
  ) {
    return false;
  }

  const rect =
    stage.getBoundingClientRect();

  const cssWidth =
    Math.floor(rect.width);

  const cssHeight =
    Math.floor(rect.height);

  if (
    cssWidth < 100 ||
    cssHeight < 100
  ) {
    return false;
  }

  const ratio = Math.max(
    1,
    window.devicePixelRatio || 1
  );

  const pixelWidth =
    Math.max(
      1,
      Math.floor(cssWidth * ratio)
    );

  const pixelHeight =
    Math.max(
      1,
      Math.floor(cssHeight * ratio)
    );

  if (
    editor.canvas.width !== pixelWidth ||
    editor.canvas.height !== pixelHeight
  ) {
    editor.canvas.width = pixelWidth;
    editor.canvas.height = pixelHeight;
  }

  editor.canvas.style.width =
    `${cssWidth}px`;

  editor.canvas.style.height =
    `${cssHeight}px`;

  editor.displayWidth = cssWidth;
  editor.displayHeight = cssHeight;

  editor.ctx.setTransform(
    ratio,
    0,
    0,
    ratio,
    0,
    0
  );

  drawEditor();

  return true;
}

/* ============================================================
   Editor history and zoom
   ============================================================ */

function snapshot() {
  if (!editor.mask) return;

  editor.history.push(
    new Uint8ClampedArray(editor.mask)
  );

  const historyLimit = Math.max(1, Math.min(40,
    Math.floor(64 * 1024 * 1024 / editor.mask.length)));
  while (editor.history.length > historyLimit) {
    editor.history.shift();
  }

  editor.future.length = 0;

  updateEditorButtons();
}

function updateEditorButtons() {
  if ($('mask-undo')) {
    $('mask-undo').disabled =
      !editor.history.length;
  }

  if ($('mask-redo')) {
    $('mask-redo').disabled =
      !editor.future.length;
  }
}

function updateZoomLabel() {
  if ($('mask-zoom-value')) {
    $('mask-zoom-value').textContent =
      `${Math.round(editor.zoom * 100)}%`;
  }
}

function fitEditor() {
  const stage =
    $('mask-editor-stage');

  if (!stage || !editor.image) {
    return false;
  }

  const rect =
    stage.getBoundingClientRect();

  if (
    rect.width < 100 ||
    rect.height < 100
  ) {
    return false;
  }

  const availableWidth =
    Math.max(1, rect.width - 24);

  const availableHeight =
    Math.max(1, rect.height - 24);

  editor.zoom = Math.max(
    0.02,
    Math.min(
      availableWidth /
        editor.image.naturalWidth,

      availableHeight /
        editor.image.naturalHeight
    )
  );

  editor.panX =
    (
      rect.width -
      editor.image.naturalWidth *
        editor.zoom
    ) / 2;

  editor.panY =
    (
      rect.height -
      editor.image.naturalHeight *
        editor.zoom
    ) / 2;

  updateZoomLabel();
  drawEditor();

  return true;
}

function setZoom(
  next,
  anchorX,
  anchorY
) {
  if (
    !editor.image ||
    !editor.canvas
  ) {
    return;
  }

  const oldZoom = editor.zoom;

  const value = Math.max(
    0.02,
    Math.min(12, next)
  );

  const rect =
    editor.canvas.getBoundingClientRect();

  const x =
    anchorX ?? rect.width / 2;

  const y =
    anchorY ?? rect.height / 2;

  editor.panX =
    x -
    (x - editor.panX) *
    (value / oldZoom);

  editor.panY =
    y -
    (y - editor.panY) *
    (value / oldZoom);

  editor.zoom = value;

  updateZoomLabel();
  drawEditor();
}

/* ============================================================
   Drawing
   ============================================================ */

function drawEditor() {
  if (
    !editor.ctx ||
    !editor.canvas
  ) {
    return;
  }

  const ratio = Math.max(
    1,
    window.devicePixelRatio || 1
  );

  const width =
    editor.canvas.width / ratio;

  const height =
    editor.canvas.height / ratio;

  const ctx = editor.ctx;

  ctx.save();

  ctx.setTransform(
    ratio,
    0,
    0,
    ratio,
    0,
    0
  );

  ctx.clearRect(
    0,
    0,
    width,
    height
  );

  ctx.fillStyle = '#d9dde2';

  ctx.fillRect(
    0,
    0,
    width,
    height
  );

  if (
    !editor.image ||
    !editor.mask
  ) {
    ctx.restore();
    return;
  }

  ctx.translate(
    editor.panX,
    editor.panY
  );

  ctx.scale(
    editor.zoom,
    editor.zoom
  );

  ctx.drawImage(
    editor.image,
    0,
    0
  );

  const {
    width: rasterWidth,
    height: rasterHeight
  } = editorRasterSize();

  const overlay =
    editor.overlay || document.createElement('canvas');

  if (!editor.overlay) {
    overlay.width = rasterWidth;
    overlay.height = rasterHeight;
    editor.overlay = overlay;
  }

  const overlayContext =
    overlay.getContext('2d');

  if (!overlayContext) {
    ctx.restore();

    setEditorError(
      'The browser could not create the mask overlay.'
    );

    return;
  }

  const pixels =
    editor.overlayPixels || overlayContext.createImageData(
      rasterWidth,
      rasterHeight
    );
  editor.overlayPixels = pixels;
  pixels.data.fill(0);

  const alpha =
    Math.round(editor.opacity * 255);

  for (
    let index = 0;
    index < editor.mask.length;
    index += 1
  ) {
    if (!editor.mask[index]) {
      continue;
    }

    const pixelIndex = index * 4;

    pixels.data[pixelIndex] = 255;
    pixels.data[pixelIndex + 1] = 0;
    pixels.data[pixelIndex + 2] = 0;
    pixels.data[pixelIndex + 3] = alpha;
  }

  overlayContext.putImageData(
    pixels,
    0,
    0
  );

  ctx.drawImage(
    overlay,
    0,
    0
  );

  ctx.restore();
}

/* ============================================================
   Mask painting
   ============================================================ */

function imagePoint(event) {
  const rect =
    editor.canvas.getBoundingClientRect();

  return {
    x:
      (
        event.clientX -
        rect.left -
        editor.panX
      ) / editor.zoom,

    y:
      (
        event.clientY -
        rect.top -
        editor.panY
      ) / editor.zoom
  };
}

function paintAt(point) {
  const {
    width,
    height
  } = editorRasterSize();

  if (
    !width ||
    !height ||
    !editor.mask
  ) {
    return;
  }

  const radius = Math.max(
    1,
    editor.brush / 2
  );

  const value =
    editor.tool === 'paint'
      ? 255
      : 0;

  const x0 = Math.max(
    0,
    Math.floor(point.x - radius)
  );

  const x1 = Math.min(
    width - 1,
    Math.ceil(point.x + radius)
  );

  const y0 = Math.max(
    0,
    Math.floor(point.y - radius)
  );

  const y1 = Math.min(
    height - 1,
    Math.ceil(point.y + radius)
  );

  let changed = false;

  for (
    let y = y0;
    y <= y1;
    y += 1
  ) {
    for (
      let x = x0;
      x <= x1;
      x += 1
    ) {
      const distanceSquared =
        (x - point.x) ** 2 +
        (y - point.y) ** 2;

      if (
        distanceSquared <=
        radius ** 2
      ) {
        const index =
          y * width + x;

        if (editor.mask[index] !== value) {
          editor.mask[index] = value;
          changed = true;
        }
      }
    }
  }

  if (changed) {
    refreshMaskEditedState();
  }
}

function paintStroke(start, end) {
  if (!start || !end) return;

  const distance = Math.hypot(
    end.x - start.x,
    end.y - start.y
  );

  const steps = Math.max(
    1,
    Math.ceil(
      distance /
      Math.max(
        1,
        editor.brush / 4
      )
    )
  );

  for (
    let index = 0;
    index <= steps;
    index += 1
  ) {
    paintAt({
      x:
        start.x +
        (
          end.x - start.x
        ) *
        index /
        steps,

      y:
        start.y +
        (
          end.y - start.y
        ) *
        index /
        steps
    });
  }

  drawEditor();
}

/* ============================================================
   Canvas events
   ============================================================ */

function bindCanvasEvents(canvas) {
  editor.boundCanvas = canvas;

  canvas.addEventListener(
    'contextmenu',
    event => {
      event.preventDefault();
    }
  );

  canvas.addEventListener(
    'pointerdown',
    event => {
      if (
        !editor.mask ||
        active?.protected ||
        editor.loading
      ) {
        return;
      }

      event.preventDefault();

      canvas.setPointerCapture(
        event.pointerId
      );

      const pan =
        event.button === 1 ||
        event.button === 2 ||
        event.shiftKey ||
        editor.tool === 'pan';

      editor.mode =
        pan ? 'pan' : 'draw';

      editor.last = {
        clientX: event.clientX,
        clientY: event.clientY
      };

      if (!pan) {
        snapshot();

        const point =
          imagePoint(event);

        paintAt(point);

        editor.lastPoint = point;

        drawEditor();
      }

      canvas.classList.toggle(
        'is-panning',
        pan
      );
    }
  );

  canvas.addEventListener(
    'pointermove',
    event => {
      if (editor.mode === 'pan') {
        if (!editor.last) return;

        editor.panX +=
          event.clientX -
          editor.last.clientX;

        editor.panY +=
          event.clientY -
          editor.last.clientY;

        editor.last = {
          clientX: event.clientX,
          clientY: event.clientY
        };

        drawEditor();

      } else if (
        editor.mode === 'draw'
      ) {
        const point =
          imagePoint(event);

        paintStroke(
          editor.lastPoint,
          point
        );

        editor.lastPoint = point;
      }
    }
  );

  const finish = event => {
    editor.mode = 'idle';
    editor.last = null;
    editor.lastPoint = null;

    canvas.classList.remove(
      'is-panning'
    );

    if (
      event?.pointerId != null &&
      canvas.hasPointerCapture(
        event.pointerId
      )
    ) {
      canvas.releasePointerCapture(
        event.pointerId
      );
    }
  };

  canvas.addEventListener(
    'pointerup',
    finish
  );

  canvas.addEventListener(
    'pointercancel',
    finish
  );

  canvas.addEventListener(
    'pointerleave',
    event => {
      if (editor.mode === 'draw') {
        finish(event);
      }
    }
  );

  canvas.addEventListener(
    'wheel',
    event => {
      if (!editor.image) return;

      event.preventDefault();

      const rect =
        canvas.getBoundingClientRect();

      setZoom(
        editor.zoom *
        (
          event.deltaY < 0
            ? 1.12
            : 0.89
        ),

        event.clientX - rect.left,
        event.clientY - rect.top
      );
    },
    {
      passive: false
    }
  );
}

/* ============================================================
   Image and mask loading
   ============================================================ */

function loadImage(src) {
  return new Promise(
    (resolve, reject) => {
      const image = new Image();

      image.onload = () =>
        resolve(image);

      image.onerror = () =>
        reject(
          new Error(
            'The server did not return a readable image.'
          )
        );

      image.src = src;
    }
  );
}

async function loadMaskImage(src) {
  const response = await fetch(
    src,
    {
      cache: 'no-store'
    }
  );

  if (!response.ok) {
    let detail = '';

    try {
      const body =
        await response.json();

      detail = body.detail
        ? `: ${body.detail}`
        : '';

    } catch {
      detail = '';
    }

    throw new Error(
      `Mask endpoint failed ` +
      `(${response.status})${detail}`
    );
  }

  const source =
    response.headers.get(
      'X-Mask-Source'
    ) || 'unknown';

  const blob =
    await response.blob();

  const objectUrl =
    URL.createObjectURL(blob);

  try {
    return {
      image:
        await loadImage(objectUrl),

      source
    };

  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

/* ============================================================
   Editor initialisation
   ============================================================ */

async function initialiseEditor(
  item,
  token
) {
  setEditorError('');
  setEditorNotice('');

  setEditorBusy(
    true,
    'Loading training image and current mask…'
  );

  try {
    ensureEditorCanvas();

    if (!resizeDisplayCanvas()) {
      throw new Error(
        'The editor stage has not been allocated a usable size.'
      );
    }

    const [
      image,
      maskResult
    ] = await Promise.all([
      loadImage(
        item.isPage ? `${sourcePagePreviewUrl(item)}&view=image` : fileUrl(item.image_path)
      ),

      correctedMasks.has(item.id)
        ? loadImage(correctedMasks.get(item.id).mask_png_base64)
            .then(image => ({image, source: 'staged_mask'}))
        : loadMaskImage(
            item.isPage ? `${sourcePagePreviewUrl(item)}&view=mask` : maskUrl(item)
          )
    ]);

    if (
      token !== editor.loadToken ||
      !$('review-dialog')?.open
    ) {
      return;
    }

    editor.image = image;
    editor.maskSource =
      maskResult.source;

    const maskImage =
      maskResult.image;

    const raster =
      document.createElement('canvas');

    raster.width =
      image.naturalWidth;

    raster.height =
      image.naturalHeight;

    const rasterContext =
      raster.getContext(
        '2d',
        {
          willReadFrequently: true
        }
      );

    if (!rasterContext) {
      throw new Error(
        'The browser could not rasterise the mask.'
      );
    }

    rasterContext.imageSmoothingEnabled =
      false;

    rasterContext.drawImage(
      maskImage,
      0,
      0,
      raster.width,
      raster.height
    );

    const rgba =
      rasterContext
        .getImageData(
          0,
          0,
          raster.width,
          raster.height
        )
        .data;

    editor.mask =
      new Uint8ClampedArray(
        raster.width *
        raster.height
      );

    for (
      let index = 0;
      index < editor.mask.length;
      index += 1
    ) {
      const rgbaIndex =
        index * 4;

      editor.mask[index] =
        (
          rgba[rgbaIndex] ||
          rgba[rgbaIndex + 1] ||
          rgba[rgbaIndex + 2]
        ) > 127
          ? 255
          : 0;
    }

    editor.original =
      new Uint8ClampedArray(
        editor.mask
      );

    editor.history = [];
    editor.future = [];
    editor.maskEdited = false;

    updateEditorButtons();

    setEditorBusy(false);

    if (!resizeDisplayCanvas()) {
      throw new Error(
        'The editor stage collapsed after the image was loaded.'
      );
    }

    if (
      editor.maskSource === 'blank' ||
      !maskHasPixels()
    ) {
      setEditorNotice(
        'No existing mask is saved for this item. ' +
        'Paint the annotation area to create a new mask.'
      );

      const reason =
        $('review-reason');

      if (
        reason &&
        (
          !reason.value ||
          reason.value === 'Unreviewed'
        )
      ) {
        reason.value =
          'Mask created from blank';
      }

    } else if (
      editor.maskSource ===
      'yolo_label'
    ) {
      setEditorNotice(
        'Editing the current annotation segmentation mask.'
      );
    }

    refreshMaskEditedState();

    if (!fitEditor()) {
      throw new Error(
        'The editor received no usable area for fitting the page.'
      );
    }

  } catch (error) {
    if (
      token !== editor.loadToken
    ) {
      return;
    }

    editor.image = null;
    editor.mask = null;
    editor.original = null;
    editor.overlay = null;
    editor.overlayPixels = null;
    editor.maskEdited = false;

    drawEditor();

    setEditorBusy(false);
    setEditorNotice('');

    setEditorError(
      'Mask could not be loaded. ' +
      'Correction is disabled. ' +
      error.message
    );
  }
}

/* ============================================================
   Open and close editor
   ============================================================ */

function reviewDisplayTitle(path) {
  const parts =
    String(path || '')
      .split('/')
      .filter(Boolean);

  if (parts.length <= 2) {
    return path || 'Review / correct';
  }

  const filename =
    parts.at(-1);

  const parent =
    parts.at(-2);

  return `${parent}/${filename}`;
}

async function openReview(id, sourcePage = null) {
  const item =
    sourcePage || state.items.find(candidate =>
      candidate.id === id
    );

  if (!item) return;
  if (!item.isPage && tileHasStagedPage(id)) {
    msg('Save or discard the staged whole-page review before correcting a child tile.');
    return;
  }

  if (
    active &&
    editor.maskEdited &&
    $('review-dialog')?.open
  ) {
    msg(
      'Stage or discard the current mask correction ' +
      'before opening another page.'
    );

    return;
  }

  const dialog =
    $('review-dialog');

  if (!dialog) {
    msg(
      'Mask editor dialog is missing from the page.'
    );
    return;
  }

  active = item;

  const title =
    $('review-title');

  if (title) {
    title.textContent =
      item.isPage ? (item.sample_id || item.id) : reviewDisplayTitle(item.image_path);

    title.title =
      item.image_path || '';
  }

  if ($('review-reason')) {
    $('review-reason').value =
      item.issue ||
      'Mask corrected';
  }

  if ($('review-note')) {
    $('review-note').value = '';
  }

  resetEditorControls();

  editor.maskSource = null;
  editor.image = null;
  editor.mask = null;
  editor.original = null;
  editor.maskEdited = false;

  editor.history = [];
  editor.future = [];

  editor.displayWidth = 0;
  editor.displayHeight = 0;

  setEditorError('');
  setEditorNotice('');

  setEditorBusy(
    true,
    'Preparing mask editor…'
  );

  try {
    applyEditorLayoutContract();

    if (!dialog.open) {
      dialog.showModal();
    }

    applyEditorLayoutContract();

    const token =
      ++editor.loadToken;

    requestAnimationFrame(() => {
      waitForEditorLayout(
        () => {
          initialiseEditor(
            item,
            token
          );
        },
        token
      );
    });

  } catch (error) {
    setEditorBusy(false);
    setEditorError(error.message);
  }
}

window.openReview = openReview;

/* ============================================================
   Mask serialisation
   ============================================================ */

function maskDataUrl() {
  const {
    width,
    height
  } = editorRasterSize();

  if (
    !width ||
    !height ||
    !editor.mask
  ) {
    throw new Error(
      'No editable mask is loaded.'
    );
  }

  const canvas =
    document.createElement('canvas');

  canvas.width = width;
  canvas.height = height;

  const context =
    canvas.getContext('2d');

  if (!context) {
    throw new Error(
      'The browser could not serialise the mask.'
    );
  }

  const imageData =
    context.createImageData(
      width,
      height
    );

  for (
    let index = 0;
    index < editor.mask.length;
    index += 1
  ) {
    const value =
      editor.mask[index];

    const pixelIndex =
      index * 4;

    imageData.data[pixelIndex] =
      value;

    imageData.data[pixelIndex + 1] =
      value;

    imageData.data[pixelIndex + 2] =
      value;

    imageData.data[pixelIndex + 3] =
      255;
  }

  context.putImageData(
    imageData,
    0,
    0
  );

  return canvas.toDataURL(
    'image/png'
  );
}

/* ============================================================
   Stage corrected mask
   ============================================================ */

function stageMaskCorrection() {
  if (
    !active ||
    !editor.mask ||
    !editor.maskEdited ||
    active.protected ||
    editor.loading ||
    saveBusy
  ) {
    return;
  }

  if (!stagedRevisionMatches()) {
    setEditorError(
      'The library revision has changed. ' +
      'This correction cannot be staged against stale evidence.'
    );

    return;
  }

  try {
    const correction = {
      ...(active.isPage ? {page_id: active.id} : {item_id: active.id}),

      mask_png_base64:
        maskDataUrl(),

      reason:
        $('review-reason')
          ?.value
          ?.trim() ||
        'Mask corrected',

      note:
        $('review-note')
          ?.value
          ?.trim() ||
        '',

      mask_path:
        active.mask_path || null
    };

    correctedMasks.set(
      active.id,
      correction
    );

    rememberStagedRevision();

  } catch (error) {
    setEditorError(
      `Mask could not be staged. ${error.message}`
    );

    return;
  }

  staged.delete(active.id);
  if (active.isPage) {
    stagedPageTiles.set(active.id, active.items.map(item => item.id));
  }

  updateCardState(active.id);
  if (active.isPage) renderPageGrid();
  updateSummary();

  $('review-dialog').close();

  msg(
    'Corrected mask staged locally. ' +
    'It will join the next atomic Save.'
  );
}

/* ============================================================
   Editor button bindings
   ============================================================ */

function bindEditorControls() {
  const bindings = [
    [
      'mask-paint',
      () => {
        editor.tool = 'paint';
      }
    ],
    [
      'mask-erase',
      () => {
        editor.tool = 'erase';
      }
    ],
    [
      'mask-pan',
      () => {
        editor.tool = 'pan';
      }
    ],
    [
      'mask-fit',
      () => {
        fitEditor();
      }
    ],
    [
      'mask-zoom-in',
      () => {
        setZoom(
          editor.zoom * 1.25
        );
      }
    ],
    [
      'mask-zoom-out',
      () => {
        setZoom(
          editor.zoom / 1.25
        );
      }
    ],
    [
      'mask-undo',
      () => {
        if (!editor.history.length) {
          return;
        }

        editor.future.push(
          new Uint8ClampedArray(
            editor.mask
          )
        );

        editor.mask =
          editor.history.pop();

        refreshMaskEditedState();

        drawEditor();
        updateEditorButtons();
      }
    ],
    [
      'mask-redo',
      () => {
        if (!editor.future.length) {
          return;
        }

        editor.history.push(
          new Uint8ClampedArray(
            editor.mask
          )
        );

        editor.mask =
          editor.future.pop();

        refreshMaskEditedState();

        drawEditor();
        updateEditorButtons();
      }
    ],
    [
      'mask-reset',
      () => {
        if (!editor.original) {
          return;
        }

        snapshot();

        editor.mask =
          new Uint8ClampedArray(
            editor.original
          );

        refreshMaskEditedState();

        drawEditor();
        updateEditorButtons();
      }
    ]
  ];

  for (
    const [id, handler]
    of bindings
  ) {
    const button = $(id);

    if (!button) continue;

    button.onclick = () => {
      handler();

      if (
        [
          'mask-paint',
          'mask-erase',
          'mask-pan'
        ].includes(id)
      ) {
        for (
          const key of [
            'mask-paint',
            'mask-erase',
            'mask-pan'
          ]
        ) {
          $(key)?.classList.toggle(
            'is-active',
            key === id
          );
        }
      }
    };
  }

  if ($('mask-brush')) {
    $('mask-brush').oninput =
      event => {
        editor.brush =
          Number(
            event.target.value
          );

        if ($('mask-brush-value')) {
          $('mask-brush-value').textContent =
            `${editor.brush}px`;
        }
      };
  }

  if ($('stage-mask-correction')) {
    $('stage-mask-correction').onclick =
      stageMaskCorrection;
  }

  const dialog = $('review-dialog');

  // Warn before closing an editor containing unstaged edits.
  dialog?.addEventListener(
    'cancel',
    event => {
      if (!editor.maskEdited) {
        return;
      }

      const discard = window.confirm(
        'Discard the unstaged mask edits for this page?'
      );

      if (!discard) {
        event.preventDefault();
      }
    }
  );

  dialog?.addEventListener(
    'close',
    () => {
      editor.loadToken += 1;

      editor.mode = 'idle';
      editor.last = null;
      editor.lastPoint = null;

      editor.displayWidth = 0;
      editor.displayHeight = 0;

      clearTimeout(editor.resizeTimer);

      editor.canvas?.classList.remove(
        'is-panning'
      );

      editor.maskEdited = false;
      editor.loading = false;

      setEditorError('');
      setEditorNotice('');
      setEditorBusy(false);
    }
  );

  window.addEventListener(
    'resize',
    () => {
      if (
        !$('review-dialog')?.open
      ) {
        return;
      }

      requestAnimationFrame(() => {
        requestAnimationFrame(() => {
          if (
            editor.image &&
            resizeDisplayCanvas()
          ) {
            fitEditor();
          }
        });
      });
    }
  );
}

/* ============================================================
   Atomic save
   ============================================================ */

async function saveStagedDecisions() {
  if (saveBusy || !hasStagedWork()) {
    return;
  }

  if (!stagedRevisionMatches()) {
    msg(
      'Save blocked: the staged work belongs to a different ' +
      'Hugging Face revision. No changes were committed.'
    );

    return;
  }

  const approveIds = [];
  const quarantineIds = [];

  for (
    const [id, disposition]
    of staged
  ) {
    if (disposition === 'approved') {
      approveIds.push(id);

    } else if (
      disposition === 'quarantined'
    ) {
      quarantineIds.push(id);
    }
  }

  const correctedMaskValues =
    [...correctedMasks.values()].filter(correction => correction.item_id);
  const correctedPageValues =
    [...correctedMasks.values()].filter(correction => correction.page_id);
  const approvePages = [...stagedPages]
    .filter(([, status]) => status === 'approved')
    .map(([id]) => id);
  const quarantinePages = [...stagedPages]
    .filter(([, status]) => status === 'quarantined')
    .map(([id]) => id);

  if (
    !approveIds.length &&
    !quarantineIds.length &&
    !approvePages.length &&
    !quarantinePages.length &&
    !correctedPageValues.length &&
    !correctedMaskValues.length
  ) {
    return;
  }

  const requestId =
    newRequestId();

  saveBusy = true;
  updateSummary();

  msg(
    `Saving one HF commit: ` +
    `${approveIds.length} approval(s), ` +
    `${quarantineIds.length} quarantine(s), ` +
    `${approvePages.length} whole-page approval(s), ` +
    `${quarantinePages.length} whole-page quarantine(s), ` +
    `${correctedPageValues.length} corrected page(s), ` +
    `${correctedMaskValues.length} corrected mask(s)…`
  );

  try {
    const result = await read(
      await fetch(
        `${api}/save`,
        {
          method: 'POST',

          headers: {
            'Content-Type':
              'application/json',

            'Idempotency-Key':
              requestId
          },

          body: JSON.stringify({
            approve_ids:
              approveIds,

            quarantine_ids:
              quarantineIds,

            approve_pages:
              approvePages,

            quarantine_pages:
              quarantinePages,

            corrected_masks:
              correctedMaskValues,

            corrected_pages:
              correctedPageValues,

            expected_revision:
              stagedRevision ?? state.revision,

            note:
              'Staged on training-library screen',

            request_id:
              requestId
          })
        }
      )
    );

    if (
      result.one_commit !== true ||
      !result.commit_oid
    ) {
      throw new Error(
        'Server did not confirm ' +
        'one-commit save semantics.'
      );
    }

    clearStagedWork();

    msg(
      `Saved as one HF commit ` +
      `${result.commit_oid}. ` +
      `Refreshing…`
    );

    await load();

  } catch (error) {
    msg(
      `Save failed. Staged work retained: ` +
      error.message
    );

  } finally {
    saveBusy = false;
    updateSummary();
  }
}

/* ============================================================
   Clear staged work
   ============================================================ */

function clearStagedDecisions() {
  if (saveBusy) {
    return;
  }

  if (hasStagedWork()) {
    const confirmed = window.confirm(
      'Discard all staged approvals, quarantines and ' +
      'corrected masks? Nothing will be saved to Hugging Face.'
    );

    if (!confirmed) {
      return;
    }
  }

  clearStagedWork();

  for (
    const id of cardNodes.keys()
  ) {
    updateCardState(id);
  }
  renderPageGrid();

  updateSummary();

  msg(
    'Staged work cleared. ' +
    'No HF changes made.'
  );
}

/* ============================================================
   Search and filter bindings
   ============================================================ */

function bindLibraryControls() {
  if ($('tile-records')) {
    $('tile-records').ontoggle = renderGrid;
  }
  if ($('save-staged')) {
    $('save-staged').onclick =
      saveStagedDecisions;
  }

  if ($('clear-staged')) {
    $('clear-staged').onclick =
      clearStagedDecisions;
  }

  if ($('library-search')) {
    $('library-search').oninput =
      () => {
        clearTimeout(searchTimer);

        searchTimer = setTimeout(
          load,
          350
        );
      };
  }

  if ($('library-filter')) {
    $('library-filter').onchange =
      load;
  }

  if ($('page-filter')) {
    $('page-filter').onchange = load;
  }

  if ($('library-limit')) {
    $('library-limit').onchange =
      load;
  }

  if ($('library-refresh')) {
    $('library-refresh').onclick =
      load;
  }
}

/* ============================================================
   Browser navigation protection
   ============================================================ */

window.addEventListener(
  'beforeunload',
  event => {
    if (
      !hasStagedWork() &&
      !editor.maskEdited
    ) {
      return;
    }

    event.preventDefault();
    event.returnValue = '';
  }
);

/* ============================================================
   Start
   ============================================================ */

bindEditorControls();
bindLibraryControls();

resetEditorControls();
updateSummary();

load();