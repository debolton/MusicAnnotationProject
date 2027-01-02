const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

function library() {
  const elements = {};
  const element = id => elements[id] ||= {
    value: '', disabled: false, textContent: '', innerHTML: '',
    open: false,
    close() { this.open = false; },
    showModal() { this.open = true; },
  };
  const context = vm.createContext({
    document: {getElementById: element},
    window: {addEventListener() {}},
    AppCommon: {esc: String, read: response => response.json()},
    setTimeout, clearTimeout,
  });
  const source = fs.readFileSync(
    path.join(__dirname, '../app/static/yolo-library/library.js'), 'utf8'
  );
  vm.runInContext(source.slice(0, source.lastIndexOf('bindEditorControls();')), context);
  vm.runInContext(`
    state = {revision: 'revision-123', items: [], totals: {}, pages: [{
      id: 'page-123', sample_id: 'page-123', preview_ready: true,
      tile_count: 2, items: [{id: 'tile-a'}, {id: 'tile-b'}]
    }]};
    activePage = state.pages[0];
    activePagePreviewReady = true;
  `, context);
  return {context, element, run: code => vm.runInContext(code, context)};
}

test('whole-page correction opens the shared editor with page identity', () => {
  const {run, element} = library();
  run('openReview = (id, page) => { active = page; }; correctSourcePage();');
  assert.equal(run('active.isPage'), true);
  assert.equal(run('active.id'), 'page-123');
  assert.equal(element('source-page-dialog').open, false);
});

test('page correction is disabled until preview loads and for protected pages', () => {
  const {run} = library();
  run('activePagePreviewReady = false; correctSourcePage();');
  assert.equal(run('active'), null);
  run('activePagePreviewReady = true; activePage.protected = true; correctSourcePage();');
  assert.equal(run('active'), null);
});

test('page correction cannot overwrite staged tile work', () => {
  const {run, element} = library();
  run("staged.set('tile-a', 'approved'); correctSourcePage();");
  assert.equal(run('active'), null);
  assert.match(element('library-status').textContent, /Save or discard/);
  assert.equal(run("staged.get('tile-a')"), 'approved');
});

test('staging a page mask retains page identity and blocks child decisions', () => {
  const {run} = library();
  run(`
    active = {...activePage, isPage: true};
    editor.mask = new Uint8ClampedArray([255]);
    editor.maskEdited = true;
    maskDataUrl = () => 'data:image/png;base64,example';
    stageMaskCorrection();
    state.pages = [];
    state.items = [{id: 'tile-a'}];
    cycle('tile-a');
  `);
  assert.equal(run("correctedMasks.get('page-123').page_id"), 'page-123');
  assert.equal(run("correctedMasks.get('page-123').item_id"), undefined);
  assert.equal(run("staged.has('tile-a')"), false);
  assert.equal(run('stagedRevision'), 'revision-123');
});

test('undo history is bounded by memory for whole-page masks', () => {
  const {run} = library();
  run(`
    editor.mask = new Uint8ClampedArray(8 * 1024 * 1024);
    for (let index = 0; index < 12; index++) snapshot();
  `);
  assert.equal(run('editor.history.length'), 8);
});

test('save sends page corrections separately in one atomic request', async () => {
  const {context, run} = library();
  const requests = [];
  context.fetch = async (url, options) => {
    if (url.endsWith('/save')) {
      requests.push(JSON.parse(options.body));
      return {json: async () => ({one_commit: true, commit_oid: 'commit-123'})};
    }
    return {json: async () => ({
      revision: 'commit-123', items: [], pages: [], totals: {},
    })};
  };
  run(`
    correctedMasks.set('page-123', {
      page_id: 'page-123', mask_png_base64: 'data:image/png;base64,example',
      reason: 'Page mask corrected', note: ''
    });
    rememberStagedRevision();
  `);
  await run('saveStagedDecisions()');
  assert.equal(requests.length, 1);
  assert.equal(requests[0].corrected_pages[0].page_id, 'page-123');
  assert.deepEqual(requests[0].corrected_masks, []);
  assert.equal(requests[0].expected_revision, 'revision-123');
  assert.equal(run('hasStagedWork()'), false);
});
