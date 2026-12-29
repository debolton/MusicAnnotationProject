const assert = require('node:assert/strict');
const fs = require('node:fs');
const test = require('node:test');
const vm = require('node:vm');

function setup(fetch, batch = '', timers = {setTimeout, clearTimeout}) {
  const elements = {};
  class Element {
    constructor() {
      this.value = '';
      this.children = [];
      this.handlers = {};
      this.style = {};
      this.classList = {add() {}, toggle() {}};
      this.parentElement = {classList: {add() {}}, append() {}, insertBefore() {}, clientWidth: 500};
    }
    addEventListener(name, callback) { this.handlers[name] = callback; }
    append(...children) { this.children.push(...children); }
    replaceChildren(...children) { this.children = children; this.value = children[0]?.value || ''; }
    add(child) { this.children.push(child); }
    closest() { return null; }
    getContext() {
      return {
        clearRect() {}, drawImage() {}, putImageData() {},
        getImageData: () => ({data: new Uint8ClampedArray(16)}),
        createImageData: () => ({data: new Uint8ClampedArray(16)})
      };
    }
    toBlob(callback) { callback({}); }
    fire(name) { return this.handlers[name]({currentTarget: this}); }
  }
  const document = {
    getElementById(id) { return elements[id] ||= new Element(); },
    createElement() { return new Element(); },
    addEventListener() {}
  };
  vm.runInNewContext(fs.readFileSync('app/static/paired-scan-ingestion/paired-scan-ingestion.js', 'utf8'), {
    document, fetch, URLSearchParams, location: {search: batch ? '?batch=' + batch : ''},
    Option: class { constructor(text, value) { this.text = text; this.value = value; } },
    Image: class { constructor() { this.naturalWidth = 2; this.naturalHeight = 2; } async decode() {} },
    FormData: class { append() {} },
    requestAnimationFrame: callback => callback(),
    confirm: () => true, ...timers, console
  });
  return elements;
}

const settle = () => new Promise(resolve => setImmediate(resolve));
const response = data => ({ok: true, json: async () => data});

test('batch selector sorts names while preserving IDs and excluding published batches', async () => {
  const ui = setup(async () => response({batches: [
    {batch_id: 'a', name: 'Winter', pages: 1, state: 'DRAFT'},
    {batch_id: 'b', name: 'summer', pages: 2, state: 'PREPARED'},
    {batch_id: 'c', name: 'Alpha', pages: 1, state: 'PUBLISHED'},
    {batch_id: 'd', name: 'Autumn', pages: 1, state: 'DRAFT'}
  ]}));
  await settle();
  assert.deepEqual(ui['psi-batches'].children.map(option => option.value), ['', 'd', 'b', 'a']);
});

test('shows readiness and keeps finish disabled while publishing or after deselection', async () => {
  const batches = [
    {batch_id: 'draft', name: 'Draft', pages: 2, state: 'DRAFT'},
    {batch_id: 'prepared', name: 'Prepared', pages: 1, state: 'PREPARED'}
  ];
  let finish;
  const ui = setup(async (url, options) => {
    if (url.endsWith('/batches')) return response({batches});
    if (url.endsWith('/finish')) return new Promise(resolve => { finish = resolve; });
    const id = url.split('/').pop();
    return response(id === 'draft'
      ? {batch_id: id, name: 'Draft', source_group: 'Group', state: 'DRAFT',
        pages: [{page: 'a', status: 'REVIEWED'}, {page: 'b', status: 'RESCUE_REQUIRED'}]}
      : {batch_id: id, name: 'Prepared', source_group: 'Group', state: 'PREPARED',
        pages: [{page: 'a', status: 'REVIEWED'}]});
  }, 'draft');
  await settle();
  assert.equal(ui['psi-finish'].disabled, true);
  assert.match(ui['psi-finish-status'].textContent, /1 of 2/);

  ui['psi-batches'].value = 'prepared';
  ui['psi-batches'].fire('change');
  await settle();
  assert.equal(ui['psi-finish'].disabled, false);
  assert.match(ui['psi-finish-status'].textContent, /prepared batch is ready/i);

  const pending = ui['psi-finish'].fire('click');
  await settle();
  assert.equal(ui['psi-finish'].disabled, true);
  ui['psi-batches'].value = '';
  ui['psi-batches'].fire('change');
  finish(response({state: 'PUBLISHED', pages: 1}));
  await pending;
  assert.equal(ui['psi-finish'].disabled, true);
  assert.match(ui['psi-finish-status'].textContent, /Select a batch/);
});

test('ignores a stale batch response after the selection changes', async () => {
  let resolveDraft;
  const ui = setup(async url => {
    if (url.endsWith('/batches')) return response({batches: [
      {batch_id: 'draft', name: 'Draft', pages: 1, state: 'DRAFT'},
      {batch_id: 'other', name: 'Other', pages: 1, state: 'DRAFT'}
    ]});
    if (url.endsWith('/draft')) return new Promise(resolve => { resolveDraft = resolve; });
    return response({batch_id: 'other', name: 'Other', source_group: 'Group', state: 'DRAFT',
      pages: [{page: 'a', status: 'NEEDS_REVIEW'}]});
  }, 'draft');
  await settle();
  ui['psi-batches'].value = 'other';
  ui['psi-batches'].fire('change');
  await settle();
  resolveDraft(response({batch_id: 'draft', name: 'Draft', source_group: 'Group', state: 'DRAFT',
    pages: [{page: 'a', status: 'REVIEWED'}]}));
  await settle();
  assert.match(ui['psi-summary'].textContent, /Other/);
  assert.equal(ui['psi-finish'].disabled, true);
});

test('refreshing the batch during mask approval preserves the page being reviewed', async () => {
  let approved = false;
  const ui = setup(async (url, options = {}) => {
    if (url.endsWith('/batches')) return response({batches: [
      {batch_id: 'draft', name: 'Draft', pages: 1, state: 'DRAFT'}
    ]});
    if (url.endsWith('/mask')) return response({mask_sha256: 'saved'});
    if (url.endsWith('/review')) {
      approved = true;
      return response({status: 'REVIEWED'});
    }
    return response({batch_id: 'draft', name: 'Draft', source_group: 'Group', state: 'DRAFT',
      pages: [{page: 'a', status: approved ? 'REVIEWED' : 'NEEDS_REVIEW',
        registration_review: {accepted: true}}]});
  }, 'draft');
  await settle();
  const review = ui['psi-rows'].children[0].children[3].children[0].children[0];
  await review.fire('click');
  await ui['psi-qa-approve'].fire('click');
  assert.equal(approved, true);
  assert.equal(ui['psi-qa'].hidden, true);
  assert.equal(ui['psi-finish'].disabled, false);
  assert.doesNotMatch(ui['psi-message']?.textContent || '', /saved and approved/);
});

test('registration badges distinguish pending, processed and failed pages', async () => {
  const ui = setup(async url => {
    if (url.endsWith('/batches')) return response({batches: [
      {batch_id: 'draft', name: 'Draft', pages: 5, state: 'DRAFT'}
    ]});
    return response({batch_id: 'draft', name: 'Draft', source_group: 'Group', state: 'DRAFT',
      pages: [
        {page: 'a', status: 'UPLOADED', registration: null},
        {page: 'b', status: 'REGISTRATION_REVIEW', registration: {automatic_gate: 'REVIEW'}},
        {page: 'c', status: 'TILED_PENDING', registration: {automatic_gate: 'FAIL'}},
        {page: 'd', status: 'FAILED_OTHER', registration: null},
        {page: 'e', status: 'REGISTRATION_FAILED', registration: {automatic_gate: 'FAIL'}}
      ]});
  }, 'draft');
  await settle();
  const badges = ui['psi-rows'].children.map(row => row.children[1].children[0]);
  assert.deepEqual(badges.map(badge => [badge.textContent, badge.className]), [
    ['Pending', 'psi-badge warn'], ['Processed', 'psi-badge ok'],
    ['Pending', 'psi-badge warn'], ['Failed', 'psi-badge fail'],
    ['Manual rescue needed', 'psi-badge fail']
  ]);
  const reviewBadges = ui['psi-rows'].children.map(row => row.children[2].children[0]);
  assert.deepEqual(reviewBadges.map(badge => badge.textContent), [
    'Uploaded', 'Registration review', 'Tiled pending', 'Failed other', 'Registration failed'
  ]);
  assert.deepEqual(ui['psi-rows'].children[4].children[3].children[0].children.map(button => button.textContent),
    ['Review', 'Try option 2', 'Option 3: manual rescue']);
});

test('mask approval failures remain visible in the review workspace', async () => {
  const ui = setup(async url => {
    if (url.endsWith('/batches')) return response({batches: [
      {batch_id: 'draft', name: 'Draft', pages: 1, state: 'DRAFT'}
    ]});
    if (url.endsWith('/mask')) return {ok: false, json: async () => ({detail: 'Save failed'})};
    return response({batch_id: 'draft', name: 'Draft', source_group: 'Group', state: 'DRAFT',
      pages: [{page: 'a', status: 'NEEDS_REVIEW', registration_review: {accepted: true}}]});
  }, 'draft');
  await settle();
  await ui['psi-rows'].children[0].children[3].children[0].children[0].fire('click');
  await ui['psi-qa-approve'].fire('click');
  assert.equal(ui['psi-message'].textContent, 'Save failed');
  assert.equal(ui['psi-qa'].hidden, false);
});

test('resume queues processing and polls until completion', async () => {
  let state = 'PAUSED';
  let timer;
  const timers = {
    setTimeout: callback => { timer = callback; return 1; },
    clearTimeout: () => { timer = null; }
  };
  const ui = setup(async (url, options = {}) => {
    if (url.endsWith('/batches')) return response({batches: [
      {batch_id: 'draft', name: 'Draft', pages: 1, state: 'DRAFT'}
    ]});
    if (url.endsWith('/resume')) {
      assert.equal(options.method, 'POST');
      state = 'QUEUED';
      return response({batch_id: 'draft', processing_state: state});
    }
    return response({batch_id: 'draft', name: 'Draft', source_group: 'Group', state: 'DRAFT',
      processing_state: state, statistics: {completed: state === 'COMPLETED' ? 1 : 0, total: 1},
      pages: [{page: 'a', status: state === 'COMPLETED' ? 'NEEDS_REVIEW' : 'UPLOADED'}]});
  }, 'draft', timers);
  await settle();
  assert.equal(ui['psi-resume'].hidden, false);
  await ui['psi-resume'].fire('click');
  assert.equal(ui['psi-message'].textContent, 'Processing requested.');
  assert.equal(ui['psi-resume'].hidden, true);
  assert.match(ui['psi-summary'].textContent, /queued \(0\/1 processed\)/);
  state = 'RUNNING';
  timer();
  await settle();
  assert.match(ui['psi-summary'].textContent, /running/);
  state = 'COMPLETED';
  timer();
  await settle();
  assert.match(ui['psi-summary'].textContent, /completed \(1\/1 processed\)/);
  assert.equal(timer, null);
});

test('switching batches cancels polling and ignores an earlier resume response', async () => {
  let resolveResume;
  let timer;
  const timers = {
    setTimeout: callback => { timer = callback; return 1; },
    clearTimeout: () => { timer = null; }
  };
  const ui = setup(async url => {
    if (url.endsWith('/batches')) return response({batches: [
      {batch_id: 'draft', name: 'Draft', pages: 1, state: 'DRAFT'},
      {batch_id: 'other', name: 'Other', pages: 1, state: 'DRAFT'}
    ]});
    if (url.endsWith('/resume')) return new Promise(resolve => { resolveResume = resolve; });
    const id = url.split('/').pop();
    return response({batch_id: id, name: id, source_group: 'Group', state: 'DRAFT',
      processing_state: id === 'other' ? 'RUNNING' : 'PAUSED',
      pages: [{page: 'a', status: 'UPLOADED'}]});
  }, 'draft', timers);
  await settle();
  const pending = ui['psi-resume'].fire('click');
  ui['psi-batches'].value = 'other';
  ui['psi-batches'].fire('change');
  await settle();
  assert.ok(timer);
  resolveResume(response({batch_id: 'draft', processing_state: 'QUEUED'}));
  await pending;
  assert.match(ui['psi-summary'].textContent, /other.*running/i);
  assert.notEqual(ui['psi-message']?.textContent, 'Processing requested.');
  ui['psi-batches'].value = '';
  ui['psi-batches'].fire('change');
  assert.equal(timer, null);
});

test('polling errors are visible and pending tiled work can be resumed', async () => {
  let state = 'PAUSED';
  let timer;
  const timers = {
    setTimeout: callback => { timer = callback; return 1; },
    clearTimeout: () => { timer = null; }
  };
  const ui = setup(async url => {
    if (url.endsWith('/batches')) return response({batches: [
      {batch_id: 'draft', name: 'Draft', pages: 1, state: 'DRAFT'}
    ]});
    if (url.endsWith('/resume')) {
      state = 'QUEUED';
      return response({processing_state: state});
    }
    if (state === 'FAILED_FETCH') throw new Error('Network unavailable');
    return response({batch_id: 'draft', name: 'Draft', source_group: 'Group', state: 'DRAFT',
      processing_state: state, pages: [{page: 'a', status: 'TILED_PENDING'}]});
  }, 'draft', timers);
  await settle();
  assert.equal(ui['psi-resume'].hidden, false);
  await ui['psi-resume'].fire('click');
  state = 'FAILED_FETCH';
  timer();
  await settle();
  assert.match(ui['psi-message'].textContent, /Network unavailable.*Refresh/);
  assert.equal(timer, null);
});
