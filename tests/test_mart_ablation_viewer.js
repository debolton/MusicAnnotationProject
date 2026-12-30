const assert = require('node:assert/strict');
const fs = require('node:fs');
const test = require('node:test');
const vm = require('node:vm');

const settle = () => new Promise(resolve => setImmediate(resolve));
const response = data => ({ok: true, json: async () => data});

function setup(fetch) {
  const elements = {};
  class Element {
    constructor() { this.value = ''; this.children = []; this.handlers = {}; this.style = {}; }
    addEventListener(name, callback) { (this.handlers[name] ||= []).push(callback); }
    replaceChildren(...children) { this.children = children; this.value = children[0]?.value || ''; }
    add(child) { this.children.push(child); }
    append(...children) { this.children.push(...children); }
    dispatchEvent(event) { for (const callback of this.handlers[event.type] || []) callback(event); }
    async fire(name) {
      for (const callback of this.handlers[name] || []) await callback({preventDefault() {}});
    }
  }
  vm.runInNewContext(fs.readFileSync('app/static/mart-ablation-viewer.js', 'utf8'), {
    document: {getElementById: id => elements[id] ||= new Element(), createElement: () => new Element()},
    Option: class { constructor(text, value) { this.text = text; this.value = value; } },
    Event: class { constructor(type) { this.type = type; } },
    fetch, setTimeout, clearTimeout
  });
  return elements;
}

test('selects published page and optional models without typing identifiers', async () => {
  const lock = 'a'.repeat(64), pp = 'b'.repeat(64), pr = 'c'.repeat(64), n88 = 'd'.repeat(64), t1 = '9'.repeat(64);
  let submitted;
  const ui = setup(async (url, options) => {
    if (url.endsWith('/sources')) return response({releases: [
      {lock_id: lock, name: 'Winter'}, {lock_id: 'e'.repeat(64), name: 'autumn'}
    ]});
    if (url.includes('/inspect?')) return response({pages: [
      {page: 'Page2', source_group: 'Group B', approved: true},
      {page: 'Page1', source_group: 'Group A', approved: true},
      {page: 'Unapproved', source_group: 'Group C', approved: false}
    ]});
    if (url.endsWith('/final-runs')) return response({runs: [
      {run_id: pp, status: 'FINAL_DEVELOPMENT_SCORED'},
      {run_id: 'f'.repeat(64), status: 'FINAL_NO_FEASIBLE_THRESHOLD'}
    ]});
    if (url.endsWith('/premove-training/runs')) return response({runs: [
      {run_id: pr, state: 'completed', arm: 'b1'}, {run_id: t1, state: 'completed', arm: 't1'},
      {run_id: 'f'.repeat(64), state: 'running'}
    ]});
    if (url.endsWith('/n88-runs')) return response({runs: [{run_id: n88, model: 'N88'}]});
    if (url.endsWith('/jobs') && options?.method === 'POST') {
      submitted = JSON.parse(options.body);
      return response({job_id: '1'.repeat(32)});
    }
    if (url.endsWith('/jobs')) return response({jobs: [{job_id: '1'.repeat(32), state: 'QUEUED', page: 'Page1', source: 'Group A'}]});
    return response({state: 'COMPLETE'});
  });
  await settle();
  assert.deepEqual(ui.lock.children.map(x => x.value), ['', 'e'.repeat(64), lock]);
  assert.deepEqual(ui['pprint-run'].children.map(x => x.value), ['', pp]);
  assert.deepEqual(ui['premove-run'].children.map(x => x.value), ['', pr, t1]);
  assert.match(ui['premove-run'].children.find(x => x.value === pr).text, /b1/);
  assert.match(ui['premove-run'].children.find(x => x.value === t1).text, /t1/);
  ui.lock.value = lock;
  await ui.lock.fire('change');
  assert.deepEqual(ui.page.children.map(x => x.value), ['', 'Page1', 'Page2']);
  ui.page.value = 'Page1';
  ui['pprint-run'].value = pp;
  await ui['start-job'].fire('submit');
  assert.deepEqual(submitted, {
    pages: [{lock_id: lock, page: 'Page1', source: 'Group A'}],
    pprint_run_id: pp, premove_run_id: null, n88_run_id: null
  });
  ui['premove-run'].value = pr;
  ui['n88-run'].value = n88;
  await ui['start-job'].fire('submit');
  assert.deepEqual(submitted, {
    pages: [{lock_id: lock, page: 'Page1', source: 'Group A'}],
    pprint_run_id: pp, premove_run_id: pr, n88_run_id: n88
  });
  ui['premove-run'].value = t1;
  await ui['start-job'].fire('submit');
  assert.equal(submitted.premove_run_id, t1);
  assert.equal(ui['job-id'].value, '1'.repeat(32));
});

test('ignores stale page responses and reports independent inventory failures', async () => {
  let resolveFirst;
  const ui = setup(async url => {
    if (url.endsWith('/sources')) return response({releases: []});
    if (url.includes('lock_id=first')) return new Promise(resolve => { resolveFirst = resolve; });
    if (url.includes('lock_id=second')) return response({pages: [{page: 'New', source_group: 'B', approved: true}]});
    if (url.endsWith('/final-runs')) return {ok: false, status: 503, json: async () => ({detail: 'Unavailable'})};
    return response({runs: [], jobs: []});
  });
  await settle();
  assert.match(ui['selection-status'].textContent, /Print detection models: Unavailable/);
  ui.lock.value = 'first';
  const first = ui.lock.fire('change');
  ui.lock.value = 'second';
  await ui.lock.fire('change');
  resolveFirst(response({pages: [{page: 'Old', source_group: 'A', approved: true}]}));
  await first;
  assert.deepEqual(ui.page.children.map(x => x.value), ['', 'New']);
});

test('shows replay failures and only selected challenger variants', async () => {
  const job = '1'.repeat(32);
  const ui = setup(async url => {
    if (url.endsWith(`/jobs/${job}`)) return response({
      state: 'NOT_VALIDATED', summary: {
        challenger_models: {pprint_run_id: 'print', premove_run_id: 'remove', premove_arm: 'b1', pprint_threshold: 1},
        challenger_failures: [{source: 'Batch', page: 'Page6', error: 'Feature mismatch'}]
      }
    });
    if (url.endsWith('/pages')) return response({pages: [{id: 'page_000', source: 'Batch', page: 'Page6'}]});
    if (url.endsWith('/challengers')) return response({rows: []});
    return response({releases: [], runs: [], jobs: []});
  });
  await settle();
  ui['job-id'].value = job;
  await ui['open-job'].fire('click');
  await settle();
  assert.match(ui.warning.textContent, /Challenger Batch \/ Page6: Feature mismatch/);
  assert.match(ui.warning.textContent, /contextual cleanup incumbent/);
  assert.doesNotMatch(ui.warning.textContent, /undefined/);
  const choices = ui.overlay.children.map(item => item.value);
  assert.ok(choices.includes('C2_PREMOVE'));
  assert.ok(choices.includes('C4_COMBINED'));
  assert.ok(!choices.includes('C3_N88'));
});
