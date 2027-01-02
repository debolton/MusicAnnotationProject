const assert = require('node:assert/strict');
const fs = require('node:fs');
const test = require('node:test');
const vm = require('node:vm');

const settle = () => new Promise(resolve => setImmediate(resolve));
const response = data => ({ok: true, json: async () => data});

function setup(fetch) {
  const elements = {};
  class Element {
    constructor() { this.value = ''; this.checked = false; this.children = []; this.handlers = {}; this.style = {}; }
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
    if (url.endsWith('/premove-runs')) return response({runs: [
      {run_id: pr, state: 'completed', arm: 'b1', pprint_run_id: pp},
      {run_id: t1, state: 'completed', arm: 't1', pprint_run_id: pp}
    ]});
    if (url.endsWith('/n88-runs')) return response({runs: [{
      run_id: n88, model: 'N88', pprint_run_id: pp, premove_run_id: pr
    }]});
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
  assert.match(ui.status.textContent, /all three runs in a complete challenger pack/);
  assert.equal(submitted, undefined);
  ui['premove-run'].value = pr;
  ui['n88-run'].value = n88;
  await ui['start-job'].fire('submit');
  assert.deepEqual(submitted, {
    pages: [{lock_id: lock, page: 'Page1', source: 'Group A'}],
    pprint_run_id: pp, premove_run_id: pr, n88_run_id: n88, n88_baseline_run_id: null, advanced: false
  });
  ui['premove-run'].value = t1;
  ui.advanced.checked = true;
  ui['n88-baseline-run'].value = n88;
  await ui['start-job'].fire('submit');
  assert.equal(submitted.premove_run_id, t1);
  assert.equal(submitted.advanced, true);
  assert.equal(submitted.n88_baseline_run_id, n88);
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
  assert.ok(!choices.includes('C2_PREMOVE'));
  assert.ok(!choices.includes('C4_COMBINED'));
  assert.ok(!choices.includes('C3_N88'));
});

test('reports signed pixel differences and offers a challenger delta map', async () => {
  const job = '2'.repeat(32);
  const ui = setup(async url => {
    if (url.endsWith(`/jobs/${job}`)) return response({
      state: 'COMPLETE',
      summary: {challenger_models: {pprint_run_id: 'print'}}
    });
    if (url.endsWith('/pages')) return response({pages: [
      {id: 'page_000', source: 'Batch', page: 'Page1'}
    ]});
    if (url.endsWith('/challengers')) return response({rows: [{
      artifact_id: 'page_000', mode: 'B0',
      print_proxy_loss_rate: 0.03, annotation_proxy_removal_rate: 0.55,
      changed_vs_c0_pixels: 5, brighter_vs_c0_pixels: 1,
      darker_vs_c0_pixels: 4, net_intensity_delta_vs_c0: -10
    }, {
      artifact_id: 'page_000', mode: 'C0_INCUMBENTS',
      print_proxy_loss_rate: 0.02, annotation_proxy_removal_rate: 0.6
    }, {
      artifact_id: 'page_000', mode: 'C1_PPRINT',
      p_print_selection_threshold: 1, p_remove_probability_threshold: 0.995,
      n88_cleanup_threshold: 0.995, print_proxy_loss_rate: 0.01,
      annotation_proxy_removal_rate: 0.75, changed_from_observed: 120,
      changed_vs_c0_pixels: 3, brighter_vs_c0_pixels: 2,
      darker_vs_c0_pixels: 1, net_intensity_delta_vs_c0: 10
    }, {
      artifact_id: 'page_000', mode: 'C2_PREMOVE',
      print_proxy_loss_rate: 0.03, annotation_proxy_removal_rate: 0.55
    }, {
      artifact_id: 'page_000', mode: 'C3_N88',
      print_proxy_loss_rate: 0.01, annotation_proxy_removal_rate: 0.55
    }, {
      artifact_id: 'page_000', mode: 'C4_COMBINED',
      print_proxy_loss_rate: 0.02, annotation_proxy_removal_rate: 0.6
    }, {
      artifact_id: 'page_000', mode: 'C5_TEST',
      print_proxy_loss_rate: null, annotation_proxy_removal_rate: 0.6
    }]});
    return response({jobs: []});
  });
  await settle();
  ui['job-id'].value = job;
  await ui['open-job'].fire('click');
  await settle();
  ui['page-select'].value = 'page_000';
  await ui['page-select'].fire('change');
  const report = ui['challenger-metrics'];
  const textOf = element => [element.textContent || '', ...(element.children || []).map(textOf)].join(' ');
  const text = textOf(report);
  assert.match(text, /Changed from observed/);
  assert.match(text, /Proxy assessment vs C0/);
  assert.match(text, /Green means “Better”/);
  assert.match(text, /Brighter vs C0/);
  assert.match(text, /Darker vs C0/);
  assert.match(text, /Net intensity/);
  assert.match(text, /lower print proxy loss and higher annotation proxy removal are better/);
  assert.match(text, /Page proxy comparison against current production \(C0\)/);
  assert.match(text, /not adjudicated quality scores/);
  const tableRows = report.children[2].children;
  assert.equal(tableRows[1].children[6].textContent, 'Worse');
  assert.equal(tableRows[2].children[6].textContent, 'Baseline');
  assert.equal(tableRows[3].children[6].textContent, 'Better');
  assert.equal(tableRows[3].children[6].className, 'proxy-better');
  assert.equal(tableRows[4].children[6].textContent, 'Worse');
  assert.equal(tableRows[5].children[6].textContent, 'Mixed');
  assert.equal(tableRows[6].children[6].textContent, 'No change');
  assert.equal(tableRows[7].children[6].textContent, 'Incomplete');
  assert.ok(ui.overlay.children.some(option => option.value === 'C1_PPRINT_DELTA'));
});
