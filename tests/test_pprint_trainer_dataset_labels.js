const assert = require('node:assert/strict');
const fs = require('node:fs');
const test = require('node:test');
const vm = require('node:vm');

function runWithCommon(source, sandbox) {
  const context = vm.createContext(sandbox);
  vm.runInContext(fs.readFileSync('app/static/common.js', 'utf8'), context);
  vm.runInContext(source, context);
}

class Element {
  constructor(tagName = '') {
    this.tagName = tagName;
    this.children = [];
    this.handlers = {};
    this.checked = false;
    this.value = '';
    this.textContent = '';
  }
  addEventListener(name, handler) { this.handlers[name] = handler; }
  add(item) { this.children.push(item); }
  setAttribute(name, value) { this[name] = value; }
  append(...items) { this.children.push(...items); }
  replaceChildren(...items) { this.children = items; }
}

test('trainer shows batch and page names and preserves dataset IDs in checkbox values', async () => {
  const elements = new Map();
  const getElement = id => {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  };
  const firstId = 'a'.repeat(64);
  const secondId = 'b'.repeat(64);
  const thirdId = 'c'.repeat(64);
  const fourthId = 'd'.repeat(64);
  const fifthId = 'e'.repeat(64);
  const datasetDetails = [
    {dataset_id: firstId, batch_name: ' Winter scans ', pages: ['Page Alpha'],
      source_group_intended_uses: {alpha: 'pprint_final_cnn'}},
    {dataset_id: secondId, batch_name: 'Winter scans', pages: ['Page Alpha'],
      source_group_intended_uses: {beta: 'pprint_final_cnn'}},
    {dataset_id: thirdId, batch_name: 'Summer scans', pages: ['Page Alpha', 'Page Beta', 'Page Gamma', 'Page Delta'],
      source_group_intended_uses: {gamma: 'pprint_calibration'}},
    {dataset_id: fourthId, pages: ['Historical page']},
    {dataset_id: fifthId, batch_name: ' ', pages: []}
  ];
  const document = {
    getElementById: getElement,
    createElement: tagName => new Element(tagName),
    createTextNode: text => ({textContent: text}),
    querySelectorAll: selector => {
      if (selector.startsWith('#dataset-list input')) {
        return getElement('dataset-list').children.flatMap(label =>
          label.children.filter(child => child.tagName === 'input')
        );
      }
      return [];
    }
  };

  runWithCommon(
    fs.readFileSync('app/static/pprint-training/pprint_training.js', 'utf8'),
    {
      document,
      window: {dispatchEvent() {}},
      Event,
      Option: class {
        constructor(text, value) { this.text = text; this.value = value; }
      },
      fetch: async url => ({
        ok: true,
        json: async () => url.endsWith('/datasets')
          ? {datasets: [firstId, secondId, thirdId, fourthId, fifthId], dataset_details: datasetDetails, excluded: 0}
          : {cohorts: [], runs: []}
      }),
      localStorage: {getItem: () => null, setItem() {}},
      setInterval: () => 1,
      clearInterval() {},
      confirm: () => true,
      prompt: () => ''
    }
  );

  await new Promise(resolve => setTimeout(resolve, 0));

  const labels = getElement('dataset-list').children;
  assert.deepEqual(
    labels.map(label => label.children[1].textContent),
    [`Purpose unspecified · Dataset ${fifthId.slice(0, 8)}`,
      'Purpose unspecified · Historical page',
      'Summer scans · P-print calibration · Page Alpha, Page Beta, Page Gamma +1 more',
      `Winter scans · P-print Final CNN · Page Alpha · ${firstId.slice(-8)}`,
      `Winter scans · P-print Final CNN · Page Alpha · ${secondId.slice(-8)}`,
    ]
  );
  assert.deepEqual(
    labels.map(label => label.children[0].value),
    [fifthId, fourthId, thirdId, firstId, secondId]
  );
});

test('historical source groups require explicit confirmation before saving', async () => {
  const elements = new Map(), requests = [];
  const get = id => {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  };
  const id = 'a'.repeat(64);
  runWithCommon(fs.readFileSync('app/static/pprint-training/pprint_training.js', 'utf8'), {
    document: {
      getElementById: get, createElement: tag => new Element(tag),
      createTextNode: text => ({textContent: text}), querySelectorAll: () => []
    },
    window: {dispatchEvent() {}}, Event,
    Option: class { constructor(text, value) { this.text = text; this.value = value; } },
    fetch: async (url, options) => {
      requests.push([url, options]);
      return {ok: true, json: async () => url.endsWith('/datasets')
        ? {datasets: [id], dataset_details: [{dataset_id: id, pages: ['Page'],
            undesignated_source_groups: ['historic']}]}
        : {cohorts: [], runs: []}};
    },
    localStorage: {getItem: () => null, setItem() {}},
    setInterval: () => 1, clearInterval() {}, confirm: () => true, prompt: () => ''
  });
  await new Promise(resolve => setTimeout(resolve, 0));
  const container = get('dataset-list').children[1];
  const select = container.children[1], button = container.children[2];
  await button.handlers.click();
  assert.match(get('dataset-status').textContent, /Select an intended use/);
  select.value = 'pprint_comparison';
  await button.handlers.click();
  const request = requests.find(([url]) => url.endsWith('/source-designation'));
  assert.deepEqual(JSON.parse(request[1].body), {
    source_group_intended_uses: {historic: 'pprint_comparison'}
  });
});

test('p_print resumes an interrupted final model directly from saved runs', async () => {
  const elements = new Map(), requests = [], saved = new Map();
  const get = id => {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  };
  const runId = 'a'.repeat(64), jobId = 'b'.repeat(64), cohortId = 'c'.repeat(64);
  runWithCommon(fs.readFileSync('app/static/pprint-training/pprint_training.js', 'utf8'), {
    document: {
      getElementById: get, createElement: tag => new Element(tag),
      createTextNode: text => ({textContent: text}), querySelectorAll: () => []
    },
    window: {dispatchEvent() {}}, Event,
    Option: class { constructor(text, value) { this.text = text; this.value = value; } },
    fetch: async (url, options) => {
      requests.push([url, options]);
      return {ok: true, json: async () => {
        if (url.endsWith('/development/recoverable-runs')) return {runs: [{
          run_id: runId, cohort_id: cohortId, completed_folds: 10, folds_total: 10,
          oof_completed: true, can_request_resume: true
        }]};
        if (url.endsWith('/development/resume-selected')) return {job_id: jobId};
        if (url.endsWith('/jobs/' + jobId)) return {state: 'RUNNING', job_kind: 'combined'};
        if (url.endsWith('/datasets')) return {datasets: [], dataset_details: []};
        return {cohorts: [], runs: []};
      }};
    },
    localStorage: {getItem: key => saved.get(key), setItem: (key, value) => saved.set(key, value)},
    setInterval: () => 1, clearInterval() {}, confirm: () => true, prompt: () => ''
  });
  await new Promise(resolve => setTimeout(resolve, 0));
  const card = get('recovery-list').children[0];
  assert.match(card.children[1].textContent, /Final model needs training/);
  assert.equal(card.children[2].textContent, 'Resume');
  assert.equal(card.children.length, 3);
  await card.children[2].onclick();
  const request = requests.find(([url]) => url.endsWith('/development/resume-selected'));
  assert.deepEqual(JSON.parse(request[1].body), {run_id: runId});
  assert.equal(get('job-id').value, jobId);
  assert.equal(saved.get('pprint-active-training-job'), jobId);
});

test('p_remove trainer sorts displayed dataset names and keeps IDs', async () => {
  const elements = new Map();
  const getElement = id => {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  };
  const ids = ['a'.repeat(64), 'b'.repeat(64), 'c'.repeat(64), 'd'.repeat(64)];
  runWithCommon(fs.readFileSync('app/static/premove-training/premove_training.js', 'utf8'), {
    document: {
      getElementById: getElement,
      createElement: tagName => new Element(tagName),
      createTextNode: text => ({textContent: text}),
      querySelectorAll: () => []
    },
    fetch: async url => ({
      ok: true,
      json: async () => url.endsWith('/datasets') ? {
        datasets: ids,
        dataset_details: [
          {dataset_id: ids[0], batch_name: 'Winter', pages: ['Page A']},
          {dataset_id: ids[1], batch_name: 'summer', pages: ['Page B']},
          {dataset_id: ids[2], pages: ['Historical page']},
          {dataset_id: ids[3], pages: []}
        ]
      } : url.endsWith('/stages') ? [] : {runs: []}
    }),
    setInterval: () => 1,
    clearInterval() {},
    Option: class { constructor(text, value) { this.text = text; this.value = value; } }
  });
  await new Promise(resolve => setTimeout(resolve, 0));
  const labels = getElement('dataset-list').children;
  assert.deepEqual(labels.map(label => label.children[0].value), [ids[3], ids[2], ids[1], ids[0]]);
  assert.deepEqual(labels.map(label => label.children[1].textContent), [
    `Dataset ${ids[3].slice(0, 8)} · ${ids[3].slice(-8)}`,
    `Historical page · ${ids[2].slice(-8)}`,
    `summer · Page B · ${ids[1].slice(-8)}`,
    `Winter · Page A · ${ids[0].slice(-8)}`
  ]);
});

test('p_print displays final epoch loss and final-model batch progress', async () => {
  const elements = new Map();
  const getElement = id => {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  };
  const id = 'a'.repeat(64);
  runWithCommon(fs.readFileSync('app/static/pprint-training/pprint_training.js', 'utf8'), {
    document: {
      getElementById: getElement, createElement: tag => new Element(tag),
      createTextNode: text => ({textContent: text}), querySelectorAll: () => []
    },
    window: {dispatchEvent() {}}, Event,
    Option: class { constructor(text, value) { this.text = text; this.value = value; } },
    fetch: async url => ({
      ok: true,
      json: async () => url.endsWith('/jobs/' + id)
        ? {state: 'RUNNING', job_kind: 'final', stage: 'epoch_complete', epoch: 2,
           epochs_total: 12, batch_completed: 3, batches_total: 10,
           latest_loss: .123456, loss_is_live: false}
        : url.endsWith('/datasets') ? {datasets: [], dataset_details: []} : {cohorts: [], runs: []}
    }),
    localStorage: {getItem: () => null, setItem() {}},
    setInterval: () => 1, clearInterval() {}, confirm: () => true, prompt: () => ''
  });
  getElement('job-id').value = id;
  getElement('check-job').handlers.click();
  await new Promise(resolve => setTimeout(resolve, 0));
  assert.match(getElement('train-status').textContent, /current batch 3\/10/);
  assert.match(getElement('train-status').textContent, /· loss 0\.1235/);
});

test('p_print lists cohorts by role, preserves selections on refresh, and submits the selected auxiliary cohort', async () => {
  const elements = new Map();
  class Select extends Element {
    replaceChildren(...items) {
      super.replaceChildren(...items);
      this.value = items[0]?.value || '';
    }
  }
  const get = id => {
    if (!elements.has(id)) elements.set(id, ['training-cohort', 'final-auxiliary-cohort', 'final-assess-cohort'].includes(id) ? new Select() : new Element());
    return elements.get(id);
  };
  const training = 'a'.repeat(64), auxiliary = 'b'.repeat(64);
  const unprepared = 'c'.repeat(64), unverified = 'd'.repeat(64);
  const cohorts = [
    {cohort_id: training, ready: true, trainable: true, state: 'READY_RECORDED', pages: 4, source_groups: 3},
    {cohort_id: auxiliary, ready: false, trainable: false, state: 'NOT_ELIGIBLE', pages: 2, source_groups: 2},
    {cohort_id: unprepared, ready: false, trainable: false, state: 'NOT_PREPARED'},
    {cohort_id: unverified, ready: false, trainable: false, state: 'UNVERIFIED'}
  ];
  const requests = [];
  runWithCommon(fs.readFileSync('app/static/pprint-training/pprint_training.js', 'utf8'), {
    document: {
      getElementById: get, createElement: tag => new Element(tag),
      createTextNode: text => ({textContent: text}), querySelectorAll: () => []
    },
    window: {dispatchEvent() {}}, Event,
    Option: class { constructor(text, value) { this.text = text; this.value = value; } },
    fetch: async (url, options) => {
      requests.push({url, options});
      return {ok: true, json: async () => url.endsWith('/cohorts') ? {cohorts}
        : url.endsWith('/datasets') ? {datasets: []} : {runs: []}};
    },
    localStorage: {getItem: () => null, setItem() {}},
    setInterval: () => 1, clearInterval() {}, confirm: () => true, prompt: () => ''
  });
  await new Promise(resolve => setTimeout(resolve, 0));
  const option = (id, value) => get(id).children.find(item => item.value === value);
  assert.equal(option('training-cohort', auxiliary).disabled, true);
  assert.equal(option('final-auxiliary-cohort', auxiliary).disabled, false);
  assert.equal(option('final-auxiliary-cohort', unprepared).disabled, true);
  assert.equal(option('final-assess-cohort', unprepared).disabled, false);
  assert.equal(option('final-assess-cohort', unverified).disabled, true);
  get('training-cohort').value = training;
  get('final-auxiliary-cohort').value = auxiliary;
  get('final-assess-cohort').value = unprepared;
  await get('refresh-assessment-cohorts').handlers.click();
  assert.equal(get('final-auxiliary-cohort').value, auxiliary);
  assert.equal(get('final-assess-cohort').value, unprepared);
  get('final-calibration-groups').value = 'group A';
  get('final-threshold-groups').value = 'group B';
  await get('combined-preflight').handlers.click();
  const request = requests.find(item => item.url.endsWith('/combined/preflight'));
  assert.deepEqual(JSON.parse(request.options.body), {
    cohort_id: training, auxiliary_cohort_id: auxiliary,
    calibration_groups: ['group A'], threshold_groups: ['group B']
  });
  cohorts[1].state = 'NOT_PREPARED';
  await get('refresh-cohorts').handlers.click();
  assert.equal(get('final-auxiliary-cohort').value, '');
  assert.equal(get('final-assess-cohort').value, unprepared);
});
