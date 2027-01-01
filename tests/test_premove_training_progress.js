const assert = require('node:assert/strict');
const fs = require('node:fs');
const test = require('node:test');
const vm = require('node:vm');

test('T1 batch progress is shown only during the current training epoch', async () => {
  const elements = {};
  const element = id => elements[id] ||= {
    textContent: '', handlers: {}, children: [],
    addEventListener(name, handler) { this.handlers[name] = handler; },
    replaceChildren(...children) { this.children = children; },
    append(...children) { this.children.push(...children); },
  };
  let tick;
  let status = {
    state: 'running', stage: 'training_batch', training_phase: 'oof',
    fold: 2, folds_total: 10, epoch: 3, epochs_total: 10,
    batch: 7, batches: 20, training_timing_last_epoch: {},
  };
  let launch;
  const api = async (path, options) => {
    if (path === 'datasets') return {datasets: []};
    if (path === 'runs') return {runs: [], active: [{run_id: 'run'}]};
    if (path === 'stages') return [];
    if (path === 'runs/run') return status;
    if (path === 'train-oof') {
      launch = JSON.parse(options.body);
      return {run_id: 'new-run', state: 'running'};
    }
    throw new Error('Unexpected request: ' + path);
  };
  vm.runInNewContext(fs.readFileSync('app/static/premove-training/premove_training.js', 'utf8'), {
    document: {
      getElementById: element, querySelectorAll: () => [],
      createElement: () => element('created'),
      createTextNode: text => text,
    },
    AppCommon: {apiClient: () => api},
    setInterval: callback => { tick = callback; return 1; },
    clearInterval: () => {},
  });
  await new Promise(resolve => setImmediate(resolve));
  await tick();
  assert.match(element('train-status').textContent, /fold 2\/10 · epoch 3\/10 · batch 7\/20/);

  status = {...status, latest_loss: 0.123456};
  await tick();
  assert.match(element('train-status').textContent, /last epoch loss 0\.1235/);
  status = {...status, mixed_precision: true};
  await tick();
  assert.match(element('train-status').textContent, /FP16 mixed precision/);
  status = {...status, loss_is_live: true};
  await tick();
  assert.match(element('train-status').textContent, /· loss 0\.1235/);
  assert.doesNotMatch(element('train-status').textContent, /last epoch/);
  status = {...status, stage: 'epoch_complete'};
  await tick();
  assert.match(element('train-status').textContent, /· loss 0\.1235/);

  status = {...status, stage: 'training_batch', training_phase: 'whole_model', fold: null, epoch: 1, batch: 0, latest_loss: null};
  await tick();
  assert.match(element('train-status').textContent, /Training whole-cohort model · FP16 mixed precision · epoch 1\/10 · batch 0\/20/);
  assert.doesNotMatch(element('train-status').textContent, /fold/);
  assert.doesNotMatch(element('train-status').textContent, /loss/);

  status = {...status, stage: 'scoring_heldout', batch: 20};
  await tick();
  assert.doesNotMatch(element('train-status').textContent, /epoch|batch/);

  element('cohort-id').value = 'cohort';
  element('t1-mixed-precision').checked = true;
  await element('train-t1').handlers.click();
  assert.deepEqual(launch, {cohort_id: 'cohort', arm: 't1', mixed_precision: true});
  await element('train-oof').handlers.click();
  assert.deepEqual(launch, {cohort_id: 'cohort', arm: 'b1', mixed_precision: false});
});
