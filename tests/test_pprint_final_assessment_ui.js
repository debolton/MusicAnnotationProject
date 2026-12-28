const assert = require('node:assert/strict');
const fs = require('node:fs');
const test = require('node:test');
const vm = require('node:vm');

class Element {
  constructor() {
    this.handlers = {};
    this.options = [];
    this.value = '';
    this.textContent = '';
    this.disabled = false;
  }
  addEventListener(name, handler) { this.handlers[name] = handler; }
  replaceChildren(...options) { this.options = options; }
  add(option) { this.options.push(option); }
}

test('final assessment lists final runs and submits the separate evaluation cohort', async () => {
  const elements = new Map();
  const get = id => {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  };
  const finalRun = 'a'.repeat(64), evaluation = 'b'.repeat(64), development = 'c'.repeat(64);
  const requests = [];
  const response = {
    eligible_pixels: 4, run_id: finalRun,
    challenger: {true_print: 2, false_annotation: 0, truth_uncertain: 0},
    incumbent: {true_print: 1, false_annotation: 1, truth_uncertain: 0}
  };
  vm.runInNewContext(fs.readFileSync('app/static/pprint-training/pprint_final_assessment.js', 'utf8'), {
    document: {getElementById: get},
    Option: class { constructor(text, value) { this.text = text; this.value = value; } },
    fetch: async (url, options) => {
      requests.push({url, options});
      const data = url.endsWith('/final-runs')
        ? {runs: [{run_id: finalRun, development_cohort_id: development, status: 'FINAL_DEVELOPMENT_SCORED'}]}
        : url.endsWith('/final/jobs')
          ? {job_id: 'job'}
          : {state: 'SUCCEEDED', stage: 'COMPLETE', result: response};
      return {ok: true, json: async () => data};
    },
    setTimeout,
  });
  await new Promise(resolve => setTimeout(resolve, 0));
  assert.equal(get('final-assess-run').options[1].value, finalRun);
  get('final-assess-run').value = finalRun;
  get('final-assess-cohort').value = evaluation;
  await get('final-assess-start').handlers.click();
  const submitted = requests.find(request => request.url.endsWith('/final/jobs'));
  assert.deepEqual(JSON.parse(submitted.options.body), {final_run_id: finalRun, evaluation_cohort_id: evaluation});
  assert.match(get('final-assess-summary').textContent, /Final CNN: 2 true print/);
  assert.equal(get('final-assess-download').disabled, false);
});
