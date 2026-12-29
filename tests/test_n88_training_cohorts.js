const assert = require('node:assert/strict');
const fs = require('node:fs');
const test = require('node:test');
const vm = require('node:vm');

class Element {
  constructor() { this.children = []; this.handlers = {}; this.value = ''; }
  addEventListener(name, handler) { this.handlers[name] = handler; }
  replaceChildren(...items) { this.children = items; this.value = items[0]?.value || ''; }
  add(item) { this.children.push(item); }
}

test('saved and newly created cohorts can be selected for training', async () => {
  const elements = {};
  const element = id => elements[id] ||= new Element();
  const first = {cohort_id: 'a'.repeat(64), pages: 4, source_groups: ['a', 'b', 'c']};
  const second = {cohort_id: 'b'.repeat(64), pages: 5, source_groups: ['d', 'e', 'f']};
  let cohorts = [first];
  let trained;
  const document = {
    getElementById: element,
    querySelectorAll: () => [{value: 'one'}, {value: 'two'}, {value: 'three'}],
  };
  vm.runInNewContext(fs.readFileSync('app/static/a5-n88-training.js', 'utf8'), {
    document,
    Option: class { constructor(text, value) { this.text = text; this.value = value; } },
    fetch: async (url, options) => ({
      ok: true,
      json: async () => {
        if (url.endsWith('/sources')) return {sources: []};
        if (url.endsWith('/datasets')) return {datasets: []};
        if (url.endsWith('/cohorts') && options.method === 'POST') {
          cohorts = [first, second];
          return second;
        }
        if (url.endsWith('/cohorts')) return {cohorts};
        if (url.endsWith('/train')) {
          trained = JSON.parse(options.body);
          return {run_id: 'run'};
        }
        return {state: 'completed'};
      },
    }),
    setInterval: () => 1,
    clearInterval() {},
  });
  await new Promise(resolve => setImmediate(resolve));
  const select = element('cohort-id');
  assert.equal(select.children[1].value, first.cohort_id);
  assert.equal(element('train').disabled, true);
  select.value = first.cohort_id;
  select.handlers.change();
  assert.match(element('cohort-summary').textContent, /Pages: 4 \| Source groups: 3/);
  assert.equal(element('train').disabled, false);
  await element('refresh-cohorts').handlers.click();
  assert.equal(select.value, first.cohort_id);
  await element('create-cohort').handlers.click();
  assert.equal(select.value, second.cohort_id);
  assert.match(element('cohort-summary').textContent, /Pages: 5/);
  await element('train').handlers.click();
  assert.equal(trained.cohort_id, second.cohort_id);
});
