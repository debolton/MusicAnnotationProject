const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

class Element {
  constructor() {
    this.children = [];
    this.handlers = {};
    this.value = '';
  }
  addEventListener(name, handler) { this.handlers[name] = handler; }
  replaceChildren(...items) { this.children = items; this.value = items[0]?.value || ''; }
  add(item) { this.children.push(item); }
}

test('empty N88 batches stay disabled after building and refreshing sources', async () => {
  const elements = {};
  const element = id => elements[id] ||= new Element();
  let empty = false;
  vm.runInNewContext(
    fs.readFileSync(path.join(__dirname, '../app/static/a5-n88-training.js'), 'utf8'),
    {
      document: {getElementById: element, querySelectorAll: () => []},
      Option: class {
        constructor(text, value) { this.text = text; this.value = value; }
      },
      fetch: async url => ({
        ok: true,
        json: async () => {
          if (url.endsWith('/sources')) return {sources: [
            {release_id: 'a'.repeat(64), pages: 1, labels_built: false, no_labels_exist: empty},
            {release_id: 'b'.repeat(64), pages: 2, labels_built: true, no_labels_exist: false},
            {release_id: 'c'.repeat(64), pages: 3, labels_built: false, no_labels_exist: false},
          ]};
          if (url.endsWith('/label-releases')) {
            empty = true;
            return {status: 'NO_SUPERVISED_PAGES', skipped_pages: [{page: 'page1'}]};
          }
          return {datasets: []};
        },
      }),
    }
  );
  await new Promise(resolve => setImmediate(resolve));
  const select = element('n87-source');
  assert.equal(select.children[1].disabled, false);
  assert.match(select.children[2].text, /labels already built/);
  assert.equal(select.children[2].disabled, true);
  select.value = 'a'.repeat(64);
  await element('build-labels').handlers.click();
  assert.match(select.children[1].text, /no labels exist/);
  assert.equal(select.children[1].disabled, true);
  assert.equal(select.children[3].disabled, false);
  assert.equal(element('build-labels').disabled, true);
  assert.match(element('source-status').textContent, /No labelled release created/);
  await element('refresh-sources').handlers.click();
  assert.match(select.children[1].text, /no labels exist/);
  assert.equal(select.children[1].disabled, true);
});

test('labelled releases are listed alphabetically by source group name', async () => {
  const elements = {};
  const element = id => elements[id] ||= new Element();
  const release = (id, pages, name) => (
    {release_id: id.repeat(64), pages, source_groups: [name], print: 1, annotation: 1});
  vm.runInNewContext(
    fs.readFileSync(path.join(__dirname, '../app/static/a5-n88-training.js'), 'utf8'),
    {
      document: {
        getElementById: element,
        querySelectorAll: () => [],
        createElement: () => ({children: [], append(...items) { this.children = items; }, addEventListener() {}}),
        createTextNode: text => text,
      },
      Option: class {},
      fetch: async url => ({
        ok: true,
        json: async () => url.endsWith('/sources') ? {sources: []} : {datasets: [
          release('a', 1, 'Winter'),
          release('b', 3, 'autumn'),
          release('d', 2, 'Summer'),
          release('c', 4, 'Summer'),
        ]},
      }),
    }
  );
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(
    element('release-list').children.map(label => label.children[0].value[0]),
    ['b', 'c', 'd', 'a']
  );
});

test('N88 displays live loss and host timings with the timing-record link', async () => {
  const elements = {};
  const element = id => elements[id] ||= new Element();
  const runId = 'a'.repeat(64);
  vm.runInNewContext(
    fs.readFileSync(path.join(__dirname, '../app/static/a5-n88-training.js'), 'utf8'),
    {
      document: {getElementById: element, querySelectorAll: () => []},
      Option: class {},
      fetch: async url => ({
        ok: true,
        json: async () => {
          if (url.endsWith('/train')) return {run_id: runId};
          if (url.endsWith('/runs/' + runId)) return {
            run_id: runId, state: 'running', stage: 'training', epoch: 1, epochs: 12,
            batch: 2, batches: 10, loss: .123456, batch_data_seconds: 1,
            batch_compute_host_seconds: 2, training_timing_last_epoch: {epoch: 1}
          };
          if (url.endsWith('/sources')) return {sources: []};
          return {datasets: [], cohorts: []};
        }
      }),
      setInterval: () => 1,
      clearInterval: () => {},
    }
  );
  await element('train').handlers.click();
  assert.match(element('run-detail').textContent, /batch 2\/10/);
  assert.match(element('run-detail').textContent, /loss 0\.1235/);
  assert.match(element('run-timing').textContent, /host compute 2s/);
  assert.match(element('training-timing-log').href, /\/timings$/);
  assert.match(element('training-timing').textContent, /"epoch": 1/);
});
