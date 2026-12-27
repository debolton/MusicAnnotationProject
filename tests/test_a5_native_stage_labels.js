const assert = require('node:assert/strict');
const fs = require('node:fs');
const test = require('node:test');
const vm = require('node:vm');

class Element {
  constructor() {
    this.children = [];
    this.handlers = {};
    this.dataset = {};
    this.value = '';
  }
  addEventListener(name, handler) { this.handlers[name] = handler; }
  add(item) { this.children.push(item); }
  append(...items) { this.children.push(...items); }
  replaceChildren(...items) { this.children = items; }
}

test('stage selectors show page names but keep hash IDs as option values', async () => {
  const ids = [
    'release', 'stage-n88', 'stage-pprint', 'n87', 'pages', 'release-status',
    'generate', 'build', 'pprint-build', 'build-all', 'refresh', 'n87-refresh',
    'dataset-refresh', 'n87-status', 'n88-status', 'datasets', 'dataset-status',
    'pprint-datasets', 'pprint-status', 'pprint-refresh', 'build-all-status',
    'build-all-progress', 'individual-builders', 'v82-equivalence'
  ];
  const elements = Object.fromEntries(ids.map(id => [id, new Element()]));
  elements['v82-equivalence'].dataset.init = '1';
  const firstLock = 'a'.repeat(64);
  const secondLock = 'b'.repeat(64);
  const releaseId = 'c'.repeat(64);
  const datasetId = 'd'.repeat(64);
  const pages = ['Page Alpha'];

  vm.runInNewContext(
    fs.readFileSync('app/static/a5-native-ui/a5-native.js', 'utf8'),
    {
      document: {
        getElementById: id => elements[id],
        querySelectorAll: () => [],
        createElement: () => new Element()
      },
      Option: class {
        constructor(text, value) { this.text = text; this.value = value; }
      },
      fetch: async url => ({
        ok: true,
        json: async () => {
          if (url.endsWith('stage-queues')) {
            return {
              n87: [
                {lock_id: firstLock, pages},
                {lock_id: secondLock, pages}
              ],
              n88: [{release_id: releaseId, lock_id: firstLock, pages}],
              pprint: [{dataset_id: datasetId, lock_id: firstLock, pages, status: 'ready'}],
              historical_unverified: 0
            };
          }
          return {releases: [], datasets: []};
        }
      }),
      encodeURIComponent,
      setTimeout,
      clearTimeout
    }
  );

  await new Promise(resolve => setImmediate(resolve));

  assert.deepEqual(
    elements.release.children.slice(1).map(option => [option.text, option.value]),
    [
      [`Page Alpha · ${firstLock.slice(-8)}`, firstLock],
      [`Page Alpha · ${secondLock.slice(-8)}`, secondLock]
    ]
  );
  assert.deepEqual(
    elements['stage-n88'].children.slice(1).map(option => [option.text, option.value]),
    [['Page Alpha', releaseId]]
  );
  assert.deepEqual(
    elements['stage-pprint'].children.slice(1).map(option => [option.text, option.value]),
    [['Page Alpha', datasetId]]
  );
});
