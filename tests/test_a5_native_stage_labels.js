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
  setAttribute() {}
}

test('stage selectors show batch and page names but keep hash IDs as option values', async () => {
  const ids = [
    'release', 'stage-n88', 'stage-pprint', 'stage-premove', 'pages', 'release-status',
    'build-all', 'refresh', 'build-all-status', 'build-all-progress',
    'premove-pprint-run', 'refresh-premove-pprint-runs', 'premove-pprint-status'
  ];
  const elements = Object.fromEntries(ids.map(id => [id, new Element()]));
  const firstLock = 'a'.repeat(64);
  const secondLock = 'b'.repeat(64);
  const thirdLock = 'e'.repeat(64);
  const releaseId = 'c'.repeat(64);
  const datasetId = 'd'.repeat(64);
  const pages = ['Page Alpha'];
  const requests = [];

  runWithCommon(
    fs.readFileSync('app/static/a5-native-ui/a5-native.js', 'utf8'),
    {
      document: {
        getElementById: id => elements[id],
        querySelectorAll: () => elements.pages.children.map(row => row.children[0].children[0])
          .filter(checkbox => checkbox.checked),
        createElement: () => new Element()
      },
      Option: class {
        constructor(text, value) { this.text = text; this.value = value; }
      },
      fetch: async (url, options) => ({
        ok: true,
        json: async () => {
          requests.push({url, options});
          if (url.endsWith('stage-queues')) {
            return {
              n87: [
                {lock_id: firstLock, batch_name: 'Winter scans', pages},
                {lock_id: secondLock, batch_name: 'Winter scans', pages},
                {lock_id: thirdLock, batch_name: 'Summer scans', pages}
              ],
              n88: [
                {release_id: releaseId, lock_id: firstLock, batch_name: 'Winter scans', pages},
                {release_id: thirdLock, lock_id: firstLock, batch_name: 'Summer scans', pages}
              ],
              pprint: [
                {dataset_id: datasetId, lock_id: firstLock, pages, status: 'ready'},
                {dataset_id: thirdLock, lock_id: firstLock, pages: ['Another page'], status: 'ready'}
              ],
              premove: [
                {dataset_id: releaseId, n87_id: releaseId, lock_id: firstLock, pages},
                {dataset_id: thirdLock, n87_id: releaseId, lock_id: firstLock, pages: ['Another page']}
              ],
              historical_unverified: 0
            };
          }
          if (url.includes('inspect?')) return {pages: [
            {page: 'Page Alpha', source_group: 'Group', approved: true,
              registration_approval: 'Alignment approved (method unverified)'},
            {page: 'Page Beta', source_group: 'Group', approved: true,
              registration_approval: 'Automatic alignment approved'}
          ]};
          if (url.endsWith('publish-n87')) return {release_id: releaseId};
          if (url.includes('build-plan?')) return {pprint: {status: 'missing'}, premove: {status: 'missing'}};
          return {releases: [], datasets: []};
        }
      }),
      encodeURIComponent,
      setTimeout,
      clearTimeout
    }
  );

  await new Promise(resolve => setImmediate(resolve));

  assert.match(elements['release-status'].textContent, /ready for contextual cleanup/);
  assert.match(elements['release-status'].textContent, /awaiting print detection review/);
  assert.match(elements['release-status'].textContent, /ready for residual removal/);
  assert.match(elements['stage-pprint'].children[0].text, /contextual cleanup dataset for print detection/);
  assert.match(elements['stage-premove'].children[0].text, /contextual cleanup dataset for residual removal/);

  assert.deepEqual(
    elements.release.children.slice(1).map(option => [option.text, option.value]),
    [
      ['Summer scans · Page Alpha', thirdLock],
      [`Winter scans · Page Alpha · ${firstLock.slice(-8)}`, firstLock],
      [`Winter scans · Page Alpha · ${secondLock.slice(-8)}`, secondLock],
    ]
  );
  assert.deepEqual(
    elements['stage-n88'].children.slice(1).map(option => [option.text, option.value]),
    [['Summer scans · Page Alpha', thirdLock], ['Winter scans · Page Alpha', releaseId]]
  );
  assert.deepEqual(
    elements['stage-pprint'].children.slice(1).map(option => [option.text, option.value]),
    [['Another page', thirdLock], ['Page Alpha', datasetId]]
  );
  assert.deepEqual(
    elements['stage-premove'].children.slice(1).map(option => [option.text, option.value]),
    [['Another page', thirdLock], ['Page Alpha', releaseId]]
  );

  elements.release.value = firstLock;
  await elements.release.handlers.change();
  assert.equal(elements.pages.children[0].children[4].textContent, 'Alignment approved');
  assert.equal(elements.pages.children[1].children[4].textContent, 'Automatic alignment approved');
  assert.equal(elements['build-all'].disabled, false);
  await elements['build-all'].handlers.click();
  assert.deepEqual(requests.filter(request => request.options?.method === 'POST').map(request => request.url), [
    '/api/a5-native/publish-n87',
    '/api/a5-native/build-n88-from-s3',
    '/api/a5-native/build-pprint-from-s3',
    '/api/a5-native/build-premove-from-s3'
  ]);
  assert.match(elements['build-all-status'].textContent, /Residual removal dataset committed/);

  for (const [select, value, expected] of [
    ['stage-n88', releaseId, ['/api/a5-native/build-n88-from-s3', '/api/a5-native/build-pprint-from-s3', '/api/a5-native/build-premove-from-s3']],
    ['stage-pprint', datasetId, ['/api/a5-native/build-pprint-from-s3', '/api/a5-native/build-premove-from-s3']],
    ['stage-premove', releaseId, ['/api/a5-native/build-pprint-from-s3', '/api/a5-native/build-premove-from-s3']]
  ]) {
    requests.length = 0;
    elements[select].value = value;
    await elements[select].handlers.change();
    assert.equal(elements.pages.children[0].children[0].children[0].disabled, true);
    await elements['build-all'].handlers.click();
    assert.deepEqual(requests.filter(request => request.options?.method === 'POST').map(request => request.url), expected);
  }
});
