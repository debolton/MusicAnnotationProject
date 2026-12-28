const assert = require('node:assert/strict');
const fs = require('node:fs');
const test = require('node:test');
const vm = require('node:vm');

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
    {dataset_id: firstId, batch_name: ' Winter scans ', pages: ['Page Alpha']},
    {dataset_id: secondId, batch_name: 'Winter scans', pages: ['Page Alpha']},
    {dataset_id: thirdId, batch_name: 'Summer scans', pages: ['Page Alpha', 'Page Beta', 'Page Gamma', 'Page Delta']},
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

  vm.runInNewContext(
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
    [`Winter scans · Page Alpha · ${firstId.slice(-8)}`,
      `Winter scans · Page Alpha · ${secondId.slice(-8)}`,
      'Summer scans · Page Alpha, Page Beta, Page Gamma +1 more',
      'Historical page', `Dataset ${fifthId.slice(0, 8)}`]
  );
  assert.deepEqual(
    labels.map(label => label.children[0].value),
    [firstId, secondId, thirdId, fourthId, fifthId]
  );
});
