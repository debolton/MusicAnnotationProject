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

test('trainer shows page names and preserves dataset IDs in checkbox values', async () => {
  const elements = new Map();
  const getElement = id => {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  };
  const firstId = 'a'.repeat(64);
  const secondId = 'b'.repeat(64);
  const datasetDetails = [
    {dataset_id: firstId, pages: ['Page Alpha']},
    {dataset_id: secondId, pages: ['Page Alpha']}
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
          ? {datasets: [firstId, secondId], dataset_details: datasetDetails, excluded: 0}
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
    [`Page Alpha · ${firstId.slice(-8)}`, `Page Alpha · ${secondId.slice(-8)}`]
  );
  assert.deepEqual(
    labels.map(label => label.children[0].value),
    [firstId, secondId]
  );
});
