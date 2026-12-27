const assert = require('node:assert/strict');
const fs = require('node:fs');
const test = require('node:test');
const vm = require('node:vm');

class Element {
  constructor() {
    this.children = [];
    this.handlers = {};
    this.classList = {toggle() {}};
    this.files = [];
    this.value = '';
  }
  addEventListener(name, fn) { this.handlers[name] = fn; }
  append(...items) { this.children.push(...items); }
  replaceChildren(...items) { this.children = items; }
  add(item) { this.children.push(item); }
  fire(name, event = {}) { return this.handlers[name]({...event, target: this}); }
}

test('suggests unique filenames, supports dragging and submits explicit pairings', async () => {
  const ids = ['psi-upload', 'psi-clean', 'psi-returned', 'psi-clean-count', 'psi-returned-count',
    'psi-upload-status', 'psi-matching', 'psi-submit', 'psi-preview', 'psi-match-rows',
    'psi-returned-pages', 'psi-match-status'];
  const elements = Object.fromEntries(ids.map(id => [id, new Element()]));
  elements['psi-clean'].name = 'clean';
  elements['psi-returned'].name = 'returned';
  elements['psi-clean'].files = [{name: 'same.png'}, {name: 'a.png'}];
  elements['psi-returned'].files = [{name: 'other.png'}, {name: 'same.png'}];
  const requests = [];
  let destination;
  const preview = {
    clean: [{name: 'same.png', stem: 'same', thumbnail: 'AA'}, {name: 'a.png', stem: 'a', thumbnail: 'AA'}],
    returned: [{name: 'other.png', stem: 'other', thumbnail: 'AA'}, {name: 'same.png', stem: 'same', thumbnail: 'AA'}]
  };
  class FormData {
    constructor() { this.values = []; }
    append(key, value) { this.values.push([key, value]); }
  }
  vm.runInNewContext(fs.readFileSync('app/static/paired-scan-ingestion/paired-scan-upload.js', 'utf8'), {
    document: {getElementById: id => elements[id], createElement: () => new Element()},
    Option: class { constructor(text, value) { this.text = text; this.value = value; } },
    FormData,
    fetch: async (url, options) => {
      requests.push({url, body: options.body});
      return {ok: true, json: async () => url.endsWith('/preview') ? preview : {batch_id: 'batch123'}};
    },
    location: {assign: url => { destination = url; }},
    encodeURIComponent
  });
  await elements['psi-preview'].fire('click');
  assert.equal(elements['psi-submit'].disabled, true);
  assert.match(elements['psi-match-status'].textContent, /^1 of 2/);

  const transfer = {value: '', setData(type, value) { this.value = value; }, getData() { return this.value; }};
  elements['psi-returned-pages'].children[0].fire('dragstart', {dataTransfer: transfer});
  elements['psi-match-rows'].children[1].children[1].fire('drop', {
    dataTransfer: transfer, preventDefault() {}
  });
  assert.equal(elements['psi-submit'].disabled, false);
  elements['psi-clean'].fire('change');
  assert.equal(elements['psi-submit'].disabled, true);
  assert.equal(elements['psi-matching'].hidden, true);
  await elements['psi-preview'].fire('click');
  elements['psi-returned-pages'].children[0].fire('dragstart', {dataTransfer: transfer});
  elements['psi-match-rows'].children[1].children[1].fire('drop', {
    dataTransfer: transfer, preventDefault() {}
  });
  await elements['psi-upload'].fire('submit', {preventDefault() {}});
  assert.equal(requests[2].body.values.find(([key]) => key === 'pairs')[1], '[1,0]');
  assert.equal(destination, '/paired-scan-review?batch=batch123');
});
