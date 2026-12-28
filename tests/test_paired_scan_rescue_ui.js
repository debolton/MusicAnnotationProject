const assert = require('node:assert/strict');
const fs = require('node:fs');
const test = require('node:test');
const vm = require('node:vm');

test('opens a tiled proposal and leaves manual rescue available after rejection', async () => {
  const elements = {};
  class Element {
    constructor() {
      this.value = '';
      this.style = {};
      this.handlers = {};
      this.naturalWidth = 800;
      this.naturalHeight = 1000;
      this.clientWidth = 800;
      this.clientHeight = 600;
      this.parentElement = {insertBefore() {}};
    }
    set id(value) { this._id = value; elements[value] = this; }
    addEventListener(name, callback) { this.handlers[name] = callback; }
    setAttribute() {}
    append() {}
    insertBefore(element) { this.inserted = element; }
    replaceChildren(...options) { this.value = options[0]?.value || ''; }
    showModal() { this.open = true; }
    close() { this.open = false; }
    click() {}
  }
  const ids = ['psi-batches', 'psi-refresh', 'mart-rescue', 'mart-open-rescue', 'mart-rescue-page',
    'mart-rescue-method', 'mart-dx', 'mart-dy', 'mart-rot', 'mart-scale', 'mart-alpha',
    'mart-propose', 'mart-refine', 'mart-save-refine', 'mart-accept', 'mart-reject', 'mart-clean',
    'mart-aligned', 'mart-stage', 'mart-viewport', 'mart-zoom-label', 'mart-refine-note',
    'mart-rescue-diagnostics', 'mart-notes', 'mart-close', 'mart-fit', 'mart-one', 'mart-minus',
    'mart-plus', 'mart-full', 'mart-auto-accept', 'mart-auto-reject', 'mart-auto-summary', 'mart-auto-notes'];
  ids.forEach(id => { elements[id] = new Element(); });
  elements['mart-scale'].value = '1';
  elements['mart-alpha'].value = '50';
  const windowHandlers = {};
  const requests = [];
  const document = {
    getElementById: id => elements[id],
    createElement: () => new Element(),
    addEventListener() {},
    body: {append() {}},
    dispatchEvent() {}
  };
  class Image {
    set src(value) { this._src = value; queueMicrotask(() => this.onload()); }
    get src() { return this._src; }
  }
  vm.runInNewContext(fs.readFileSync('app/static/paired-scan-ingestion/mart-rescue.js', 'utf8'), {
    document, Image, Option: class { constructor(text, value) { this.text = text; this.value = value; } },
    window: {addEventListener: (name, callback) => { windowHandlers[name] = callback; }},
    fetch: async (url, options) => {
      requests.push({url, options});
      const result = url.endsWith('/rescue') ? {pages: [{page: 'page-1', pending_tiled_proposal: 'proposal1',
        failure: {tiled_diagnostics: {inlier_percentage: 55.29}}}, {page: 'page-2',
        pending_tiled_proposal: 'proposal2', failure: {tiled_diagnostics: {inlier_percentage: 60}}}]} :
        url.endsWith('/registration-review') ? {status: 'NEEDS_REVIEW'} :
        url === '/api/paired-scan-ingestion/batches/batch1' ? {pages: [{page: 'page-3', status: 'REGISTRATION_REVIEW'}]} :
        {status: 'RESCUE_REQUIRED'};
      return {ok: true, json: async () => result};
    },
    queueMicrotask, setTimeout, clearTimeout, encodeURIComponent
  });
  windowHandlers.DOMContentLoaded();
  const legend = elements['mart-viewport'].inserted;
  assert.match(legend.innerHTML, /Black: clean page \(fixed\)/);
  assert.match(legend.innerHTML, /Red: annotated page \(overlay\)/);
  elements['mart-alpha'].value = '0';
  elements['mart-alpha'].oninput();
  assert.equal(elements['mart-aligned'].style.opacity, 0);
  elements['mart-alpha'].value = '50';
  elements['mart-alpha'].oninput();
  elements['psi-batches'].value = 'batch1';
  windowHandlers['mart:rescue-page']({detail: {page: 'page-1'}});
  await new Promise(resolve => setImmediate(resolve));
  assert.match(elements['mart-refine-note'].textContent, /Option 2 tiled proposal loaded/);
  assert.equal(elements['mart-accept'].disabled, false);
  assert.match(elements['mart-aligned'].src, /proposal1\/preview/);

  elements['mart-rescue-page'].value = 'page-2';
  await elements['mart-rescue-page'].handlers.change();
  assert.match(elements['mart-aligned'].src, /proposal2\/preview/);
  await elements['mart-reject'].onclick();
  assert.match(elements['mart-refine-note'].textContent, /option 3 method/);
  const decision = requests.find(request => request.url.endsWith('/rescue/decision'));
  assert.equal(JSON.parse(decision.options.body).decision, 'REJECT');
  assert.equal(elements['mart-propose'].disabled, false);

  await windowHandlers['mart:registration-review-page']({detail: {page: 'page-3'}});
  elements['mart-auto-notes'].value = '';
  await elements['mart-auto-accept'].onclick();
  const registrationDecision = requests.find(request => request.url.endsWith('/registration-review'));
  assert.equal(JSON.parse(registrationDecision.options.body).notes, '');
});
