const assert = require('node:assert/strict');
const fs = require('node:fs');
const test = require('node:test');
const vm = require('node:vm');

function setup(fetch) {
  const handlers = {};
  const button = {
    addEventListener: (event, handler) => { handlers[event] = handler; },
    setAttribute() {},
    contains: () => false,
    focus() {}
  };
  const menu = {hidden: true, contains: () => false};
  const badge = {dataset: {}, textContent: ''};
  const submit = {disabled: false};
  const toggle = {
    addEventListener: (event, handler) => { handlers['toggle-' + event] = handler; },
    setAttribute() {}
  };
  const form = {
    hidden: true,
    addEventListener: (event, handler) => { handlers['form-' + event] = handler; },
    querySelector: () => submit
  };
  const target = {value: 't4-small'};
  const password = {value: ''};
  const message = {textContent: ''};
  const elements = {
    'suite-release-menu-button': button, 'suite-menu': menu, 'mart-space-status': badge,
    'hf-hardware-toggle': toggle, 'hf-hardware-form': form, 'hf-hardware-target': target,
    'hf-hardware-password': password, 'hf-hardware-message': message
  };
  let interval;
  const storage = new Map();
  const sessionStorage = {
    getItem: key => storage.get(key) || null,
    setItem: (key, value) => storage.set(key, value),
    removeItem: key => storage.delete(key)
  };
  const document = {
    body: {dataset: {hfSpaceId: 'owner/space'}},
    documentElement: {dataset: {}},
    getElementById: id => elements[id],
    querySelectorAll: () => [],
    addEventListener: (event, handler) => { handlers['document-' + event] = handler; }
  };
  vm.runInNewContext(fs.readFileSync('app/static/control-centre/suite-nav.js', 'utf8'), {
    document, fetch, AbortController, encodeURI, encodeURIComponent, sessionStorage, window: {confirm: () => true},
    setTimeout: () => 1,
    clearTimeout() {},
    setInterval: (callback, delay) => { interval = {callback, delay}; return 1; },
    clearInterval: () => { interval = undefined; }
  });
  return {
    badge, menu, handlers, password, message,
    click: () => handlers.click({stopPropagation() {}}),
    interval: () => interval
  };
}

const settle = () => new Promise(resolve => setImmediate(resolve));

test('polls only while the menu is open and shows the application device', async () => {
  const calls = [];
  const ui = setup(async url => {
    calls.push(url);
    return {ok: true, json: async () => ({stage: 'RUNNING', device: calls.length === 1 ? 'cuda' : 'cpu'})};
  });
  assert.equal(calls.length, 0);
  ui.click();
  await settle();
  assert.equal(ui.badge.textContent, 'HF RUNNING · APP GPU');
  assert.equal(ui.interval().delay, 15000);
  ui.interval().callback();
  await settle();
  assert.equal(ui.badge.textContent, 'HF RUNNING · APP CPU');
  ui.handlers['document-keydown']({key: 'Escape'});
  assert.equal(ui.interval(), undefined);
  assert.equal(ui.menu.hidden, true);
  ui.click();
  await settle();
  assert.equal(calls.length, 3);
  ui.click();
  assert.equal(ui.interval(), undefined);
});

test('closing aborts an in-flight request without starting the HF fallback', async () => {
  const calls = [];
  const ui = setup((url, {signal}) => {
    calls.push(url);
    return new Promise((resolve, reject) => {
      signal.addEventListener('abort', () => reject(new Error('aborted')));
    });
  });
  ui.click();
  ui.click();
  await settle();
  assert.deepEqual(calls, ['/api/system/space-status']);
  assert.equal(ui.interval(), undefined);
});

test('fallback reports offline rather than guessing the application device', async () => {
  const ui = setup(async url => {
    if (url.startsWith('/')) throw new Error('offline');
    return {ok: true, json: async () => ({runtime: {stage: 'RUNNING'}})};
  });
  ui.click();
  await settle();
  assert.equal(ui.badge.textContent, 'HF RUNNING · APP OFFLINE');
});

test('switch sends password once and displays verified controller completion', async () => {
  const calls = [];
  const ui = setup(async (url, options) => {
    calls.push({url, options});
    if (url === '/api/system/space-hardware') return {ok: true, json: async () => ({run_id: 123})};
    if (url.endsWith('/123')) return {ok: true, json: async () => ({status: 'completed', conclusion: 'success'})};
    return {ok: true, json: async () => ({stage: 'RUNNING', device: 'cpu'})};
  });
  ui.click();
  await settle();
  ui.handlers['toggle-click']();
  ui.password.value = 'operator-password';
  await ui.handlers['form-submit']({preventDefault() {}});
  await settle();
  const request = calls.find(call => call.url === '/api/system/space-hardware');
  assert.deepEqual(JSON.parse(request.options.body), {hardware: 't4-small', password: 'operator-password'});
  assert.equal(ui.password.value, '');
  assert.equal(ui.message.textContent, 'Hardware change verified.');
});
