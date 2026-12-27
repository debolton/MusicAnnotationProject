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
  const elements = {'suite-release-menu-button': button, 'suite-menu': menu, 'mart-space-status': badge};
  let interval;
  const document = {
    body: {dataset: {hfSpaceId: 'owner/space'}},
    documentElement: {dataset: {}},
    getElementById: id => elements[id],
    querySelectorAll: () => [],
    addEventListener: (event, handler) => { handlers['document-' + event] = handler; }
  };
  vm.runInNewContext(fs.readFileSync('app/static/control-centre/suite-nav.js', 'utf8'), {
    document, fetch, AbortController, encodeURI,
    setTimeout: () => 1,
    clearTimeout() {},
    setInterval: (callback, delay) => { interval = {callback, delay}; return 1; },
    clearInterval: () => { interval = undefined; }
  });
  return {
    badge, menu, handlers,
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
