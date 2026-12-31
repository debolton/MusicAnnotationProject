const assert = require('node:assert/strict');
const fs = require('node:fs');
const test = require('node:test');
const vm = require('node:vm');

class Element {
  constructor() {
    this.children = [];
    this.hidden = true;
    this.className = '';
  }
  getContext() { return {}; }
  querySelector(selector) {
    return this.children.find(child => child.className === selector.slice(1)) || null;
  }
  replaceChildren(...children) {
    this.children = children;
    this.textContent = children
      .filter(child => typeof child === 'string')
      .join('');
  }
  set innerHTML(value) { this.html = value; }
}

test('waiting status renders untrusted messages as text', () => {
  const elements = new Map();
  const document = {
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, new Element());
      return elements.get(id);
    },
    createElement() { return new Element(); }
  };
  const source = fs.readFileSync('app/static/app.js', 'utf8');
  const end = source.indexOf('\nfunction sleep(');
  assert.notEqual(end, -1);

  const context = vm.createContext({document});
  vm.runInContext(source.slice(0, end), context);

  const message = '<img src=x onerror=alert(1)>';
  context.waitingStatus(message);

  const status = elements.get('status');
  assert.equal(status.textContent, message);
  assert.equal(status.html, undefined);
  assert.equal(status.children[1].className, 'loader');
  assert.equal(elements.get('waiting-popover-message').textContent, message);
});
