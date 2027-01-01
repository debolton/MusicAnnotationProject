const assert = require('node:assert/strict');
const fs = require('node:fs');
const test = require('node:test');

const read = path => fs.readFileSync(`app/templates/${path}`, 'utf8');

test('model navigation uses descriptive labels without changing routes', () => {
  const header = read('partials/header.html');
  for (const [route, label] of [
    ['/pprint-training', 'Print detection trainer'],
    ['/premove-training', 'Residual removal trainer'],
    ['/api/a5-n88-training/a5-n88-trainer', 'Contextual cleanup trainer']
  ]) {
    assert.ok(header.includes(`href="${route}"`));
    assert.ok(header.includes(`<b>${label}</b>`));
  }
});

test('trainer and comparison pages use consistent model names', () => {
  for (const [file, text] of [
    ['training_library.html', 'Annotation Detection Training Library'],
    ['pprint_training_ui.html', 'Print Detection Challenger Trainer'],
    ['premove_training_ui.html', 'Residual Removal Challenger Trainer'],
    ['a5_n88_trainer.html', 'Contextual Cleanup CNN Trainer'],
    ['mart_ablation_viewer.html', 'Print detection model'],
    ['mart_ablation_viewer.html', 'Residual removal model'],
    ['mart_ablation_viewer.html', 'Contextual cleanup model'],
    ['paired_scan_ingestion.html', 'annotation mask review']
  ]) {
    assert.ok(read(file).includes(text), `${file} should contain ${text}`);
  }
});

test('each application page uses the shared home-page hero and note', () => {
  for (const file of fs.readdirSync('app/templates').filter(name => name.endsWith('.html'))) {
    const html = read(file);
    assert.match(html, /href=["']\/static\/style\.css["']/, `${file} should load shared styles`);
    assert.match(html, /class=["'][^"']*\bhero-panel\b/, `${file} should use the shared hero`);
    assert.match(html, /class=["'][^"']*\bhero-note\b/, `${file} should include a hero note`);
  }
});
