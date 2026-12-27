'use strict';

(() => {
  const $ = id => document.getElementById(id);
  const form = $('psi-upload');
  const inputs = [$('psi-clean'), $('psi-returned')];
  let pages = null;
  let matches = [];
  let revision = 0;
  let working = false;

  function status(text, error = false) {
    $('psi-upload-status').textContent = text;
    $('psi-upload-status').classList.toggle('error', error);
  }

  async function post(path, body) {
    const response = await fetch('/api/paired-scan-ingestion' + path, {
      method: 'POST', credentials: 'same-origin', body
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(typeof result.detail === 'string' ? result.detail : JSON.stringify(result.detail));
    }
    return result;
  }

  function thumbnail(page) {
    const img = document.createElement('img');
    img.src = 'data:image/png;base64,' + page.thumbnail;
    img.alt = page.name;
    const label = document.createElement('span');
    label.textContent = page.name;
    const item = document.createElement('div');
    item.className = 'psi-match-thumbnail';
    item.append(img, label);
    return item;
  }

  function assign(cleanIndex, returnedIndex) {
    if (returnedIndex !== null) {
      const previous = matches.indexOf(returnedIndex);
      if (previous !== -1) matches[previous] = null;
    }
    matches[cleanIndex] = returnedIndex;
    render();
  }

  function render() {
    const rows = $('psi-match-rows');
    const returned = $('psi-returned-pages');
    rows.replaceChildren();
    returned.replaceChildren();
    pages.clean.forEach((page, index) => {
      const row = document.createElement('div');
      row.className = 'psi-match-row';
      row.append(thumbnail(page));
      const target = document.createElement('div');
      target.className = 'psi-match-target';
      target.addEventListener('dragover', event => event.preventDefault());
      target.addEventListener('drop', event => {
        event.preventDefault();
        const value = event.dataTransfer.getData('text/plain');
        if (!/^\d+$/.test(value)) return;
        const selected = Number(value);
        if (selected < pages.returned.length) assign(index, selected);
      });
      if (matches[index] !== null) {
        target.append(thumbnail(pages.returned[matches[index]]));
      } else {
        target.textContent = 'Drop returned page here';
      }
      const label = document.createElement('label');
      label.textContent = `Returned page for ${page.name} `;
      const select = document.createElement('select');
      select.add(new Option('Unmatched', ''));
      pages.returned.forEach((candidate, i) => select.add(new Option(`${i + 1}. ${candidate.name}`, String(i))));
      select.value = matches[index] === null ? '' : String(matches[index]);
      select.addEventListener('change', () => assign(index, select.value === '' ? null : Number(select.value)));
      label.append(select);
      target.append(label);
      row.append(target);
      rows.append(row);
    });
    pages.returned.forEach((page, index) => {
      const item = thumbnail(page);
      item.draggable = true;
      item.addEventListener('dragstart', event => event.dataTransfer.setData('text/plain', String(index)));
      const usage = document.createElement('small');
      usage.textContent = `${index + 1}. ${matches.includes(index) ? 'Matched (drag to reassign)' : 'Unmatched'}`;
      item.append(usage);
      returned.append(item);
    });
    const count = matches.filter(value => value !== null).length;
    $('psi-match-status').textContent = `${count} of ${pages.clean.length} clean pages matched; ${pages.returned.length - count} returned pages unmatched.`;
    $('psi-submit').disabled = working || count !== pages.clean.length || count !== pages.returned.length;
  }

  inputs.forEach((input, index) => input.addEventListener('change', () => {
    revision++;
    pages = null;
    $('psi-matching').hidden = true;
    $('psi-submit').disabled = true;
    $(`psi-${index ? 'returned' : 'clean'}-count`).textContent = `${input.files.length} file(s)`;
    status('Files changed. Preview and match the pages again.');
  }));

  $('psi-preview').addEventListener('click', async () => {
    if (working) return;
    if (inputs.some(input => !input.files.length)) {
      status('Choose both clean and returned files first.', true);
      return;
    }
    const currentRevision = revision;
    const data = new FormData();
    inputs.forEach(input => Array.from(input.files).forEach(file => data.append(input.name, file)));
    working = true;
    $('psi-preview').disabled = true;
    $('psi-submit').disabled = true;
    status('Preparing page thumbnails...');
    try {
      const result = await post('/preview', data);
      if (revision !== currentRevision) return;
      pages = result;
      matches = pages.clean.map(page => {
        const cleanCount = pages.clean.filter(candidate => candidate.stem === page.stem).length;
        const found = pages.returned.map((candidate, i) => candidate.stem === page.stem ? i : -1).filter(i => i !== -1);
        return cleanCount === 1 && found.length === 1 ? found[0] : null;
      });
      $('psi-matching').hidden = false;
      status('Check the suggested matches before importing.');
    } catch (error) {
      pages = null;
      $('psi-matching').hidden = true;
      status(error.message, true);
    } finally {
      working = false;
      $('psi-preview').disabled = false;
      if (pages) render();
    }
  });

  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (working || !pages || matches.includes(null) || matches.length !== pages.returned.length) return;
    const data = new FormData(form);
    data.append('pairs', JSON.stringify(matches));
    working = true;
    inputs.forEach(input => { input.disabled = true; });
    $('psi-preview').disabled = true;
    $('psi-submit').disabled = true;
    status('Importing and queuing the batch...');
    try {
      const result = await post('/batches/process', data);
      location.assign('/paired-scan-review?batch=' + encodeURIComponent(result.batch_id));
    } catch (error) {
      status(error.message, true);
      working = false;
      inputs.forEach(input => { input.disabled = false; });
      $('psi-preview').disabled = false;
      render();
    }
  });
})();
