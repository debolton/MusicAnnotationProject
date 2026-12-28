(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  async function api(path, options = {}) {
    const r = await fetch('/api/premove-training/' + path, { cache: 'no-store', ...options });
    if (!r.ok) {
      let d;
      try { d = await r.json(); } catch { /* non-JSON error body */ }
      throw Error(d?.detail || 'HTTP ' + r.status);
    }
    return r.json();
  }

  async function loadStages() {
    const items = await api('stages');
    $('stage-list').replaceChildren(...items.map(i => {
      const li = document.createElement('li');
      li.textContent = `${i.priority}: ${i.stage} — ${i.status}`;
      return li;
    }));
  }

  $('load-spec').addEventListener('click', async () => {
    $('spec-status').textContent = 'Working...';
    try {
      const d = await api('specification');
      $('lock-id').value = d.lock_id;
      $('spec-report').textContent = JSON.stringify(d.specification, null, 2);
      $('predictor-columns').value = d.specification.predictors.join('\n');
      $('spec-status').textContent = 'Loaded. Development-only.';
    } catch (e) {
      $('spec-status').textContent = 'Blocked: ' + e.message;
    }
  });

  $('check-predictors').addEventListener('click', async () => {
    const columns = $('predictor-columns').value.split('\n').map(s => s.trim()).filter(Boolean);
    try {
      await api('validate-predictors', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ columns }),
      });
      $('predictor-status').textContent = 'Valid: every column is allowlisted.';
    } catch (e) {
      $('predictor-status').textContent = 'Blocked: ' + e.message;
    }
  });

  let busy = false;
  const chosen = () => [...document.querySelectorAll('#dataset-list input:checked')].map(x => x.value);
  function update() {
    const count = document.querySelectorAll('#dataset-list input[type=checkbox]').length;
    $('select-all').disabled = busy || !count;
    $('clear-selection').disabled = busy || !count;
    $('inspect').disabled = busy || chosen().length !== 1;
    $('create-cohort').disabled = busy || chosen().length < 2;
  }
  async function execute(status, report, fn) {
    busy = true; update();
    $(status).textContent = 'Working...';
    if (report) $(report).textContent = '';
    try {
      const d = await fn();
      $(status).textContent = 'Completed. Development-only.';
      if (report) $(report).textContent = JSON.stringify(d, null, 2);
      return d;
    } catch (e) {
      $(status).textContent = 'Blocked: ' + e.message;
      return null;
    } finally { busy = false; update(); }
  }
  async function refresh() {
    await execute('dataset-status', null, async () => {
      const d = await api('datasets');
      const details = new Map((d.dataset_details || []).map(x => [x.dataset_id, x]));
      $('dataset-list').replaceChildren();
      for (const id of d.datasets) {
        const detail = details.get(id) || {};
        const pages = (detail.pages || []).slice(0, 3).join(', ') || 'Dataset ' + id.slice(0, 8);
        const label = document.createElement('label');
        const box = document.createElement('input');
        box.type = 'checkbox'; box.value = id; box.addEventListener('change', update);
        label.append(box, document.createTextNode(
          (detail.batch_name ? detail.batch_name + ' · ' : '') + pages + ' · ' + id.slice(-8)));
        $('dataset-list').append(label);
      }
      $('dataset-status').textContent = d.datasets.length + ' dataset(s) found; ' + (d.excluded || 0) + ' excluded.';
      return d;
    });
  }
  const post = body => ({ method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  $('refresh').addEventListener('click', refresh);
  $('select-all').addEventListener('click', () => { document.querySelectorAll('#dataset-list input').forEach(x => { x.checked = true; }); update(); });
  $('clear-selection').addEventListener('click', () => { document.querySelectorAll('#dataset-list input').forEach(x => { x.checked = false; }); update(); });
  $('inspect').addEventListener('click', () => execute('dataset-status', 'dataset-report', () => api('inspect?dataset_id=' + encodeURIComponent(chosen()[0]))));
  $('create-cohort').addEventListener('click', async () => {
    const d = await execute('cohort-status', 'cohort-report', () => api('cohorts', post({ dataset_ids: chosen() })));
    if (d?.cohort_id) $('cohort-id').value = d.cohort_id;
  });
  $('inspect-cohort').addEventListener('click', () => execute('cohort-status', 'cohort-report', () => api('cohorts/' + encodeURIComponent($('cohort-id').value.trim()))));
  let currentRun = null;
  function showResult(d) {
    const result = d.result || d;
    $('train-report').textContent = JSON.stringify(result, null, 2);
    const body = $('gate-table').querySelector('tbody');
    body.replaceChildren();
    const gates = result.gates;
    for (const r of gates?.results || []) {
      const tr = document.createElement('tr');
      for (const v of [r.gate, r.value == null ? '—' : Number(r.value).toPrecision(4), r.limit, r.status]) {
        const td = document.createElement('td'); td.textContent = v; tr.append(td);
      }
      body.append(tr);
    }
    $('gate-note').textContent = gates ? `${gates.overall}. ${gates.caveats.join(' ')}` : '';
  }
  async function refreshRuns() {
    try {
      const d = await api('runs');
      const items = d.runs.map(r => {
        const b = document.createElement('button');
        b.type = 'button';
        b.textContent = `${r.arm.toUpperCase()} · cohort ${r.cohort_id.slice(-8)} · ${r.gates || 'no gates'}`;
        b.addEventListener('click', async () => { currentRun = r.run_id; showResult(await api('runs/' + r.run_id)); });
        return b;
      });
      $('run-list').replaceChildren(...items);
      const active = d.active[0];
      if (active) { currentRun = active.run_id; $('train-status').textContent = 'Job running...'; poll(active.run_id); }
    } catch (e) { $('train-status').textContent = 'Blocked: ' + e.message; }
  }
  $('refresh-runs').addEventListener('click', refreshRuns);
  $('cancel-run').addEventListener('click', () => execute('train-status', null, () => api('runs/' + currentRun + '/cancel', { method: 'POST' })));
  const STAGES = { loading_cohort: 'Loading cohort', loading_pages: 'Loading observed pages', building_patches: 'Preparing patches',
    waiting_for_gpu: 'Waiting for GPU', training_fold: 'Training', epoch_complete: 'Training', scoring_heldout: 'Scoring held-out groups',
    calibrating: 'Calibrating (cross-fitted)', evaluating: 'Evaluating policy and gates', publishing: 'Saving result' };
  function describe(d) {
    if (d.state !== 'running') return 'Job ' + d.state + (d.error ? ': ' + d.error : '');
    const parts = [STAGES[d.stage] || 'Working'];
    if (d.device) parts[0] += ' on ' + (d.device === 'cpu' ? 'CPU' : 'GPU (' + d.device + ')');
    if (d.fold) parts.push(`fold ${d.fold}/${d.folds_total}`);
    if (d.epochs_total && d.epoch !== undefined && d.fold) parts.push(`epoch ${d.epoch}/${d.epochs_total}`);
    if (d.latest_loss !== undefined && d.epoch) parts.push('loss ' + Number(d.latest_loss).toFixed(4));
    if (d.progress_percent !== undefined) parts.push(d.progress_percent + '%');
    if (d.candidates) parts.push(`${d.candidates.toLocaleString()} candidates, ${d.source_groups} groups`);
    if (d.warning) parts.push('WARNING: ' + d.warning);
    return parts.join(' · ');
  }
  let polling = null;
  async function poll(runId) {
    clearInterval(polling);
    polling = setInterval(async () => {
      try {
        const d = await api('runs/' + runId);
        $('train-status').textContent = describe(d);
        if (d.state === 'running') $('train-report').textContent = JSON.stringify(d, null, 2);
        if (d.state !== 'running') {
          clearInterval(polling);
          showResult(d);
          refreshRuns();
        }
      } catch (e) { clearInterval(polling); $('train-status').textContent = 'Blocked: ' + e.message; }
    }, 5000);
  }
  for (const [button, arm] of [['train-oof', 'b1'], ['train-t1', 't1']]) {
    $(button).addEventListener('click', async () => {
      const d = await execute('train-status', null, () => api('train-oof', post({ cohort_id: $('cohort-id').value.trim(), arm })));
      if (d?.run_id) { currentRun = d.run_id; $('train-status').textContent = 'Job running...'; poll(d.run_id); }
    });
  }
  refresh();
  refreshRuns();

  loadStages().catch(e => { $('spec-status').textContent = 'Blocked: ' + e.message; });
})();
