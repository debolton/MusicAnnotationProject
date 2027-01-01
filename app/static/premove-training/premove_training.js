(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const api = AppCommon.apiClient('/api/premove-training/');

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
      const labels = d.datasets.map(id => {
        const detail = details.get(id) || {};
        const pages = (detail.pages || []).slice(0, 3).join(', ') || 'Dataset ' + id.slice(0, 8);
        return [id, (detail.batch_name ? detail.batch_name + ' · ' : '') + pages + ' · ' + id.slice(-8)];
      });
      labels.sort((a, b) => a[1].localeCompare(b[1], undefined, {sensitivity: 'base'}) || a[0].localeCompare(b[0]));
      for (const [id, name] of labels) {
        const label = document.createElement('label');
        const box = document.createElement('input');
        box.type = 'checkbox'; box.value = id; box.addEventListener('change', update);
        label.append(box, document.createTextNode(name));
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
  let timingRequest = 0;
  function showTiming(d, runId) {
    const request = ++timingRequest;
    if (runId) {
      $('training-timing-log').href = '/api/premove-training/runs/' + runId + '/timings';
      $('training-timing-log').hidden = false;
    }
    if (d.training_timing_last_epoch) {
      $('training-timing').textContent = JSON.stringify(d.training_timing_last_epoch, null, 2);
    } else {
      $('training-timing').textContent = 'Loading saved timings...';
      api('runs/' + runId + '/timings').then(log => {
        if (currentRun !== runId || request !== timingRequest) return;
        const latest = log.records.at(-1);
        $('training-timing').textContent = latest ? JSON.stringify(latest, null, 2) : 'No timing recorded yet.';
      }).catch(e => {
        if (currentRun === runId && request === timingRequest) $('training-timing').textContent = 'Timing log unavailable: ' + e.message;
      });
    }
  }
  function showResult(d) {
    const result = d.result || d;
    $('train-report').textContent = JSON.stringify(result, null, 2);
    const comparison = $('comparison-table').querySelector('tbody');
    comparison.replaceChildren();
    const evaluation = result.evaluation || {};
    const challenger = evaluation['challenger_' + (result.arm || 'b1')] || {};
    const incumbent = evaluation.incumbent_b0 || {};
    for (const [name, side] of [['Frozen incumbent B0', incumbent], ['Challenger ' + String(result.arm || '').toUpperCase(), challenger]]) {
      const pooled = side.pooled || {};
      const tr = document.createElement('tr');
      for (const value of [name, side.status || 'NOT EVALUATED',
        pooled.removed ?? '—', pooled.correct_remove ?? '—', pooled.false_remove ?? '—',
        pooled.uncertain_removed ?? '—']) {
        const td = document.createElement('td'); td.textContent = typeof value === 'number' ? value.toLocaleString() : String(value); tr.append(td);
      }
      comparison.append(tr);
    }
    $('train-status').textContent = `OOF: ${result.oof_status || 'COMPLETED'} · Whole model: ${result.whole_model_status || 'NOT TRAINED'} · ${result.gates?.overall || 'No gate result'}`;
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
        const card = document.createElement('div');
        const b = document.createElement('button');
        b.type = 'button';
        b.textContent = `${String(r.arm || '?').toUpperCase()} · cohort ${String(r.cohort_id || '?').slice(-8)} · ${r.gates || r.state || 'incomplete'}`;
        b.addEventListener('click', async () => {
          currentRun = r.run_id;
          const status = await api('runs/' + r.run_id);
          showTiming(status, r.run_id);
          if (status.state === 'completed' || status.result) showResult(status);
          else {
            $('train-status').textContent = describe(status);
            $('train-report').textContent = JSON.stringify(status, null, 2);
          }
        });
        card.append(b);
        if (r.state !== 'completed' && r.state !== 'running') {
          const resume = document.createElement('button'); resume.type = 'button'; resume.textContent = 'Resume';
          resume.addEventListener('click', async () => {
            resume.disabled = true;
            try { const job = await api('runs/' + r.run_id + '/resume', { method: 'POST' }); currentRun = job.run_id; $('train-status').textContent = 'Resuming verified folds...'; poll(job.run_id); }
            catch (e) { $('train-status').textContent = 'Resume blocked: ' + e.message; resume.disabled = false; }
          });
          const del = document.createElement('button'); del.type = 'button'; del.textContent = 'Delete partial run';
          del.addEventListener('click', async () => {
            if (prompt('Type the full run ID to delete this incomplete run:', '') !== r.run_id) return;
            del.disabled = true;
            try { await api('runs/' + r.run_id + '/delete-partial', post({ confirm_run_id: r.run_id })); await refreshRuns(); }
            catch (e) { $('train-status').textContent = 'Deletion blocked: ' + e.message; del.disabled = false; }
          });
          card.append(resume, del);
        }
        return card;
      });
      $('run-list').replaceChildren(...items);
      const active = d.active[0];
      if (active) { currentRun = active.run_id; $('train-status').textContent = 'Job running...'; poll(active.run_id); }
    } catch (e) { $('train-status').textContent = 'Blocked: ' + e.message; }
  }
  $('refresh-runs').addEventListener('click', refreshRuns);
  $('cancel-run').addEventListener('click', () => execute('train-status', null, () => api('runs/' + currentRun + '/cancel', { method: 'POST' })));
  const STAGES = { loading_cohort: 'Loading cohort', loading_pages: 'Loading observed pages', building_patches: 'Preparing patches',
    waiting_for_gpu: 'Waiting for GPU', training_fold: 'Training', training_batch: 'Training', epoch_complete: 'Training', scoring_heldout: 'Scoring held-out groups',
    verified_fold_saved: 'Saving verified fold', training_whole_model: 'Training whole-cohort model',
    calibrating: 'Calibrating (cross-fitted)', evaluating: 'Evaluating policy and gates', publishing: 'Saving result' };
  function describe(d) {
    if (d.state !== 'running') return 'Job ' + d.state + (d.error ? ': ' + d.error : '') +
      (d.status_upload_error ? ' · status upload failed: ' + d.status_upload_error : '');
    const parts = [STAGES[d.stage] || 'Working'];
    const trainingEpoch = d.stage === 'training_batch' || d.stage === 'epoch_complete';
    if (trainingEpoch && d.training_phase === 'whole_model') parts[0] = STAGES.training_whole_model;
    if (d.device) parts[0] += ' on ' + (d.device === 'cpu' ? 'CPU' : 'GPU (' + d.device + ')');
    if (d.mixed_precision) parts.push('FP16 mixed precision');
    if (d.fold) parts.push(`fold ${d.fold}/${d.folds_total}`);
    if (d.epochs_total && trainingEpoch) parts.push(`epoch ${d.epoch}/${d.epochs_total}`);
    if (trainingEpoch && d.batches) parts.push(`batch ${d.batch || 0}/${d.batches}`);
    if (trainingEpoch && d.latest_loss != null && d.epoch) {
      parts.push((d.stage === 'training_batch' && !d.loss_is_live ? 'last epoch loss ' : 'loss ') + Number(d.latest_loss).toFixed(4));
    }
    if (d.progress_percent !== undefined) parts.push(d.progress_percent + '%');
    if (d.candidates) parts.push(`${d.candidates.toLocaleString()} candidates, ${d.source_groups} groups`);
    if (d.warning) parts.push('WARNING: ' + d.warning);
    if (d.status_upload_error) parts.push('status upload failed: ' + d.status_upload_error);
    return parts.join(' · ');
  }
  let polling = null;
  async function poll(runId) {
    clearInterval(polling);
    polling = setInterval(async () => {
      try {
        const d = await api('runs/' + runId);
        showTiming(d, runId);
        $('train-status').textContent = describe(d);
        if (d.state === 'running') $('train-report').textContent = JSON.stringify(d, null, 2);
        if (d.state !== 'running') {
          clearInterval(polling);
          if (d.state === 'completed') showResult(d);
          else $('train-report').textContent = JSON.stringify(d, null, 2);
          refreshRuns();
        }
      } catch (e) { clearInterval(polling); $('train-status').textContent = 'Blocked: ' + e.message; }
    }, 5000);
  }
  for (const [button, arm] of [['train-oof', 'b1'], ['train-t1', 't1']]) {
    $(button).addEventListener('click', async () => {
      const d = await execute('train-status', null, () => api('train-oof', post({
        cohort_id: $('cohort-id').value.trim(), arm, mixed_precision: arm === 't1' && $('t1-mixed-precision').checked,
      })));
      if (d?.state === 'completed') { currentRun = d.run_id; showResult(d); showTiming(d, d.run_id); }
      else if (d?.run_id) { currentRun = d.run_id; $('train-status').textContent = 'Job running...'; poll(d.run_id); }
    });
  }
  refresh();
  refreshRuns();

  loadStages().catch(e => { $('spec-status').textContent = 'Blocked: ' + e.message; });
})();
