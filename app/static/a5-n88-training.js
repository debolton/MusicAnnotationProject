(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const api = async (path, options = {}) => {
    const response = await fetch('/api/a5-n88-training/' + path, { cache: 'no-store', ...options });
    if (!response.ok) {
      let body;
      try { body = await response.json(); } catch { /* Non-JSON errors are reported by status. */ }
      throw Error(body?.detail || `HTTP ${response.status}`);
    }
    return response.json();
  };
  const post = value => ({
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(value),
  });
  const selected = () => [...document.querySelectorAll('#release-list input:checked')].map(box => box.value);
  let activeRun = null;
  let polling = null;
  let busy = false;
  let cohortRows = [];
  let cohortRequest = 0;

  function updateButtons() {
    $('create-cohort').disabled = busy || selected().length < 3;
    $('train').disabled = busy || !$('cohort-id').value;
    $('cancel').disabled = !activeRun;
    $('build-labels').disabled = busy || !$('n87-source').value;
  }

  async function refreshSources() {
    $('source-status').textContent = 'Loading committed N87 releases...';
    try {
      const pprintRunId = $('pprint-run').value;
      const response = await api('sources' + (pprintRunId
        ? `?pprint_run_id=${encodeURIComponent(pprintRunId)}` : ''));
      const select = $('n87-source');
      select.replaceChildren(new Option('Select an N87 release', ''));
      for (const source of response.sources) {
        select.add(new Option(
          `${source.pages} page(s) · ${String(source.source_lock || '').slice(0, 12)} · ` +
          `${source.release_id.slice(0, 12)}`,
          source.release_id
        ));
      }
      $('source-status').textContent = `${response.sources.length} N87 release(s) ready for labelling.` +
        (response.excluded ? ` ${response.excluded} hidden (already labelled, no labels exist or pre-flight failed).` : '');
    } catch (error) {
      $('source-status').textContent = 'Could not load N87 releases: ' + error.message;
      updateButtons();
      return false;
    }
    updateButtons();
    return true;
  }

  async function refresh() {
    $('release-status').textContent = 'Loading committed label releases...';
    try {
      const response = await api('datasets');
      const name = item => item.source_groups.join(', ') +
        ` · p_print ${item.pprint_run_id?.slice(0, 8) || 'frozen/legacy'}`;
      const datasets = [...response.datasets].sort((a, b) =>
        name(a).localeCompare(name(b), undefined, {sensitivity: 'base'}) || a.release_id.localeCompare(b.release_id));
      $('release-list').replaceChildren(...datasets.map(item => {
        const label = document.createElement('label');
        const checkbox = document.createElement('input');
        checkbox.type = 'checkbox';
        checkbox.value = item.release_id;
        checkbox.addEventListener('change', updateButtons);
        label.append(
          checkbox,
          document.createTextNode(
            ` ${item.pages} page(s) · ${name(item)} · ` +
            `${item.print.toLocaleString()} PRINT / ${item.annotation.toLocaleString()} ANNOTATION · ` +
            `${item.release_id.slice(0, 12)}`
          )
        );
        return label;
      }));
      $('release-status').textContent =
        `${response.datasets.length} provisional release(s). Select releases spanning at least three source groups.` +
        (response.excluded ? ` ${response.excluded} hidden (failed validation or not designated for model training).` : '');
    } catch (error) {
      $('release-status').textContent = 'Could not load releases: ' + error.message;
    }
    updateButtons();
  }

  function renderCohorts(choice) {
    const select = $('cohort-id');
    select.replaceChildren(new Option('Select a cohort', ''));
    for (const cohort of cohortRows) {
      select.add(new Option(
        `${cohort.pages} pages · ${cohort.source_groups.length} groups · ` +
        `p_print ${cohort.pprint_run_id?.slice(0, 8) || 'frozen/legacy'} · ${cohort.cohort_id.slice(0, 10)}`,
        cohort.cohort_id
      ));
    }
    if (cohortRows.some(cohort => cohort.cohort_id === choice)) select.value = choice;
    updateCohortSummary();
  }

  function updateCohortSummary() {
    const cohort = cohortRows.find(row => row.cohort_id === $('cohort-id').value);
    $('cohort-summary').textContent = cohort
      ? `Pages: ${cohort.pages} | Source groups: ${cohort.source_groups.length} | ID: ${cohort.cohort_id}`
      : 'Choose a cohort to see its details.';
    updateButtons();
  }

  async function refreshCohorts() {
    const request = ++cohortRequest;
    try {
      const response = await api('cohorts');
      if (request !== cohortRequest) return;
      cohortRows = response.cohorts;
      renderCohorts($('cohort-id').value);
      $('cohort-list-status').textContent = `${cohortRows.length} saved cohort(s).`;
    } catch (error) {
      if (request === cohortRequest) $('cohort-list-status').textContent = 'Could not load cohorts: ' + error.message;
    }
  }

  async function refreshPremoveRuns() {
    try {
      const response = await api('premove-runs');
      const select = $('premove-run');
      const previous = select.value;
      select.replaceChildren(new Option('None — existing 12-channel model', ''));
      for (const run of response.runs) {
        select.add(new Option(
          `${run.arm.toUpperCase()} · p_print ${run.pprint_run_id?.slice(0, 8) || 'frozen/legacy'} · ` +
          run.run_id.slice(0, 12),
          run.run_id
        ));
      }
      if (response.runs.some(run => run.run_id === previous)) select.value = previous;
      $('premove-run-status').textContent = `${response.runs.length} completed p_remove run(s).`;
    } catch (error) {
      $('premove-run-status').textContent = 'Could not load p_remove runs: ' + error.message;
    }
  }

  async function refreshPprintRuns() {
    try {
      const response = await fetch('/api/pprint-training/final-runs', { cache: 'no-store' });
      if (!response.ok) throw Error(`HTTP ${response.status}`);
      const data = await response.json();
      const select = $('pprint-run');
      const previous = select.value;
      select.replaceChildren(new Option('Frozen incumbent p_print', ''));
      const runs = (data.runs || []).filter(run => run.status === 'FINAL_DEVELOPMENT_SCORED');
      for (const run of runs) {
        select.add(new Option(`Challenger · ${run.run_id.slice(0, 12)}`, run.run_id));
      }
      if (runs.some(run => run.run_id === previous)) select.value = previous;
      $('pprint-run-status').textContent = `${runs.length} completed p_print challenger run(s).`;
    } catch (error) {
      $('pprint-run-status').textContent = 'Could not load p_print runs: ' + error.message;
    }
  }

  $('refresh').addEventListener('click', refresh);
  $('refresh-sources').addEventListener('click', refreshSources);
  $('refresh-pprint-runs').addEventListener('click', refreshPprintRuns);
  $('pprint-run').addEventListener('change', refreshSources);
  $('refresh-cohorts').addEventListener('click', () => refreshCohorts());
  $('refresh-premove-runs').addEventListener('click', refreshPremoveRuns);
  $('cohort-id').addEventListener('change', updateCohortSummary);
  $('n87-source').addEventListener('change', updateButtons);
  $('build-labels').addEventListener('click', async () => {
    busy = true;
    updateButtons();
    $('source-status').textContent = 'Verifying paired release provenance and building labels...';
    $('label-report').textContent = '';
    try {
      const result = await api('label-releases', post({
        release_id: $('n87-source').value,
        pprint_run_id: $('pprint-run').value || null,
      }));
      $('label-report').textContent = JSON.stringify(result, null, 2);
      const skipped = (result.skipped_pages || []).length;
      const status = result.status === 'NO_SUPERVISED_PAGES'
        ? `No labelled release created: all ${skipped} page(s) had no supervised candidates.`
        : `Provisional labels committed; ${skipped} page(s) skipped. This does not authorize training or promotion.`;
      await refresh();
      const sourcesRefreshed = await refreshSources();
      $('source-status').textContent = sourcesRefreshed ? status : status + ' ' + $('source-status').textContent;
    } catch (error) {
      $('source-status').textContent = 'Label build blocked: ' + error.message;
    } finally {
      busy = false;
      updateButtons();
    }
  });
  $('create-cohort').addEventListener('click', async () => {
    busy = true;
    updateButtons();
    $('release-status').textContent = 'Verifying releases and assigning source-group folds...';
    try {
      const cohort = await api('cohorts', post({ release_ids: selected() }));
      cohortRows = [...cohortRows.filter(row => row.cohort_id !== cohort.cohort_id), cohort];
      renderCohorts(cohort.cohort_id);
      $('cohort-report').textContent = JSON.stringify(cohort, null, 2);
      $('release-status').textContent = 'Cohort verified. Training remains development-only.';
      await refreshCohorts();
    } catch (error) {
      $('release-status').textContent = 'Cohort blocked: ' + error.message;
    } finally {
      busy = false;
      updateButtons();
    }
  });

  const STAGES = {
    loading_cohort: 'Loading cohort', caching_pages: 'Caching pages', training: 'Training', scoring: 'Scoring held-out folds',
    saving_fold: 'Saving fold models', fold_complete: 'Saving fold models',
    calibrating: 'Calibrating', saving_results: 'Saving results', completed: 'Completed',
  };

  function duration(value) {
    const total = Math.max(0, Math.round(Number(value) || 0));
    const hours = Math.floor(total / 3600);
    const minutes = Math.floor(total % 3600 / 60);
    const seconds = total % 60;
    return hours ? `${hours}h ${minutes}m ${seconds}s` : minutes ? `${minutes}m ${seconds}s` : `${seconds}s`;
  }

  function renderRun(run) {
    const state = run.state || 'unknown';
    activeRun = state === 'running' ? run.run_id : null;
    const stage = STAGES[run.stage] || run.stage || 'Working';
    const model = run.model === 'whole' ? 'whole-development model'
      : run.fold ? `fold ${run.fold}/${run.folds || '—'}` : '';
    $('run-status').textContent = state === 'running'
      ? `${stage}${model ? ' · ' + model : ''} · ${Number(run.progress || 0)}%` +
        (run.elapsed !== undefined ? ` · elapsed ${duration(run.elapsed)}` : '')
      : `Run ${state}${run.error ? ': ' + run.error : ''}`;
    const detail = [];
    if (run.stage === 'caching_pages') detail.push(`page ${run.pages_cached || 0}/${run.pages_total || '—'}`);
    if (run.epoch) detail.push(`epoch ${run.epoch}/${run.epochs || '—'}`);
    if (run.batches) detail.push(`batch ${run.batch || 0}/${run.batches}`);
    if (run.samples_per_second) detail.push(`${Number(run.samples_per_second).toLocaleString()} samples/s`);
    if (run.loss != null) {
      detail.push(`loss ${Number(run.loss).toFixed(4)}`);
    }
    if (run.model_eta_seconds !== undefined && run.stage === 'training') {
      detail.push(`model ETA ${duration(run.model_eta_seconds)}`);
    }
    if (run.stage_elapsed !== undefined) detail.push(`in this step ${duration(run.stage_elapsed)}`);
    $('run-detail').textContent = state === 'running' ? detail.join(' · ') : '';
    const timing = [];
    if (run.batch_data_seconds !== undefined) {
      const compute = run.batch_compute_host_seconds !== undefined
        ? `host compute ${duration(run.batch_compute_host_seconds)}`
        : `GPU ${duration(run.batch_gpu_seconds)}`;
      timing.push(`this epoch so far: data and transfer ${duration(run.batch_data_seconds)}, ${compute}`);
    }
    if (run.status_upload_error) timing.push(`status upload failed: ${run.status_upload_error}`);
    if (run.page_fetches) {
      timing.push(`${run.page_fetches} page archive download(s), ${duration(run.page_fetch_seconds)} total`);
    }
    const totals = Object.entries(run.stage_seconds || {})
      .map(([name, seconds]) => `${STAGES[name] || name} ${duration(seconds)}`);
    if (totals.length) timing.push('time per step: ' + totals.join(', '));
    $('run-timing').textContent = timing.join(' | ');
    if (/^[a-f0-9]{64}$/.test(run.run_id || '')) {
      $('training-timing-log').href = '/api/a5-n88-training/runs/' + run.run_id + '/timings';
      $('training-timing-log').hidden = false;
    }
    if (run.training_timing_last_epoch) {
      $('training-timing').textContent = JSON.stringify(run.training_timing_last_epoch, null, 2);
    }
    const log = $('run-log');
    const atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 8;
    log.textContent = (run.log || []).map(line => `[${duration(line.elapsed)}] ${line.message}`).join('\n');
    if (atBottom) log.scrollTop = log.scrollHeight;
    $('progress').hidden = state !== 'running';
    $('progress').value = Number(run.progress || 0);
    if (run.result) $('result-report').textContent = JSON.stringify(run.result, null, 2);
    if (state !== 'running') clearInterval(polling);
    updateButtons();
  }

  async function poll(runId) {
    clearInterval(polling);
    const check = async () => {
      try { renderRun(await api('runs/' + encodeURIComponent(runId))); }
      catch (error) {
        $('run-status').textContent = 'Could not read run status: ' + error.message;
        clearInterval(polling);
      }
    };
    await check();
    polling = setInterval(check, 2000);
  }

  $('train').addEventListener('click', async () => {
    busy = true;
    updateButtons();
    $('result-report').textContent = '';
    try {
      const run = await api('train', post({
        cohort_id: $('cohort-id').value,
        premove_run_id: $('premove-run').value || null,
      }));
      activeRun = run.run_id;
      await poll(run.run_id);
    } catch (error) {
      $('run-status').textContent = 'Training blocked: ' + error.message;
    } finally {
      busy = false;
      updateButtons();
    }
  });

  $('cancel').addEventListener('click', async () => {
    if (!activeRun) return;
    try {
      await api(`runs/${encodeURIComponent(activeRun)}/cancel`, { method: 'POST' });
      $('run-status').textContent = 'Cancellation requested; the active batch will stop safely.';
    } catch (error) {
      $('run-status').textContent = 'Cancel blocked: ' + error.message;
    }
  });

  refresh();
  refreshSources();
  refreshCohorts();
  refreshPprintRuns();
  refreshPremoveRuns();
})();
