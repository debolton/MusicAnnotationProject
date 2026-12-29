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

  function updateButtons() {
    $('create-cohort').disabled = busy || selected().length < 3;
    $('train').disabled = busy || !$('cohort-id').value;
    $('cancel').disabled = !activeRun;
    $('build-labels').disabled = busy || !$('n87-source').value;
  }

  async function refreshSources() {
    $('source-status').textContent = 'Loading committed N87 releases...';
    try {
      const response = await api('sources');
      const select = $('n87-source');
      select.replaceChildren(new Option('Select an N87 release', ''));
      for (const source of response.sources) {
        const labelState = source.labels_built ? ' · labels already built'
          : source.no_labels_exist ? ' · no labels exist' : '';
        const option = new Option(
          `${source.pages} page(s) · ${String(source.source_lock || '').slice(0, 12)} · ` +
          `${source.release_id.slice(0, 12)}${labelState}`,
          source.release_id
        );
        option.disabled = source.labels_built || source.no_labels_exist;
        select.add(option);
      }
      $('source-status').textContent = `${response.sources.length} committed N87 release(s).`;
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
      const name = item => item.source_groups.join(', ');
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
        `${response.datasets.length} provisional release(s). Select releases spanning at least three source groups.`;
    } catch (error) {
      $('release-status').textContent = 'Could not load releases: ' + error.message;
    }
    updateButtons();
  }

  $('refresh').addEventListener('click', refresh);
  $('refresh-sources').addEventListener('click', refreshSources);
  $('n87-source').addEventListener('change', updateButtons);
  $('build-labels').addEventListener('click', async () => {
    busy = true;
    updateButtons();
    $('source-status').textContent = 'Verifying paired release provenance and building labels...';
    $('label-report').textContent = '';
    try {
      const result = await api('label-releases', post({ release_id: $('n87-source').value }));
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
      $('cohort-id').value = cohort.cohort_id;
      $('cohort-report').textContent = JSON.stringify(cohort, null, 2);
      $('release-status').textContent = 'Cohort verified. Training remains development-only.';
    } catch (error) {
      $('release-status').textContent = 'Cohort blocked: ' + error.message;
    } finally {
      busy = false;
      updateButtons();
    }
  });

  function renderRun(run) {
    const state = run.state || 'unknown';
    activeRun = state === 'running' ? run.run_id : null;
    $('run-status').textContent = state === 'running'
      ? `${run.stage || 'Working'} · fold ${run.fold || '—'}/${run.folds || '—'} · ` +
        `epoch ${run.epoch || '—'}/${run.epochs || '—'} · ${Number(run.progress || 0)}%`
      : `Run ${state}${run.error ? ': ' + run.error : ''}`;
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
    polling = setInterval(check, 3000);
  }

  $('train').addEventListener('click', async () => {
    busy = true;
    updateButtons();
    $('result-report').textContent = '';
    try {
      const run = await api('train', post({ cohort_id: $('cohort-id').value }));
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
})();
