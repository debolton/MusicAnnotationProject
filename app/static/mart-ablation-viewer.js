(() => {
    'use strict';
    const $ = id => document.getElementById(id);
    const api = '/api/mart-ablation';
    const images = {
        observed: 'Observed', clean: 'Clean reference', seed: 'Reviewed seed mask',
        B0: 'B0: original frozen incumbent', CURRENT_INCUMBENT: 'Current production pack',
        CURRENT_MINUS_B0: 'Current production vs original B0: brighter (green) / darker (magenta)',
        B1: 'B1: print detection scores set to zero',
        B2: 'B2: residual removal intervention disabled', B3: 'B3: contextual cleanup disabled',
        B4: 'B4: residual removal oracle proxy', B5: 'B5: print detection oracle proxy',
        C0_INCUMBENTS: 'C0: current production pack',
        C1_PPRINT: 'C1: print detection challenger', C2_PREMOVE: 'C2: residual removal challenger',
        C3_N88: 'C3: contextual cleanup challenger', C3_N88_BASELINE: 'C3: contextual cleanup without p_remove',
        C4_COMBINED: 'C4: selected challenger combination',
        C4_NO_PREMOVE: 'C4: selected combination without p_remove',
        C1_PPRINT_DELTA: 'C1 vs C0: brighter (green) / darker (magenta)',
        C2_PREMOVE_DELTA: 'C2 vs C0: brighter (green) / darker (magenta)',
        C3_N88_DELTA: 'C3 vs C0: brighter (green) / darker (magenta)',
        C3_N88_BASELINE_DELTA: 'C3 without p_remove vs C0: brighter (green) / darker (magenta)',
        C4_NO_PREMOVE_DELTA: 'C4 without p_remove vs C0: brighter (green) / darker (magenta)',
        C4_COMBINED_DELTA: 'C4 vs C0: brighter (green) / darker (magenta)'
    };
    let challengerRows = [];
    let pollTimer;
    let sourcePages = [];
    let pageRequest = 0;
    let pprintRuns = [];
    let premoveRuns = [];
    let n88Runs = [];
    const formatNumber = (value, digits = 4) =>
        value === '' || value == null || !Number.isFinite(Number(value))
            ? 'n/a' : Number(value).toFixed(digits);
    const formatPercent = value => {
        const formatted = formatNumber(value === '' || value == null ? value : Number(value) * 100, 3);
        return formatted === 'n/a' ? formatted : `${formatted}%`;
    };
    function proxyAssessment(row, baseline) {
        if (row.mode === 'C0_INCUMBENTS') return {label: 'Baseline', className: 'proxy-baseline'};
        if (!baseline) return {label: 'No C0 baseline', className: 'proxy-incomplete'};
        const numeric = value => value == null || value === '' ? null : Number(value);
        const [printLoss, baselinePrintLoss, annotationRemoval, baselineAnnotationRemoval] = [
            numeric(row.print_proxy_loss_rate), numeric(baseline.print_proxy_loss_rate),
            numeric(row.annotation_proxy_removal_rate), numeric(baseline.annotation_proxy_removal_rate)
        ];
        if (![printLoss, baselinePrintLoss, annotationRemoval, baselineAnnotationRemoval].every(value =>
            value !== null && Number.isFinite(value))) {
            return {label: 'Incomplete', className: 'proxy-incomplete'};
        }
        const improved = printLoss < baselinePrintLoss || annotationRemoval > baselineAnnotationRemoval;
        const worsened = printLoss > baselinePrintLoss || annotationRemoval < baselineAnnotationRemoval;
        if (improved && worsened) return {label: 'Mixed', className: 'proxy-mixed'};
        if (improved) return {label: 'Better', className: 'proxy-better'};
        if (worsened) return {label: 'Worse', className: 'proxy-worse'};
        return {label: 'No change', className: 'proxy-unchanged'};
    }
    for (const id of ['base', 'overlay']) {
        for (const [value, label] of Object.entries(images)) {
            $(id).add(new Option(label, value));
        }
    }
    $('base').value = 'observed';
    $('overlay').value = 'CURRENT_INCUMBENT';

    async function request(url, options) {
        const response = await fetch(url, {cache: 'no-store', ...options});
        if (!response.ok) {
            const body = await response.json().catch(() => ({}));
            throw new Error(body.detail || `Request failed (${response.status})`);
        }
        return response.json();
    }

    function populate(id, placeholder, entries) {
        const select = $(id), previous = select.value;
        select.replaceChildren(new Option(placeholder, ''));
        entries.sort((a, b) => a[0].localeCompare(b[0], undefined, {sensitivity: 'base'}) || a[1].localeCompare(b[1]));
        for (const [label, value] of entries) select.add(new Option(label, value));
        if (entries.some(([, value]) => value === previous)) select.value = previous;
    }

    async function loadPages() {
        const lock = $('lock').value, sequence = ++pageRequest, previous = $('page').value;
        sourcePages = [];
        $('page').disabled = true;
        populate('page', lock ? 'Loading pages…' : 'Select a batch first', []);
        if (!lock) return;
        try {
            const data = await request(`/api/a5-native/inspect?lock_id=${encodeURIComponent(lock)}`);
            if (sequence !== pageRequest) return;
            sourcePages = (data.pages || []).filter(row => row.approved === true && row.source_group);
            populate('page', sourcePages.length ? 'Select a page' : 'No approved pages available',
                sourcePages.map(row => [`${row.page} · ${row.source_group}`, row.page]));
            if (sourcePages.some(row => row.page === previous)) $('page').value = previous;
            $('page').disabled = !sourcePages.length;
        } catch (error) {
            if (sequence !== pageRequest) return;
            populate('page', 'Could not load pages', []);
            throw new Error(`Page lookup failed: ${error.message}`);
        }
    }

    async function refreshJobs(selected) {
        const data = await request(`${api}/jobs`);
        populate('job-id', 'Select a job', (data.jobs || []).map(job =>
            [`${job.page || 'Diagnostic'} · ${job.source || 'Unknown source'} · ${job.state} · ${job.job_id.slice(-8)}`, job.job_id]));
        if (selected) $('job-id').value = selected;
    }

    async function refreshOptions() {
        $('selection-status').textContent = 'Loading selections…';
        const tasks = [
            request(`${api}/sources`).then(data => {
                populate('lock', 'Select a batch', (data.releases || []).map(row =>
                    [`${row.name || 'Published batch'} · ${row.lock_id.slice(-8)}`, row.lock_id]));
                return loadPages();
            }),
            request('/api/pprint-training/final-runs').then(data => {
                pprintRuns = (data.runs || []).filter(row => row.status === 'FINAL_DEVELOPMENT_SCORED');
                populate('pprint-run', 'None — baseline review only', pprintRuns.map(row =>
                    [`p_print · ${row.run_id.slice(-8)}`, row.run_id]));
            }),
            request(`${api}/premove-runs`).then(data => {
                premoveRuns = data.runs || [];
                populate('premove-run', 'None — baseline review only', premoveRuns.map(row =>
                    [`p_remove ${row.arm || ''} · p_print ${row.pprint_run_id?.slice(-8) || 'frozen/legacy'} · ${row.run_id.slice(-8)}`, row.run_id]));
            }),
            request(`${api}/n88-runs`).then(data => {
                n88Runs = data.runs || [];
                populate('n88-run', 'None — baseline review only', n88Runs.map(row =>
                    [`N88 · p_print ${row.pprint_run_id?.slice(-8) || 'frozen/legacy'} · p_remove ${row.premove_run_id?.slice(-8) || 'none'} · ${row.run_id.slice(-8)}`, row.run_id]));
                populate('n88-baseline-run', 'None', n88Runs.filter(row => !row.premove_run_id).map(row =>
                    [`Without p_remove · p_print ${row.pprint_run_id?.slice(-8) || 'frozen/legacy'} · ${row.run_id.slice(-8)}`, row.run_id]));
            }),
            refreshJobs()
        ];
        const results = await Promise.allSettled(tasks);
        const failures = results.map((result, index) => result.status === 'rejected'
            ? `${['Batches', 'Print detection models', 'Residual removal models', 'Contextual cleanup models', 'Jobs'][index]}: ${result.reason.message}` : null).filter(Boolean);
        $('selection-status').textContent = failures.length ? `Could not load ${failures.join('; ')}` : 'Selections updated.';
    }
    $('lock').addEventListener('change', () => loadPages().catch(error => {
        $('selection-status').textContent = error.message;
    }));
    $('refresh-options').addEventListener('click', refreshOptions);
    refreshOptions();

    function refreshImages() {
        const job = $('job-id').value.trim(), page = $('page-select').value;
        if (!job || !page) return;
        $('image-status').textContent = 'Loading images…';
        for (const [id, select] of [['base-image', 'base'], ['overlay-image', 'overlay']]) {
            $(id).src = `${api}/jobs/${encodeURIComponent(job)}/pages/${encodeURIComponent(page)}/image/${encodeURIComponent($(select).value)}`;
        }
    }

    function selectImages(advanced) {
        const enabled = {
            B0: true, CURRENT_INCUMBENT: true, CURRENT_MINUS_B0: true,
            B1: advanced, B2: advanced, B3: advanced, B4: advanced, B5: advanced,
            C0_INCUMBENTS: true,
            C1_PPRINT: challengerRows.some(row => row.mode === 'C1_PPRINT'),
            C2_PREMOVE: challengerRows.some(row => row.mode === 'C2_PREMOVE'),
            C3_N88: challengerRows.some(row => row.mode === 'C3_N88'),
            C3_N88_BASELINE: challengerRows.some(row => row.mode === 'C3_N88_BASELINE'),
            C4_NO_PREMOVE: challengerRows.some(row => row.mode === 'C4_NO_PREMOVE'),
            C4_COMBINED: challengerRows.some(row => row.mode === 'C4_COMBINED')
        };
        const deltaModes = {
            C1_PPRINT_DELTA: 'C1_PPRINT', C2_PREMOVE_DELTA: 'C2_PREMOVE',
            C3_N88_DELTA: 'C3_N88', C3_N88_BASELINE_DELTA: 'C3_N88_BASELINE',
            C4_COMBINED_DELTA: 'C4_COMBINED', C4_NO_PREMOVE_DELTA: 'C4_NO_PREMOVE'
        };
        for (const [delta, mode] of Object.entries(deltaModes)) {
            enabled[delta] = challengerRows.some(row => row.mode === mode);
        }
        for (const id of ['base', 'overlay']) {
            const previous = $(id).value;
            $(id).replaceChildren();
            for (const [value, label] of Object.entries(images)) {
                if (!(value in enabled) || enabled[value]) $(id).add(new Option(label, value));
            }
            $(id).value = (!(previous in enabled) || enabled[previous])
                ? previous : (id === 'base' ? 'observed' : 'CURRENT_INCUMBENT');
        }
    }
    for (const id of ['base-image', 'overlay-image']) {
        $(id).addEventListener('error', () => { $('image-status').textContent = 'An image is unavailable for this job or page.'; });
        $(id).addEventListener('load', () => { $('image-status').textContent = ''; });
    }
    for (const id of ['base', 'overlay', 'page-select']) $(id).addEventListener('change', refreshImages);
    $('page-select').addEventListener('change', renderMetrics);
    $('reveal').addEventListener('input', () => { $('overlay-clip').style.clipPath = `inset(0 ${100 - Number($('reveal').value)}% 0 0)`; });
    $('reveal').dispatchEvent(new Event('input'));
    $('zoom').addEventListener('input', () => { $('sheet').style.width = `${$('zoom').value}%`; });

    function renderMetrics() {
        const page = $('page-select').value;
        const rows = challengerRows.filter(row => row.artifact_id === page);
        const root = $('challenger-metrics');
        root.replaceChildren();
        if (!rows.length) return;
        const baseline = rows.find(row => row.mode === 'C0_INCUMBENTS');
        const heading = document.createElement('h3');
        heading.textContent = 'Page proxy comparison against current production (C0)';
        root.append(heading);
        const explanation = document.createElement('p');
        explanation.textContent = 'Compared with C0, lower print proxy loss and higher annotation proxy removal are better. Green means “Better” (at least one improves and neither worsens); red means “Worse” (at least one worsens and neither improves); amber means “Mixed” (they move in opposite directions). Gray marks no change, the baseline or incomplete data. These thresholded proxies are not adjudicated quality scores or proof of real-world improvement. Brighter/darker and changed-pixel counts describe image differences only.';
        root.append(explanation);
        const table = document.createElement('table');
        const header = document.createElement('tr');
        for (const label of [
            'Variant', 'Print detection threshold', 'Residual removal threshold', 'Contextual cleanup threshold',
            'Print proxy lost', 'Annotation proxy removed', 'Proxy assessment vs C0',
            'Changed from observed', 'Changed vs C0', 'Brighter vs C0', 'Darker vs C0', 'Net intensity Δ vs C0'
        ]) {
            const cell = document.createElement('th');
            cell.textContent = label;
            header.append(cell);
        }
        table.append(header);
        for (const row of rows) {
            const tr = document.createElement('tr');
            const values = [
                images[row.mode] || row.mode,
                formatNumber(row.p_print_selection_threshold),
                formatNumber(row.p_remove_probability_threshold),
                formatNumber(row.n88_cleanup_threshold),
                formatPercent(row.print_proxy_loss_rate),
                formatPercent(row.annotation_proxy_removal_rate),
                proxyAssessment(row, baseline),
                row.changed_from_observed,
                row.changed_vs_c0_pixels ?? 'n/a',
                row.brighter_vs_c0_pixels ?? 'n/a',
                row.darker_vs_c0_pixels ?? 'n/a',
                row.net_intensity_delta_vs_c0 ?? 'n/a'
            ];
            for (let index = 0; index < values.length; index++) {
                const cell = document.createElement('td');
                const value = values[index];
                if (index === 6) {
                    cell.textContent = value.label;
                    cell.className = value.className;
                } else {
                    cell.textContent = value;
                }
                tr.append(cell);
            }
            table.append(tr);
        }
        root.append(table);
    }

    async function openJob() {
        clearTimeout(pollTimer);
        const id = $('job-id').value.trim();
        if (!/^[0-9a-f]{32}$/.test(id)) throw new Error('Enter a valid 32-character job ID.');
        const state = await request(`${api}/jobs/${id}`);
        $('status').textContent = `Job ${id}: ${state.state}${state.error ? ` — ${state.error}` : ''}`;
        const summary = state.summary || {};
        const models = summary.challenger_models;
        const provenance = models
            ? `Models: print detection ${models.pprint_run_id || 'incumbent'}; residual removal ${models.premove_run_id || 'incumbent'}${models.premove_arm ? ` (${models.premove_arm})` : ''}; contextual cleanup ${models.n88_run_id || 'incumbent'}; print detection threshold ${models.pprint_threshold ?? 'incumbent'}.`
            : '';
        const failures = [
            ...(summary.failures || []).map(failure => `Baseline ${failure.source} / ${failure.page}: ${failure.error}`),
            ...(summary.challenger_failures || []).map(failure => `Challenger ${failure.source} / ${failure.page}: ${failure.error}`)
        ];
        $('warning').textContent = [summary.warning, summary.challenger_baseline, provenance, ...failures]
            .filter(Boolean).join(' ');
        if (['QUEUED', 'STAGING', 'STAGING_CHALLENGERS', 'RUNNING'].includes(state.state)) {
            pollTimer = setTimeout(() => openJob().catch(error => { $('status').textContent = error.message; }), 3000);
            return;
        }
        if (!['COMPLETE', 'NOT_VALIDATED', 'FAILED'].includes(state.state)) return;
        const roster = await request(`${api}/jobs/${id}/pages`);
        $('page-select').replaceChildren();
        for (const row of roster.pages) $('page-select').add(new Option(`${row.source} — ${row.page}`, row.id));
        challengerRows = (await request(`${api}/jobs/${id}/challengers`)).rows;
        selectImages(summary.advanced !== false);
        refreshImages();
        renderMetrics();
    }
    $('open-job').addEventListener('click', () => openJob().catch(error => { $('status').textContent = error.message; }));
    $('start-job').addEventListener('submit', async event => {
        event.preventDefault();
        try {
            const page = sourcePages.find(row => row.page === $('page').value);
            if (!page || !$('lock').value) throw new Error('Select an approved page and batch.');
            const runs = ['pprint-run', 'premove-run', 'n88-run'].map(id => $(id).value);
            if (!$('advanced').checked && runs.some(Boolean)) {
                if (runs.some(value => !value)) {
                    throw new Error('Quick review requires all three runs in a complete challenger pack.');
                }
                const pprint = $('pprint-run').value;
                const premove = premoveRuns.find(row => row.run_id === $('premove-run').value);
                const n88 = n88Runs.find(row => row.run_id === $('n88-run').value);
                if (premove?.pprint_run_id !== pprint || n88?.pprint_run_id !== pprint
                    || n88?.premove_run_id !== $('premove-run').value) {
                    throw new Error('The selected runs do not have matching p_print and p_remove lineage.');
                }
            }
            const job = await request(`${api}/jobs`, {
                method: 'POST', headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({
                    pages: [{lock_id: $('lock').value, page: page.page, source: page.source_group}],
                    pprint_run_id: $('pprint-run').value.trim() || null,
                    premove_run_id: $('premove-run').value.trim() || null,
                    n88_run_id: $('n88-run').value.trim() || null,
                    n88_baseline_run_id: $('advanced').checked ? $('n88-baseline-run').value.trim() || null : null,
                    advanced: $('advanced').checked
                })
            });
            await refreshJobs(job.job_id);
            await openJob();
        } catch (error) {
            $('status').textContent = error.message;
        }
    });
})();
