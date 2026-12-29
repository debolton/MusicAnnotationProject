(() => {
    'use strict';
    const $ = id => document.getElementById(id);
    const api = '/api/mart-ablation';
    const images = {
        observed: 'Observed', clean: 'Clean reference', seed: 'Reviewed seed mask',
        B0: 'B0: fresh diagnostic baseline', B1: 'B1: print detection scores set to zero',
        B2: 'B2: residual removal intervention disabled', B3: 'B3: contextual cleanup disabled',
        B4: 'B4: residual removal oracle proxy', B5: 'B5: print detection oracle proxy',
        C0_INCUMBENTS: 'C0: incumbent pipeline (exact B0)',
        C1_PPRINT: 'C1: print detection challenger', C2_PREMOVE: 'C2: residual removal challenger',
        C3_N88: 'C3: contextual cleanup challenger', C4_COMBINED: 'C4: all three challengers'
    };
    let challengerRows = [];
    let pollTimer;
    const formatNumber = (value, digits = 4) =>
        value === '' || value == null || !Number.isFinite(Number(value))
            ? 'n/a' : Number(value).toFixed(digits);
    const formatPercent = value => {
        const formatted = formatNumber(value === '' || value == null ? value : Number(value) * 100, 3);
        return formatted === 'n/a' ? formatted : `${formatted}%`;
    };
    for (const id of ['base', 'overlay']) {
        for (const [value, label] of Object.entries(images)) {
            $(id).add(new Option(label, value));
        }
    }
    $('base').value = 'observed';
    $('overlay').value = 'B0';

    async function request(url, options) {
        const response = await fetch(url, options);
        if (!response.ok) {
            const body = await response.json().catch(() => ({}));
            throw new Error(body.detail || `Request failed (${response.status})`);
        }
        return response.json();
    }

    function refreshImages() {
        const job = $('job-id').value.trim(), page = $('page-select').value;
        if (!job || !page) return;
        $('image-status').textContent = 'Loading images…';
        for (const [id, select] of [['base-image', 'base'], ['overlay-image', 'overlay']]) {
            $(id).src = `${api}/jobs/${encodeURIComponent(job)}/pages/${encodeURIComponent(page)}/image/${encodeURIComponent($(select).value)}`;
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
        const heading = document.createElement('h3');
        heading.textContent = 'Challenger proxy metrics for this page';
        root.append(heading);
        const table = document.createElement('table');
        const header = document.createElement('tr');
        for (const label of [
            'Variant', 'Print detection threshold', 'Residual removal threshold', 'Contextual cleanup threshold',
            'Print proxy lost', 'Annotation proxy removed', 'Changed pixels'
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
                row.changed_from_observed
            ];
            for (const value of values) {
                const cell = document.createElement('td');
                cell.textContent = value;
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
            ? `Models: print detection ${models.pprint_run_id}; residual removal ${models.premove_run_id} (${models.premove_arm}); contextual cleanup ${models.n88_run_id}; print detection threshold ${models.pprint_threshold}.`
            : '';
        $('warning').textContent = [summary.warning, summary.challenger_baseline, provenance]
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
        refreshImages();
        renderMetrics();
    }
    $('open-job').addEventListener('click', () => openJob().catch(error => { $('status').textContent = error.message; }));
    $('start-job').addEventListener('submit', async event => {
        event.preventDefault();
        try {
            const job = await request(`${api}/jobs`, {
                method: 'POST', headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({
                    pages: [{lock_id: $('lock').value.trim(), page: $('page').value.trim(), source: $('source').value.trim()}],
                    pprint_run_id: $('pprint-run').value.trim() || null,
                    premove_run_id: $('premove-run').value.trim() || null,
                    n88_run_id: $('n88-run').value.trim() || null
                })
            });
            $('job-id').value = job.job_id;
            await openJob();
        } catch (error) {
            $('status').textContent = error.message;
        }
    });
})();
