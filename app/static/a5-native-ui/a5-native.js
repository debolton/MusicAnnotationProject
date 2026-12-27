(() => {
  'use strict';

  const BASE = '/api/a5-native/';
  const $ = id => document.getElementById(id);

  let lock = '';
  let busy = false;

  const selected = () =>
    Array.from(
      document.querySelectorAll('input[data-page]:checked')
    ).map(x => x.dataset.page);

  function message(id, text) {
    $(id).textContent = text;
  }

  async function api(path, options = {}) {
    const response = await fetch(BASE + path, {
      cache: 'no-store',
      ...options
    });

    if (!response.ok) {
      let detail;

      try {
        const data = await response.json();
        detail = data.detail || JSON.stringify(data);
      } catch {
        detail = `HTTP ${response.status}`;
      }

      throw new Error(
        typeof detail === 'string'
          ? detail
          : JSON.stringify(detail)
      );
    }

    return response.json();
  }

  function post(body) {
    return {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json'
      },
      body: JSON.stringify(body)
    };
  }

  function friendlyStatus(value) {
    if (value === 'BUILD_COMPLETE_TRAINING_BLOCKED') return 'Dataset created';
    if (value === 'BUILDING') return 'Building dataset';
    if (value === 'FAILED') return 'Dataset creation failed';
    return String(value || 'Status unavailable').replaceAll('_', ' ');
  }

  function enableButtons() {
    $('generate').disabled =
      busy || !lock || selected().length === 0;

    $('build').disabled =
      busy || !$('n87').value;
    $('pprint-build').disabled = busy || !lock || selected().length === 0;
    $('build-all').disabled = busy || !lock || selected().length === 0;
  }

  function populateSelect(select, items, placeholder, mapper) {
    select.replaceChildren(new Option(placeholder, ''));

    for (const item of items) {
      const [label, value] = mapper(item);
      select.add(new Option(label, value));
    }
  }

  function stageOptions(items, idKey, fallback, suffixFor = () => '') {
    const labels = items.map(item => {
      const pages = Array.isArray(item.pages)
        ? item.pages.filter(page => typeof page === 'string' && page)
        : [];
      const pageLabel = pages.length
        ? pages.slice(0, 3).join(', ') + (pages.length > 3 ? ` +${pages.length - 3} more` : '')
        : `${fallback} ${item[idKey].slice(0, 8)}`;
      return pageLabel + suffixFor(item);
    });
    const counts = new Map();
    for (const label of labels) counts.set(label, (counts.get(label) || 0) + 1);

    return items.map((item, index) => [
      counts.get(labels[index]) > 1
        ? `${labels[index]} · ${item[idKey].slice(-8)}`
        : labels[index],
      item[idKey]
    ]);
  }

      let stage = 'n87';
    let stageN87 = '';
    let stageN88 = '';
    let stagePages = [];
    let queues = {n87:[],n88:[],pprint:[]};
    async function loadReleases() {
      message('release-status','Checking committed dataset stages...');
      try {
        const data=await api('stage-queues');
        queues=data;
        const n87 = data.n87 || [];
        const n88 = data.n88 || [];
        const pprint = data.pprint || [];
        const n87Options = stageOptions(n87, 'lock_id', 'Release');
        const n88Options = stageOptions(n88, 'release_id', 'N87 release');
        const pprintOptions = stageOptions(
          pprint,
          'dataset_id',
          'N88 dataset',
          item => item.status === 'reconciliation_required'
            ? ' (reconciliation required)'
            : ''
        );
        populateSelect($('release'),n87,'Select a release for N87',r=>n87Options[n87.indexOf(r)]);
        populateSelect($('stage-n88'),n88,'Select an N87 release for N88',r=>n88Options[n88.indexOf(r)]);
        populateSelect($('stage-pprint'),pprint,'Select an N88 dataset for p_print',r=>pprintOptions[pprint.indexOf(r)]);
        lock=''; stageN87='';stageN88='';stagePages=[];
        $('pages').replaceChildren();
        message('release-status',`${data.n87.length} ready for N87; ${data.n88.length} ready for N88; ${data.pprint.length} awaiting p_print review. ${data.historical_unverified} historical p_print dataset(s) have unverified source identity.`);
        enableButtons();
      } catch(error){message('release-status','Cannot load dataset stages: '+error.message);}
    }
    async function selectStage(which) {
      stage=which;
      for(const [name,id] of [['n87','release'],['n88','stage-n88'],['pprint','stage-pprint']]) {
        if(name!==which) $(id).value='';
      }
      const value=$(which==='n87'?'release':which==='n88'?'stage-n88':'stage-pprint').value;
      const item=(queues[which]||[]).find(x=>(which==='n87'?x.lock_id:which==='n88'?x.release_id:x.dataset_id)===value);
      lock=item?.lock_id||'';
      stageN87=which==='n88'?value:which==='pprint'?item?.n87_id||'':'';
      stageN88=which==='pprint'?value:'';
      stagePages=item?.pages||[];
      $('pages').replaceChildren();
      if(lock) {
        await inspectRelease(lock);
        if(stage!=='n87') {
          const allowed=new Set(stagePages);
          document.querySelectorAll('input[data-page]').forEach(x=>{x.checked=allowed.has(x.dataset.page);x.disabled=true;});
        }
      }
      enableButtons();
    }
async function inspectRelease(forcedLock = '') {
    lock = typeof forcedLock === 'string' ? (forcedLock || $('release').value) : $('release').value;

    $('pages').replaceChildren();
    enableButtons();

    if (!lock) return;

    message(
      'release-status',
      'Reading release metadata...'
    );

    try {
      const data = await api(
        'inspect?lock_id=' + encodeURIComponent(lock)
      );

      for (const page of data.pages) {
        const row = document.createElement('tr');

        const checkboxCell = document.createElement('td');
        const checkbox = document.createElement('input');

        checkbox.type = 'checkbox';
        checkbox.dataset.page = page.page;
        checkbox.checked = Boolean(page.approved);
        checkbox.disabled = !page.approved;
        checkbox.setAttribute(
          'aria-label',
          `Include ${page.page}`
        );

        checkbox.addEventListener(
          'change',
          enableButtons
        );

        checkboxCell.append(checkbox);
        row.append(checkboxCell);

        const values = [
          page.page,
          page.source_group,
          page.approved ? 'Approved' : 'Not approved',
          page.registration_approval || "Alignment approved (method unverified)",
          page.approved ? "Ready for dataset creation" : "Not ready for dataset creation"
        ];

        for (const value of values) {
          const cell = document.createElement('td');
          cell.textContent = value ?? 'Unknown';
          row.append(cell);
        }

        $('pages').append(row);
      }

      message(
        'release-status',
        `${data.pages.length} page(s) inspected. ` +
        `${data.pages.filter(p => p.approved).length} approved.`
      );

      enableButtons();

    } catch (error) {
      message(
        'release-status',
        'Inspection blocked: ' + error.message
      );
    }
  }

  async function loadN87Releases(preferred = '') {
    try {
      const data = await api('n87-releases');
      const releases = data.releases || [];

      populateSelect(
        $('n87'),
        releases,
        'Select saved N87 evidence',
        id => [id.slice(0, 20) + '...', id]
      );

      if (preferred && releases.includes(preferred)) {
        $('n87').value = preferred;
      }

      message(
        'n88-status',
        releases.length
          ? `${releases.length} saved N87 release(s) available.`
          : 'No saved N87 evidence yet. Generate it above.'
      );

      enableButtons();

    } catch (error) {
      message(
        'n88-status',
        'N87 evidence lookup unavailable: ' + error.message
      );
    }
  }

  async function loadDatasets() {
    try {
      const data = await api('n88-datasets');

      $('datasets').replaceChildren();

      for (const dataset of data.datasets) {
        const row = document.createElement('tr');

        const values = [
          dataset.dataset_id.slice(0, 20) + '...',
          dataset.pages,
          friendlyStatus(dataset.status),
          dataset.training_ready
            ? 'Ready for training'
            : 'Further evidence required'
        ];

        for (const value of values) {
          const cell = document.createElement('td');
          cell.textContent = String(value);
          row.append(cell);
        }

        $('datasets').append(row);
      }

      message(
        'dataset-status',
        `${data.datasets.length} saved build(s).`
      );

    } catch (error) {
      message(
        'dataset-status',
        'Build lookup unavailable: ' + error.message
      );
    }
  }

  async function generateN87() {
    const pages = selected();

    if (!lock || !pages.length) return;

    busy = true;
    enableButtons();

    message(
      'n87-status',
      'Generating N87 evidence and saving to S3...'
    );

    try {
      const result = await api(
        'publish-n87',
        post({
          lock_id: lock,
          pages
        })
      );

      message(
        'n87-status',
        `N87 saved successfully. ` +
        `${result.pages} page(s). ` +
        `Release: ${result.release_id}. ` +
        `Training remains blocked.`
      );

      await loadN87Releases(result.release_id);
        await loadReleases();

    } catch (error) {
      message(
        'n87-status',
        'N87 generation blocked: ' + error.message
      );

    } finally {
      busy = false;
      enableButtons();
    }
  }

  async function buildN88() {
    const releaseId = $('n87').value;

    if (!releaseId) return;

    busy = true;
    enableButtons();

    message(
      'n88-status',
      'Building N88 channels and saving to S3...'
    );

    try {
      const result = await api(
        'build-n88-from-s3',
        post({
          release_id: releaseId
        })
      );

      message(
        'n88-status',
        `N88 build saved. ` +
        `${result.pages} page(s), ` +
        `${result.channel_count} channels. ` +
        `Dataset: ${result.dataset_id}. ` +
        `Status: ${result.status}.`
      );

      await loadDatasets();

    } catch (error) {
      message(
        'n88-status',
        'N88 build blocked: ' + error.message
      );

    } finally {
      busy = false;
      enableButtons();
    }
  }

  $('release').addEventListener('change', () => selectStage('n87'));
  $('stage-n88').addEventListener('change', () => selectStage('n88'));
  $('stage-pprint').addEventListener('change', () => selectStage('pprint'));

  $('n87').addEventListener(
    'change',
    enableButtons
  );

  $('refresh').addEventListener(
    'click',
    loadReleases
  );

  $('n87-refresh').addEventListener(
    'click',
    () => loadN87Releases()
  );

  $('dataset-refresh').addEventListener(
    'click',
    loadDatasets
  );

  $('generate').addEventListener(
    'click',
    generateN87
  );

  $('build').addEventListener(
    'click',
    buildN88
  );

  async function loadPPrint() {
    try {
      const data = await api('pprint-datasets');
      $('pprint-datasets').replaceChildren();
      for (const item of (data.datasets || [])) {
        const row = document.createElement('tr');
        for (const value of [item.dataset_id,item.pages,item.eligible,friendlyStatus(item.status)]) {
          const cell = document.createElement('td'); cell.textContent = String(value ?? 'Unknown'); row.append(cell);
        }
        $('pprint-datasets').append(row);
      }
      message('pprint-status', `${(data.datasets || []).length} saved p_print build(s).`);
    } catch (error) { message('pprint-status','p_print lookup blocked: '+error.message); }
  }
  async function buildPPrint() {
    const pages = selected(); if (!lock || !pages.length) return;
    busy = true; enableButtons(); message('pprint-status','Building p_print and saving to S3...');
    try {
      const result = await api('build-pprint-from-s3',post({lock_id:lock,pages}));
      message('pprint-status',`Saved dataset ${result.dataset_id}: ${result.pages} pages, ${result.eligible} eligible pixels. Training blocked.`);
      await loadPPrint();
    } catch (error) { message('pprint-status','p_print build blocked: '+error.message); }
    finally { busy = false; enableButtons(); }
  }
          async function buildAll() {
      const sourceLock=lock, pages=selected();
      if(!sourceLock||!pages.length||busy)return;
      busy=true;enableButtons();
      const progress=$('build-all-progress');progress.replaceChildren();
      function step(text){const li=document.createElement('li');li.textContent=text;progress.append(li);message('build-all-status',text);}
      try {
        let n87=stageN87;
        if(stage==='n87') {
          step('Creating N87 evidence...');
          const r=await api('publish-n87',post({lock_id:sourceLock,pages}));n87=r.release_id;
          step('N87 evidence committed.');
        }
        if(stage!=='pprint') {
          if(!n87)throw Error('No verified N87 source');
          step('Creating N88 dataset...');
          await api('build-n88-from-s3',post({release_id:n87}));
          step('N88 dataset committed.');
        }
        // p_print always uses the original paired-scan release, never N88 arrays.
        const plan=await api('build-plan?lock_id='+encodeURIComponent(sourceLock)+'&pages='+encodeURIComponent(pages.slice().sort().join(',')));
        if(plan.pprint.status==='unverified') {
          step('p_print completion unverified: historical reconciliation required. No duplicate build attempted.');
        } else if(plan.pprint.status==='complete') {
          step('Existing p_print dataset verified; skipped.');
        } else {
          step('Creating p_print from the original paired-scan pages...');
          await api('build-pprint-from-s3',post({lock_id:sourceLock,pages}));
          step('p_print dataset committed.');
        }
        await loadReleases();await loadN87Releases();await loadDatasets();await loadPPrint();
      }catch(error){step('Build stopped: '+error.message+'; committed stages retained.');}
      finally{busy=false;enableButtons();}
    }
$('build-all').addEventListener('click', buildAll);
$('pprint-build').addEventListener('click',buildPPrint);
  $('pprint-refresh').addEventListener('click',loadPPrint);
  loadPPrint();
  loadReleases();
  loadN87Releases();
  loadDatasets();


  const root=document.getElementById('v82-equivalence');if(!root||root.dataset.init)return;root.dataset.init='1';
  const el=id=>root.querySelector('#'+id),ds=el('v82-dataset'),sr=el('v82-source'),pg=el('v82-page'),run=el('v82-run'),status=el('v82-status');
  async function api(path,opt={}){const r=await fetch('/api/a5-native/'+path,{cache:'no-store',...opt});if(!r.ok){let d;try{d=await r.json()}catch{}throw Error(d?.detail||'HTTP '+r.status)}return r.json()}
  function fill(sel,values,placeholder,mapper){sel.replaceChildren(new Option(placeholder,''));for(const v of values){const [name,id]=mapper(v);sel.add(new Option(name,id))}}
  function enable(){run.disabled=!(ds.value&&sr.value&&pg.value)}
  async function pages(){fill(pg,[],'Loading pages...',x=>[x,x]);if(!sr.value)return;try{const d=await api('inspect?lock_id='+encodeURIComponent(sr.value));fill(pg,d.pages||[],'Select page',p=>[p.page,p.page]);enable()}catch(e){status.textContent='Page lookup: '+e.message}}
  async function refresh(){run.disabled=true;status.textContent='Loading saved datasets and releases...';try{const [d,r]=await Promise.all([api('pprint-datasets'),api('releases')]);fill(ds,d.datasets||[],'Select dataset',x=>[x.dataset_id,x.dataset_id]);fill(sr,r.releases||[],'Select paired-scan release',x=>[x.lock_id,x.lock_id]);fill(pg,[],'Select release first',x=>[x,x]);status.textContent='Select the dataset, original release and page.'}catch(e){status.textContent='Lookup failed: '+e.message}}
  sr.addEventListener('change',pages);ds.addEventListener('change',enable);pg.addEventListener('change',enable);el('v82-refresh').addEventListener('click',refresh);
  run.addEventListener('click',async()=>{run.disabled=true;status.textContent='Running independent replay against S3...';el('v82-report').textContent='';try{const d=await api('validate-pprint-v82',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({dataset_id:ds.value,source_lock_id:sr.value,page:pg.value})});status.textContent='Numerical equivalence: '+d.numerical_equivalence+'. First failed stage: '+(d.first_failed_stage||'none')+'. Training remains blocked.';el('v82-report').textContent=JSON.stringify(d,null,2)}catch(e){status.textContent='Replay blocked: '+e.message}finally{enable()}});refresh();


})();
