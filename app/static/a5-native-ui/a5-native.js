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

  const api = AppCommon.apiClient(BASE);

  function post(body) {
    return {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json'
      },
      body: JSON.stringify(body)
    };
  }

  function enableButtons() {
    $('build-all').disabled = busy || !lock || selected().length === 0;
  }

  async function refreshPremovePprintRuns() {
    const select = $('premove-pprint-run');
    const previous = select.value;
    try {
      const response = await fetch('/api/pprint-training/final-runs', {cache: 'no-store'});
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      const runs = (data.runs || []).filter(run => run.status === 'FINAL_DEVELOPMENT_SCORED');
      select.replaceChildren(new Option('Frozen incumbent p_print', ''));
      for (const run of runs) {
        select.add(new Option(`Challenger · ${run.run_id.slice(0, 12)}`, run.run_id));
      }
      if (runs.some(run => run.run_id === previous)) select.value = previous;
      message('premove-pprint-status', `${runs.length} completed p_print challenger run(s).`);
    } catch (error) {
      message('premove-pprint-status', 'Could not load p_print runs: ' + error.message);
    }
  }

  function populateSelect(select, items, placeholder, mapper) {
    select.replaceChildren(new Option(placeholder, ''));

    const options = items.map(mapper);
    options.sort((a, b) => a[0].localeCompare(b[0], undefined, {sensitivity: 'base'}) || a[1].localeCompare(b[1]));
    for (const [label, value] of options) {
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
      const batchName = typeof item.batch_name === 'string' ? item.batch_name.trim() : '';
      return (batchName ? `${batchName} · ${pageLabel}` : pageLabel) + suffixFor(item);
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
    let queues = {n87:[],n88:[],pprint:[],premove:[]};
    async function loadReleases() {
      message('release-status','Checking committed dataset stages...');
      try {
        const data=await api('stage-queues');
        queues=data;
        const n87 = data.n87 || [];
        const n88 = data.n88 || [];
        const pprint = data.pprint || [];
        const premove = data.premove || [];
        const n87Options = stageOptions(n87, 'lock_id', 'Release');
        const n88Options = stageOptions(n88, 'release_id', 'N87 release');
        const pprintOptions = stageOptions(
          pprint,
          'dataset_id',
          'Contextual cleanup dataset',
          item => item.status === 'reconciliation_required'
            ? ' (reconciliation required)'
            : ''
        );
        populateSelect($('release'),n87,'Select a release for N87',r=>n87Options[n87.indexOf(r)]);
        populateSelect($('stage-n88'),n88,'Select an N87 release for contextual cleanup',r=>n88Options[n88.indexOf(r)]);
        populateSelect($('stage-pprint'),pprint,'Select a contextual cleanup dataset for print detection',r=>pprintOptions[pprint.indexOf(r)]);
        populateSelect($('stage-premove'),premove,'Select a contextual cleanup dataset for residual removal',r=>stageOptions(premove,'dataset_id','Contextual cleanup dataset')[premove.indexOf(r)]);
        lock=''; stageN87='';stageN88='';stagePages=[];
        $('pages').replaceChildren();
        message('release-status',`${data.n87.length} ready for N87; ${data.n88.length} ready for contextual cleanup; ${data.pprint.length} awaiting print detection review; ${premove.length} ready for residual removal. ${data.historical_unverified} historical print detection dataset(s) have unverified source identity.`);
        enableButtons();
      } catch(error){message('release-status','Cannot load dataset stages: '+error.message);}
    }
    async function selectStage(which) {
      stage=which;
      const ids={n87:'release',n88:'stage-n88',pprint:'stage-pprint',premove:'stage-premove'};
      for(const [name,id] of Object.entries(ids)) {
        if(name!==which) $(id).value='';
      }
      const value=$(ids[which]).value;
      const item=(queues[which]||[]).find(x=>(which==='n87'?x.lock_id:which==='n88'?x.release_id:x.dataset_id)===value);
      lock=item?.lock_id||'';
      stageN87=which==='n88'?value:(which==='pprint'||which==='premove')?item?.n87_id||'':'';
      stageN88=(which==='pprint'||which==='premove')?value:'';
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
          page.registration_approval === 'Alignment approved (method unverified)'
            ? 'Alignment approved'
            : page.registration_approval || 'Alignment approved',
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

  $('release').addEventListener('change', () => selectStage('n87'));
  $('stage-n88').addEventListener('change', () => selectStage('n88'));
  $('stage-pprint').addEventListener('change', () => selectStage('pprint'));
  $('stage-premove').addEventListener('change', () => selectStage('premove'));

  $('refresh').addEventListener(
    'click',
    loadReleases
  );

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
        if(stage==='n87'||stage==='n88') {
          if(!n87)throw Error('No verified N87 source');
          step('Creating contextual cleanup dataset...');
          await api('build-n88-from-s3',post({release_id:n87}));
          step('Contextual cleanup dataset committed.');
        }
        // p_print always uses the original paired-scan release, never N88 arrays.
        const plan=await api('build-plan?lock_id='+encodeURIComponent(sourceLock)+'&pages='+encodeURIComponent(pages.slice().sort().join(',')));
        if(plan.pprint.status==='unverified') {
          step('Print detection completion unverified: historical reconciliation required. No duplicate build attempted.');
        } else if(plan.pprint.status==='complete') {
          step('Existing print detection dataset verified; skipped.');
        } else {
          step('Creating print detection dataset from the original paired-scan pages...');
          await api('build-pprint-from-s3',post({lock_id:sourceLock,pages}));
          step('Print detection dataset committed.');
        }
        if(plan.premove.status==='complete' && !$('premove-pprint-run').value) {
          step('Existing residual removal dataset verified; skipped.');
        } else {
          step('Creating residual removal dataset from the original paired-scan pages...');
          await api('build-premove-from-s3',post({
            lock_id:sourceLock,
            pages,
            pprint_run_id:$('premove-pprint-run').value || null
          }));
          step('Residual removal dataset committed.');
        }
        await loadReleases();
      }catch(error){step('Build stopped: '+error.message+'; committed stages retained.');}
      finally{busy=false;enableButtons();}
    }
$('build-all').addEventListener('click', buildAll);
$('refresh-premove-pprint-runs').addEventListener('click', refreshPremovePprintRuns);
  loadReleases();
refreshPremovePprintRuns();


  const root=document.getElementById('v82-equivalence');if(!root||root.dataset.init)return;root.dataset.init='1';
  const el=id=>root.querySelector('#'+id),ds=el('v82-dataset'),sr=el('v82-source'),pg=el('v82-page'),run=el('v82-run'),status=el('v82-status');
  function fill(sel,values,placeholder,mapper){sel.replaceChildren(new Option(placeholder,''));for(const v of values){const [name,id]=mapper(v);sel.add(new Option(name,id))}}
  function enable(){run.disabled=!(ds.value&&sr.value&&pg.value)}
  async function pages(){fill(pg,[],'Loading pages...',x=>[x,x]);if(!sr.value)return;try{const d=await api('inspect?lock_id='+encodeURIComponent(sr.value));fill(pg,d.pages||[],'Select page',p=>[p.page,p.page]);enable()}catch(e){status.textContent='Page lookup: '+e.message}}
  async function refresh(){run.disabled=true;status.textContent='Loading saved datasets and releases...';try{const [d,r]=await Promise.all([api('pprint-datasets'),api('releases')]);fill(ds,d.datasets||[],'Select dataset',x=>[x.dataset_id,x.dataset_id]);fill(sr,r.releases||[],'Select paired-scan release',x=>[x.lock_id,x.lock_id]);fill(pg,[],'Select release first',x=>[x,x]);status.textContent='Select the dataset, original release and page.'}catch(e){status.textContent='Lookup failed: '+e.message}}
  sr.addEventListener('change',pages);ds.addEventListener('change',enable);pg.addEventListener('change',enable);el('v82-refresh').addEventListener('click',refresh);
  run.addEventListener('click',async()=>{run.disabled=true;status.textContent='Running independent replay against S3...';el('v82-report').textContent='';try{const d=await api('validate-pprint-v82',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({dataset_id:ds.value,source_lock_id:sr.value,page:pg.value})});status.textContent='Numerical equivalence: '+d.numerical_equivalence+'. First failed stage: '+(d.first_failed_stage||'none')+'. Training remains blocked.';el('v82-report').textContent=JSON.stringify(d,null,2)}catch(e){status.textContent='Replay blocked: '+e.message}finally{enable()}});refresh();


})();
