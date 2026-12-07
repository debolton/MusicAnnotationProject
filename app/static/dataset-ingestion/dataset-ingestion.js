const api = '/api/dataset-ingestion';
const $ = (id) => document.getElementById(id);
let objects = [];
let activeLock = null;

async function read(response) {
  const data = await response.json().catch(() => ({detail: 'Invalid response'}));
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail));
  return data;
}
function selected() { return [...document.querySelectorAll('.di-check:checked')].map((x) => x.value); }
function show(value) { $('output').textContent = typeof value === 'string' ? value : JSON.stringify(value, null, 2); }
function setStatus(message, tone='neutral') { const el=$('workflow-status'); el.textContent=message; el.dataset.tone=tone; }
function updateButtons() {
  const ids=selected();
  $('lock').disabled=!ids.length;
  $('preflight').disabled=!activeLock;
  $('ingest').disabled=!activeLock;
}
function render(data) {
  objects=data.objects||[];
  $('summary').textContent=`New ${data.counts.new||0} · Already ingested ${data.counts.already_ingested||0} · Incomplete ${data.counts.incomplete||0}`;
  $('objects').innerHTML=objects.map((x)=>`<label class="di-row"><input class="di-check" type="checkbox" value="${x.sample_id}" ${x.state==='new'?'':'disabled'}><code>${x.sample_id}</code><span class="di-state di-state--${x.state}">${x.state.replaceAll('_',' ')}</span></label>`).join('')||'<p class="di-empty">No objects found.</p>';
  document.querySelectorAll('.di-check').forEach((x)=>x.addEventListener('change',()=>{ activeLock=null; setStatus('Selection changed. Create a new source lock before preflight.','warning'); updateButtons(); }));
  updateButtons();
}
async function post(path, body) { return read(await fetch(`${api}/${path}`, {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})); }
$('scan').onclick=async()=>{ try { setStatus('Scanning committed source objects…','working'); const data=await read(await fetch(`${api}/scan`,{cache:'no-store'})); render(data); show(data); setStatus('Scan complete. Select new objects, then lock the source snapshot.','success'); } catch(error) { show(error.message); setStatus('Scan failed. No source state was changed.','error'); } };
$('select-new').onclick=()=>{ document.querySelectorAll('.di-check:not(:disabled)').forEach((x)=>{x.checked=true;}); activeLock=null; setStatus('New objects selected. Create the source lock.','neutral'); updateButtons(); };
$('lock').onclick=async()=>{ try { const sample_ids=selected(); setStatus('Hashing selected source objects and creating an immutable lock…','working'); activeLock=await post('lock',{sample_ids}); $('lock-id').textContent=activeLock.lock_id; show(activeLock); setStatus('Source lock created. Preflight will read only this locked selection.','success'); updateButtons(); } catch(error) { activeLock=null; $('lock-id').textContent='Not locked'; show(error.message); setStatus('Lock creation failed. Preflight and ingest remain blocked.','error'); updateButtons(); } };
$('preflight').onclick=async()=>{ try { setStatus('Running read-only preflight against the locked source snapshot…','working'); const data=await post('preflight',{sample_ids:selected(),lock_id:activeLock.lock_id}); show(data); setStatus(data.ready?'Preflight passed. Review the evidence below before ingesting.':'Preflight found failures. Ingestion is blocked.',''+(data.ready?'success':'error')); $('ingest').disabled=!data.ready; } catch(error) { show(error.message); setStatus('Preflight failed. Ingestion is blocked.','error'); $('ingest').disabled=true; } };
$('ingest').onclick=async()=>{ if(!activeLock)return; if(!window.confirm('Publish candidate tiles from the locked source snapshot to the Dataset repository?'))return; try { setStatus('Publishing candidate tiles and the ingestion manifest…','working'); const data=await post('ingest',{sample_ids:selected(),lock_id:activeLock.lock_id}); show(data); setStatus('Ingestion committed. Rescanning source and ledger state…','success'); activeLock=null; $('lock-id').textContent='Not locked'; await $('scan').onclick(); } catch(error) { show(error.message); setStatus('Ingestion failed. Inspect the response; do not retry after changing the selection.','error'); } };
updateButtons();
