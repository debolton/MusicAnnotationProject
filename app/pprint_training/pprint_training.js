(()=>{'use strict';const $=id=>document.getElementById(id);let busy=false;
async function api(path,options={}){const r=await fetch('/api/pprint-training/'+path,{cache:'no-store',...options});if(!r.ok){let d;try{d=await r.json()}catch{}throw Error(d?.detail||'HTTP '+r.status)}return r.json()}
function chosen(){return [...document.querySelectorAll('#dataset-list input:checked')].map(x=>x.value)}
function update(){const n=chosen().length;$('inspect').disabled=busy||n!==1;$('smoke').disabled=busy||n!==1;$('create-cohort').disabled=busy||n<2;$('train').disabled=busy}
async function execute(button,status,report,fn){busy=true;update();$(status).textContent='Working...';if(report)$(report).textContent='';try{const d=await fn();$(status).textContent='Completed. Development-only.';if(report)$(report).textContent=JSON.stringify(d,null,2);return d}catch(e){$(status).textContent='Blocked: '+e.message;return null}finally{busy=false;update()}}
async function refresh(){await execute('refresh','dataset-status',null,async()=>{const d=await api('datasets');$('dataset-list').replaceChildren();for(const id of d.datasets){const label=document.createElement('label'),check=document.createElement('input');check.type='checkbox';check.value=id;check.addEventListener('change',update);label.append(check,document.createTextNode(id));$('dataset-list').append(label)}$('dataset-status').textContent=d.datasets.length+' dataset(s) found';return d})}
$('refresh').addEventListener('click',refresh);
$('inspect').addEventListener('click',()=>execute('inspect','dataset-status','dataset-report',()=>api('inspect?dataset_id='+encodeURIComponent(chosen()[0]))));
$('smoke').addEventListener('click',()=>execute('smoke','dataset-status','dataset-report',()=>api('smoke-test',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({dataset_id:chosen()[0]})})));
$('create-cohort').addEventListener('click',async()=>{const d=await execute('create-cohort','cohort-status','cohort-report',()=>api('cohorts',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({dataset_ids:chosen()})}));if(d?.cohort_id)$('cohort-id').value=d.cohort_id});
$('inspect-cohort').addEventListener('click',()=>{const id=$('cohort-id').value.trim();if(!/^[0-9a-f]{64}$/.test(id)){$('cohort-status').textContent='Enter a valid 64-character cohort ID';return}execute('inspect-cohort','cohort-status','cohort-report',()=>api('cohorts/'+id))});
let poll=null;
function stopPoll(){if(poll){clearInterval(poll);poll=null}}
async function checkJob(){const id=$('job-id').value.trim();if(!/^[0-9a-f]{64}$/.test(id)){$('train-status').textContent='Enter a valid job ID';return}
try{const d=await api('jobs/'+id);$('progress').value=Math.max(0,Math.min(100,Number(d.progress_percent)||0));$('train-status').textContent=`${d.state}: ${d.stage}; fold ${d.fold}/${d.folds_total}, epoch ${d.epoch}/${d.epochs_total}`;$('train-report').textContent=JSON.stringify(d,null,2);$('cancel').disabled=!['QUEUED','RUNNING'].includes(d.state);if(['COMPLETED','FAILED','CANCELLED','INTERRUPTED'].includes(d.state))stopPoll()}
catch(e){$('train-status').textContent='Status unavailable: '+e.message;stopPoll()}}
function startPoll(){stopPoll();checkJob();poll=setInterval(checkJob,5000)}
$('check-job').addEventListener('click',startPoll);
$('train').addEventListener('click',async()=>{const id=$('cohort-id').value.trim();if(!/^[0-9a-f]{64}$/.test(id)){$('train-status').textContent='Enter a valid cohort ID';return}if(!confirm('Launch development-only OOF training in the HF Space?'))return;
const d=await execute('train','train-status','train-report',()=>api('train-oof',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({cohort_id:id})}));if(d?.job_id){$('job-id').value=d.job_id;startPoll()}});
$('cancel').addEventListener('click',async()=>{const id=$('job-id').value.trim();if(!/^[0-9a-f]{64}$/.test(id))return;if(!confirm('Request cancellation at the next training checkpoint?'))return;try{await api('jobs/'+id+'/cancel',{method:'POST'});$('train-status').textContent='Cancellation requested. Waiting for worker acknowledgement.';startPoll()}catch(e){$('train-status').textContent='Cancellation failed: '+e.message}});
$('jobs').addEventListener('click',()=>execute('jobs','train-status','runs-report',()=>api('jobs')));
$('runs').addEventListener('click',()=>execute('runs','train-status','runs-report',()=>api('runs')));refresh();})();
