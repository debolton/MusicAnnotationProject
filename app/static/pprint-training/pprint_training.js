(()=>{if(window.__pprintTrainerInitialised)return;window.__pprintTrainerInitialised=true;'use strict';const $=id=>document.getElementById(id);let busy=false;
const intendedUseLabels={model_training:'General model training',pprint_final_cnn:'P-print Final CNN',pprint_calibration:'P-print calibration',pprint_threshold:'P-print threshold selection',pprint_comparison:'P-print incumbent comparison'};
const api=AppCommon.apiClient('/api/pprint-training/');
function chosen(){return [...document.querySelectorAll('#dataset-list input:checked')].map(x=>x.value)}
function update(){const count=document.querySelectorAll('#dataset-list input[type=checkbox]').length;$('select-all').disabled=busy||!count;$('clear-selection').disabled=busy||!count;const n=chosen().length;$('inspect').disabled=busy||n!==1;$('smoke').disabled=busy||n!==1;$('create-cohort').disabled=busy||n<2;$('combined-preflight').disabled=busy;$('combined-train').disabled=busy}
async function execute(button,status,report,fn){busy=true;update();$(status).textContent='Working...';if(report)$(report).textContent='';try{const d=await fn();$(status).textContent='Completed. Development-only.';if(report)$(report).textContent=JSON.stringify(d,null,2);return d}catch(e){$(status).textContent='Blocked: '+e.message;return null}finally{busy=false;update()}}
async function refresh(){
  await execute('refresh','dataset-status',null,async()=>{
    const d=await api('datasets');
    $('dataset-list').replaceChildren();
    const details=new Map((d.dataset_details||[]).map(item=>[item.dataset_id,item]));
    const labels=d.datasets.map(id=>{
      const detail=details.get(id);
      const pages=Array.isArray(detail?.pages)?detail.pages.filter(page=>typeof page==='string'&&page):[];
      const pageLabel=pages.length
        ? pages.slice(0,3).join(', ')+(pages.length>3?` +${pages.length-3} more`:'')
        : `Dataset ${id.slice(0,8)}`;
      const batchName=typeof detail?.batch_name==='string'?detail.batch_name.trim():'';
      const sourceUses=[...new Set(Object.values(detail?.source_group_intended_uses||{}))];
      const purposeLabel=sourceUses.length
        ? sourceUses.map(use=>intendedUseLabels[use]||'Unknown intended use').join(', ')
        : 'Purpose unspecified';
      const name=[batchName,purposeLabel,pageLabel].filter(Boolean).join(' · ');
      return [id,name];
    });
    const counts=new Map();
    for(const [,name] of labels)counts.set(name,(counts.get(name)||0)+1);
    labels.sort((a,b)=>a[1].localeCompare(b[1],undefined,{sensitivity:'base'})||a[0].localeCompare(b[0]));
    for(const [id,name] of labels){
      const label=document.createElement('label'),check=document.createElement('input');
      check.type='checkbox';check.value=id;check.addEventListener('change',update);
      label.append(check,document.createTextNode(
        counts.get(name)>1?`${name} · ${id.slice(-8)}`:name
      ));
      $('dataset-list').append(label);
      const groups=details.get(id)?.undesignated_source_groups||[];
      if(groups.length){
        const container=document.createElement('div'),selects=[];
        for(const group of groups){
          const text=document.createElement('span'),select=document.createElement('select');
          text.textContent=`${group}: `;
          select.setAttribute('aria-label',`Intended use for ${group}`);
          select.add(new Option('Select intended use',''));
          for(const [value,title] of Object.entries(intendedUseLabels))select.add(new Option(title,value));
          container.append(text,select);selects.push([group,select]);
        }
        const button=document.createElement('button');button.type='button';button.textContent='Save intended uses';
        button.addEventListener('click',async()=>{
          const uses=Object.fromEntries(selects.map(([group,select])=>[group,select.value]));
          if(Object.values(uses).some(value=>!value)){$('dataset-status').textContent='Select an intended use for each source group.';return}
          if(!confirm('Save these intended uses permanently for this dataset?'))return;
          const result=await execute('refresh','dataset-status',null,()=>api(`datasets/${id}/source-designation`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({source_group_intended_uses:uses})}));
          if(result)await refresh();
        });
        container.append(button);$('dataset-list').append(container);
      }
    }
    $('dataset-status').textContent=d.datasets.length+' eligible dataset(s) found; '+(d.excluded||0)+' excluded.';
    return d;
  });
}
  $('select-all').addEventListener('click',()=>{document.querySelectorAll('#dataset-list input[type=checkbox]').forEach(x=>{x.checked=true});update()});
  $('clear-selection').addEventListener('click',()=>{document.querySelectorAll('#dataset-list input[type=checkbox]').forEach(x=>{x.checked=false});update()});
$('refresh').addEventListener('click',refresh);
$('inspect').addEventListener('click',()=>execute('inspect','dataset-status','dataset-report',()=>api('inspect?dataset_id='+encodeURIComponent(chosen()[0]))));
$('smoke').addEventListener('click',()=>execute('smoke','dataset-status','dataset-report',()=>api('smoke-test',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({dataset_id:chosen()[0]})})));
$('create-cohort').addEventListener('click',async()=>{const d=await execute('create-cohort','cohort-status','cohort-report',()=>api('cohorts',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({dataset_ids:chosen()})}));if(d?.cohort_id){$('cohort-id').value=d.cohort_id;refreshCohorts()}});
$('inspect-cohort').addEventListener('click',()=>{const id=$('cohort-id').value.trim();if(!/^[0-9a-f]{64}$/.test(id)){$('cohort-status').textContent='Enter a valid 64-character cohort ID';return}execute('inspect-cohort','cohort-status','cohort-report',()=>api('cohorts/'+id))});
let poll=null;
function stopPoll(){if(poll){clearInterval(poll);poll=null}}
async function checkJob(){const id=$('job-id').value.trim();if(!/^[0-9a-f]{64}$/.test(id)){$('train-status').textContent='Enter a valid job ID';return}
try{const d=await api('jobs/'+id);$('progress').value=Math.max(0,Math.min(100,Number(d.progress_percent)||0));const phases={preparing_fold:'Preparing fold',preparing_batches:'Preparing training batches (CPU)',gpu_training:'Training on GPU',epoch_complete:'Epoch completed',scoring_heldout:'Scoring held-out pixels',calibrating:'Calibrating probabilities',staging_page_channels:'Staging page channels from S3',training_final:'Training final model',calibrating_final:'Scoring calibration pixels',selecting_final_threshold:'Scoring threshold-selection pixels',publishing_final:'Publishing final artifacts',completed:'Completed'};const phase=phases[d.phase||d.stage]||d.stage||'Queued';const fold=d.fold&&d.job_kind!=='final'?` · current fold ${d.fold}/${d.folds_total||'?'}`:'';const ep=d.epoch!=null?` · current epoch ${d.epoch}/${d.epochs_total||'?'}`:'';const batches=d.batches_total&&d.job_kind!=='final'?` · current batch ${d.batch_completed||0}/${d.batches_total}`:'';const pages=(d.phase||d.stage)==='staging_page_channels'&&d.staging_pages_total?` · page ${(d.staging_pages_completed||0)+1}/${d.staging_pages_total}: ${d.staging_page}`:'';const rows=d.scoring_rows_total?` · scored pixels ${d.scored_rows||0}/${d.scoring_rows_total}`:'';const tensors=d.tensor_total?` · tensors ${d.tensor_completed||0}/${d.tensor_total} (${Math.round(100*(d.tensor_completed||0)/d.tensor_total)}%)`:'';$('train-status').textContent=`${d.state}: ${phase}${fold}${ep}${batches}${pages}${rows}${tensors}`;$('train-report').textContent=JSON.stringify(d,null,2);if(d.job_kind==='final'&&d.state==='COMPLETED'&&d.run_id)$('final-run-id').value=d.run_id;$('cancel').disabled=!['QUEUED','RUNNING'].includes(d.state);if(['COMPLETED','FAILED','CANCELLED','INTERRUPTED'].includes(d.state)){stopPoll();refreshRecovery()}}
catch(e){$('train-status').textContent='Status temporarily unavailable: '+e.message}}
const checkJobForCombined=checkJob;
checkJob=async()=>{await checkJobForCombined();const raw=$('train-report').textContent;if(!raw)return;const d=JSON.parse(raw);if(d.job_kind==='final'&&d.batches_total)$('train-status').textContent+=` · current batch ${d.batch_completed||0}/${d.batches_total}`;if(d.latest_loss!=null&&d.stage==='epoch_complete')$('train-status').textContent+=` · loss ${Number(d.latest_loss).toFixed(4)}`;if(d.status_upload_error)$('train-status').textContent+=` · status upload failed: ${d.status_upload_error}`;if(d.job_kind==='combined'&&d.state==='COMPLETED'&&d.final_run_id)$('final-run-id').value=d.final_run_id;const id=$('job-id').value.trim();if(/^[a-f0-9]{64}$/.test(id)){$('training-timing-log').href='/api/pprint-training/jobs/'+id+'/timings';$('training-timing-log').hidden=false}if(d.training_timing_last_epoch)$('training-timing').textContent=JSON.stringify(d.training_timing_last_epoch,null,2)};
function startPoll(recovery=false){stopPoll();checkJob();let fast=recovery;poll=setInterval(()=>{checkJob();if(fast&&$('train-status').textContent.includes('Training on GPU')){fast=false;stopPoll();poll=setInterval(checkJob,5000)}},recovery?1000:5000)}
$('check-job').addEventListener('click',startPoll);const previousJob=localStorage.getItem('pprint-active-training-job');if(previousJob&&/^[a-f0-9]{64}$/.test(previousJob)){$('job-id').value=previousJob;startPoll()}
async function checkPrepare(){const id=$('cohort-id').value.trim();if(!/^[0-9a-f]{64}$/.test(id)){$('prepare-status').textContent='Enter a valid cohort ID';return}try{const v=await api('prepare/'+id);$('prepare-report').textContent=JSON.stringify(v,null,2);$('prepare-progress').value=Number(v.progress_percent)||0;$('prepare-status').textContent=v.ready?'READY for GPU training':((v.state||'NOT_PREPARED')+' · '+(v.pages_completed||0)+' / '+(v.pages_total||'?')+' pages');if(['COMPLETED','FAILED','CANCELLED'].includes(v.state)){stopPreparePoll();if(lastPreparedRefresh!==id+':'+v.state){lastPreparedRefresh=id+':'+v.state;refreshCohorts()}}}catch(e){$('prepare-status').textContent=e.message}}
$('prepare').addEventListener('click',async()=>{const id=$('cohort-id').value.trim();if(!/^[0-9a-f]{64}$/.test(id))return;await execute('prepare','prepare-status','prepare-report',()=>api('prepare',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({cohort_id:id})}));checkPrepare();startPreparePoll()});
$('check-prepare').addEventListener('click',checkPrepare);
 let prepTimer=null,prepBusy=false;
 function stopPreparePoll(){if(prepTimer)clearInterval(prepTimer);prepTimer=null}
 function startPreparePoll(){stopPreparePoll();prepTimer=setInterval(async()=>{if(prepBusy)return;prepBusy=true;try{await checkPrepare()}finally{prepBusy=false}},3000)}
 let cohortRequest=null, cohortRows=new Map(), lastPreparedRefresh='';
 function renderCohorts(rows){
  const select=$('training-cohort'),previous=select.value,current=$('cohort-id').value.trim();
  cohortRows=new Map();for(const c of rows){if(/^[a-f0-9]{64}$/.test(c.cohort_id||''))cohortRows.set(c.cohort_id,c)}
  const sorted=[...cohortRows.values()].sort((a,b)=>a.cohort_id.localeCompare(b.cohort_id));
  const pickers=[
   {element:select,placeholder:'Select a prepared cohort',allowed:c=>c.ready===true&&c.trainable===true},
   {element:$('final-auxiliary-cohort'),placeholder:'Select a prepared auxiliary cohort',allowed:c=>c.ready===true||c.state==='NOT_ELIGIBLE'},
   {element:$('final-assess-cohort'),placeholder:'Select an evaluation cohort',allowed:c=>c.state!=='UNVERIFIED'}
  ];
  for(const picker of pickers){
   const selected=picker.element.value;
   const options=[new Option(picker.placeholder,'')];
   for(const c of sorted){
    const pages=Array.isArray(c.pages)?c.pages.length:(c.pages??'?');
    const groups=Array.isArray(c.source_groups)?c.source_groups.length:(c.source_groups??'?');
    const label=`${pages} pages · ${groups} groups · ${c.state||'Unavailable'} · ${c.cohort_id.slice(0,10)}`;
    const option=new Option(label,c.cohort_id);option.disabled=!picker.allowed(c);options.push(option);
   }
   picker.element.replaceChildren(...options);
   if(cohortRows.has(selected)&&picker.allowed(cohortRows.get(selected)))picker.element.value=selected;
  }
  const choice=[previous,current].find(id=>cohortRows.has(id)&&cohortRows.get(id).ready===true&&cohortRows.get(id).trainable===true);
  if(choice)select.value=choice;
  updateCohortSummary();window.dispatchEvent(new Event('pprint-cohort-changed'));
 }
 function updateCohortSummary(){
  const c=cohortRows.get($('training-cohort').value),summary=$('cohort-summary');
  if(!summary)return;
  summary.textContent=c?`Pages: ${Array.isArray(c.pages)?c.pages.length:(c.pages??'?')}  |  Source groups: ${Array.isArray(c.source_groups)?c.source_groups.length:(c.source_groups||'?')}  |  Status: ${c.ready&&c.trainable?'Ready for training':'Unavailable'}  |  ID: ${c.cohort_id}`:'Choose a cohort to see its details.';
 }
 function refreshCohorts(){
  if(cohortRequest)return cohortRequest;
  $('refresh-cohorts').disabled=true;$('refresh-assessment-cohorts').disabled=true;
  cohortRequest=(async()=>{try{const d=await api('cohorts');renderCohorts(Array.isArray(d.cohorts)?d.cohorts:[]);$('cohort-list-status').textContent='Cohort list updated.';$('assessment-cohort-status').textContent='Cohort list updated.'}
   catch(e){const message='Cohort discovery unavailable: '+e.message;$('cohort-list-status').textContent=message;$('assessment-cohort-status').textContent=message}
   finally{$('refresh-cohorts').disabled=false;$('refresh-assessment-cohorts').disabled=false;cohortRequest=null}})();
  return cohortRequest;
 }
 $('refresh-cohorts').addEventListener('click',refreshCohorts);
 $('refresh-assessment-cohorts').addEventListener('click',refreshCohorts);
 $('training-cohort').addEventListener('change',()=>{updateCohortSummary();window.dispatchEvent(new Event('pprint-cohort-changed'))});
 refreshCohorts();
 const saved=localStorage.getItem('pprint-preparing-cohort');if(saved&&/^[a-f0-9]{64}$/.test(saved)){$('cohort-id').value=saved;checkPrepare().then(()=>{if(!['COMPLETED','FAILED','CANCELLED'].includes(($('prepare-report').textContent&&JSON.parse($('prepare-report').textContent).state)||''))startPreparePoll()}).catch(()=>{})}
 $('prepare').addEventListener('click',()=>{const id=$('cohort-id').value.trim();if(/^[a-f0-9]{64}$/.test(id))localStorage.setItem('pprint-preparing-cohort',id)});
function finalRequest(){return {cohort_id:$('training-cohort').value.trim(),auxiliary_cohort_id:$('final-auxiliary-cohort').value.trim(),calibration_groups:$('final-calibration-groups').value.split('\n').map(s=>s.trim()).filter(Boolean),threshold_groups:$('final-threshold-groups').value.split('\n').map(s=>s.trim()).filter(Boolean)}}
$('final-inspect-cohort').addEventListener('click',async()=>{const id=$('final-auxiliary-cohort').value.trim();if(!/^[a-f0-9]{64}$/.test(id)){$('final-status').textContent='Select an auxiliary cohort';return}try{const d=await api('cohorts/'+id),uses=d.source_group_intended_uses||{};const calibration=Object.keys(uses).filter(group=>uses[group]==='pprint_calibration').sort(),threshold=Object.keys(uses).filter(group=>uses[group]==='pprint_threshold').sort();$('final-calibration-groups').value=calibration.join('\n');$('final-threshold-groups').value=threshold.join('\n');$('final-status').textContent='Pre-filled role groups from ingestion designations; verify before training.';$('final-report').textContent=JSON.stringify(d.source_group_names.map(group=>({source_group:group,intended_use:uses[group]||'unspecified'})),null,2)}catch(e){$('final-status').textContent='Cannot inspect cohort: '+e.message}});
$('combined-preflight').addEventListener('click',()=>execute('combined-preflight','final-status','final-report',()=>api('combined/preflight',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(finalRequest())})));
$('combined-train').addEventListener('click',async()=>{if(!confirm('Start one paid GPU workflow that runs OOF training and then trains the whole model? Gold-standard data must remain separate.'))return;const d=await execute('combined-train','final-status','final-report',()=>api('combined/train',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(finalRequest())}));if(d?.job_id){$('job-id').value=d.job_id;localStorage.setItem('pprint-active-training-job',d.job_id);startPoll()}});
$('final-inspect-run').addEventListener('click',()=>{const id=$('final-run-id').value.trim();if(!/^[a-f0-9]{64}$/.test(id)){$('final-status').textContent='Enter a valid final run ID';return}execute('final-inspect-run','final-status','final-report',()=>api('final/runs/'+id))});
$('cancel').addEventListener('click',async()=>{const id=$('job-id').value.trim();if(!/^[0-9a-f]{64}$/.test(id))return;if(!confirm('Request cancellation at the next training checkpoint?'))return;try{await api('jobs/'+id+'/cancel',{method:'POST'});$('train-status').textContent='Cancellation requested. Waiting for worker acknowledgement.';startPoll()}catch(e){$('train-status').textContent='Cancellation failed: '+e.message}});

  let recoveryTimer=null;
  async function refreshRecovery(){
    if(recoveryTimer){clearTimeout(recoveryTimer);recoveryTimer=null}
    const list=$('recovery-list');list.replaceChildren();$('recovery-status').textContent='Checking saved runs...';
    try{
      const response=await api('development/recoverable-runs');const rows=response.runs||[];
      $('recovery-status').textContent=rows.length?`${rows.length} interrupted or incomplete run(s) found.`:'No interrupted runs found.';
      if(!poll&&rows.some(row=>row.status==='RUNNING'))recoveryTimer=setTimeout(refreshRecovery,3000);
      for(const row of rows){
        const card=document.createElement('div');card.className='recovery-card';
        const title=document.createElement('strong');title.textContent=`Cohort ${(row.cohort_id||'?').slice(0,12)} · ${row.completed_folds||0}/${row.folds_total||'?'} folds`;
        const info=document.createElement('p');info.textContent=row.error?`${row.status}: ${row.error}`:
          `${row.status==='RUNNING'?'Training in progress':row.oof_completed?'Final model needs training':'Interrupted'} · run ${row.run_id}`;
        card.append(title,info);
        if(row.can_request_resume){
          const resume=document.createElement('button');resume.type='button';resume.textContent='Resume';
          resume.onclick=async()=>{
            resume.disabled=true;
            try{
              const job=await api('development/resume-selected',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({run_id:row.run_id})});
              $('job-id').value=job.job_id;localStorage.setItem('pprint-active-training-job',job.job_id);
              $('train-status').textContent='Resuming training...';startPoll(true);await refreshRecovery();
            }catch(e){$('recovery-status').textContent='Resume refused: '+e.message;resume.disabled=false}
          };
          card.append(resume);
        }
        if(!row.oof_completed && row.can_request_resume){
          const del=document.createElement('button');del.type='button';del.className='recovery-delete';del.textContent='Delete partial run';
          del.title='Deletes this incomplete run and its saved training evidence after safety checks';
          del.onclick=async()=>{
            const typed=prompt('Delete this incomplete run and its saved evidence? Type the FULL run ID to confirm:', '');
            if(typed!==row.run_id)return;
            del.disabled=true;$('recovery-status').textContent='Checking whether this run can be deleted safely...';
            try{await api('development/delete-partial-run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({run_id:row.run_id,confirm_run_id:typed})});await refreshRecovery()}
            catch(e){
                const raw=String(e.message||'Unknown error');
                const note=document.createElement('div');note.className='recovery-warning';note.setAttribute('role','alert');
                const heading=document.createElement('strong');heading.textContent='Cannot delete this run';
                const explanation=document.createElement('p');
                explanation.textContent=raw.includes('Completed runs')?'This run is complete and cannot be deleted here.':raw.includes('Unknown run evidence')?'This run contains files MART cannot safely classify. No files were deleted.':'MART could not confirm this run is safe to delete. No files were deleted.';
                const details=document.createElement('details');const summary=document.createElement('summary');summary.textContent='Technical details';const technical=document.createElement('pre');technical.textContent=raw;details.append(summary,technical);
                note.append(heading,explanation,details);card.append(note);$('recovery-status').textContent='Deletion refused. See explanation in the run card.';del.disabled=false
              }
          };
          card.append(del);
        }
          list.append(card);
      }
    }catch(e){$('recovery-status').textContent='Recovery discovery unavailable: '+e.message}
  }
  $('refresh-recovery').addEventListener('click',refreshRecovery);
  refreshRecovery();
refresh();})();
