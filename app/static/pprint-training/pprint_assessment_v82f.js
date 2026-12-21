/* BandSync Step 6 compact results renderer. UI-only; no polling or backend changes.
   Call BandSyncGatePanel.render(result, document.getElementById('v82f-gates'))
   from the EXISTING successful async completion handler. */
(function(global){
'use strict';
const labels={D1:'Integrity and replay',D2:'Outside-mask / non-PRINT equivalence',D3:'Catastrophic components',D4:'False/true ratio',D5:'False-preservation rate',D6:'Net safety utility',D7:'Meaningful benefit',D8:'Source-group stability',D9:'Hard-negative safety',D10:'Uncertainty and coverage',D11:'Non-learned baseline',D12:'Visual audit'};
const safe=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const num=x=>x===null||x===undefined||x===''?null:(Number.isFinite(Number(x))?Number(x):null);
const fmt=(x,d=2)=>num(x)===null?'Not measured':Number(x).toLocaleString('en-GB',{maximumFractionDigits:d});
  const metrics=[
   ['D4','False / true ratio',r=>r.promotion_gateway?.development?.metrics?.false_true_ratio,'≤ 0.10',v=>fmt(v,3)],
   ['D4','Page-bootstrap 95% upper',r=>r.promotion_gateway?.development?.metrics?.bootstrap_false_true_95_upper,'≤ 0.20',v=>fmt(v,3)],
   ['D5','False-preservation rate',r=>r.promotion_gateway?.development?.metrics?.false_preservation_rate,'≤ 0.50%',v=>v===null?'Not measured':fmt(v*100,2)+'%'],
   ['D5','Wilson 95% upper',r=>r.promotion_gateway?.development?.metrics?.wilson_95_upper,'≤ 1.00%',v=>v===null?'Not measured':fmt(v*100,2)+'%'],
   ['D5','Page-bootstrap 95% upper (diagnostic)',r=>r.promotion_gateway?.development?.metrics?.bootstrap_false_preservation_95_upper,'≤ 1.00%',v=>v===null?'Not measured':fmt(v*100,2)+'%'],
   ['D6','Net safety utility',r=>r.promotion_gateway?.development?.metrics?.utility,'> 0',v=>fmt(v,0)],
   ['D6','Page-bootstrap 95% lower',r=>r.promotion_gateway?.development?.metrics?.bootstrap_utility_95_lower,'> 0',v=>fmt(v,1)],
   ['D7','Additional true PRINT',r=>r.challenger?.true_print,'≥ 500 pixels',v=>fmt(v,0)]
  ];
  const boundsPass=(id,index,v)=>v===null?'PENDING':id==='D4'?(v<=(index===1?.20:.10)?'PASS':'FAIL'):id==='D5'?(v<=(index===2?.005:.01)?'PASS':'FAIL'):id==='D6'?(v>0?'PASS':'FAIL'):'NOTED';
function render(result,target){
 if(!target)throw Error('Missing gate panel target');
 const pg=result?.promotion_gateway||{}, dev=pg.development||{}, raw=dev.gates||{};
 const gates=Array.isArray(raw)?raw:Object.entries(raw).map(([id,g])=>({id,...g}));
 const byId=new Map(gates.map(g=>[g.id||g.gate_id||g.code,g]));
 const status=g=>String(g?.status||'PENDING').toUpperCase();
 const failed=gates.filter(g=>status(g)==='FAIL'),pending=gates.filter(g=>status(g)==='PENDING'),passed=gates.filter(g=>status(g)==='PASS');
 const verdict=dev.status||dev.verdict||pg.status||'NOT EVALUATED';
    const rows=metrics.map(([id,label,get,limit,format],i)=>{const v=num(get(result));const st=id==='D7'?status(byId.get('D7')):boundsPass(id,i,v);return `<tr><td><b>${id}</b> ${safe(label)}</td><td>${safe(format(v))}</td><td>${safe(limit)}</td><td><strong class="bs-${st.toLowerCase()}">${safe(st)}</strong></td></tr>`}).join('');
const detail=(g)=>{const id=g.id||g.gate_id||g.code||'?';const f=g.failed_checks||[],m=g.missing_checks||[];let evidence=[...f,...m].join('; ')||g.reason;
  if(!evidence&&id==='D2'&&status(g)==='PASS'){const a=result.whole_page_audit||[];const fields=['outside_mask_drift','nonprint_drift','changed_not_observed','baseline_outside_mask_drift'];if(a.length&&a.every(x=>fields.every(k=>x[k]===0)&&x.frozen_operator_replay_exact===true))evidence=`${a.length} whole pages audited; zero outside-mask/non-PRINT drift; frozen incumbent replay exact (not challenger replay).`;}
  if(!evidence&&id==='D3'&&status(g)==='PASS'){const a=result.development_audit||{};if(a.D3_catastrophic_method==='global_false_upper_bound_lt_20'&&a.D3_catastrophic_components===0)evidence=`Zero catastrophic components by global false-pixel bound: ${result.challenger_only_truth?.false_annotation} total false pixels (<20). Not a spatial component audit.`;else if(a.D3_catastrophic_method==='authoritative_component_audit')evidence='Zero catastrophic components from authoritative component audit.';}
  return `<li><b>${safe(id)} ${safe(g.title||g.name||labels[id]||'')}</b><span>${safe(evidence||'No detailed evidence supplied').replace(/\bge\b/g,'≥').replace(/\ble\b/g,'≤')}</span></li>`};
 target.innerHTML=`<style>.bs-gate{font:inherit;color:#14243c}.bs-gate .bs-banner{border-left:4px solid #b42318;background:#fff5f3;padding:12px 16px;border-radius:6px}.bs-gate h3{margin:0 0 6px}.bs-gate p{margin:6px 0}.bs-gate table{width:100%;border-collapse:collapse;margin:12px 0;font-size:14px}.bs-gate th{text-align:left;background:#f0f4f8}.bs-gate th,.bs-gate td{padding:9px;border-bottom:1px solid #dbe3ed}.bs-gate td small{display:block;color:#596779}.bs-gate .bs-fail{color:#b42318}.bs-gate .bs-pending{color:#925900}.bs-gate .bs-pass{color:#087443}.bs-gate details{border:1px solid #d3dce8;border-radius:7px;margin:8px 0;padding:10px 14px}.bs-gate summary{cursor:pointer;font-weight:700}.bs-gate li{padding:5px 0}.bs-gate li span{display:block;color:#526075}.bs-gate .bs-note{font-size:13px;color:#596779}</style><section class="bs-gate"><div class="bs-banner"><h3>Challenger not eligible for promotion</h3><p><strong>${safe(String(verdict).replaceAll('_',' '))}</strong> · ${failed.length} failed · ${pending.length} awaiting evidence · ${passed.length} passed</p><p class="bs-note">Numerical findings are diagnostic until cohort provenance is authenticated. Frozen V8.2f remains unchanged.</p></div><h3 style="margin-top:14px">Measured against permitted limits</h3><table><thead><tr><th>Gate / metric</th><th>Achieved</th><th>Permitted</th><th>Result / size of miss</th></tr></thead><tbody>${rows}</tbody></table><p class="bs-note">Confidence bounds use 10,000 whole-page bootstrap resamples (seed 42). D5 Wilson is the registered gate; the bootstrap rate is supplementary. No model rerun.</p><details><summary>Failed gates (${failed.length})</summary><ul>${failed.map(detail).join('')}</ul></details><details><summary>Outstanding evidence (${pending.length})</summary><ul>${pending.map(detail).join('')}</ul></details><details><summary>Passed gates (${passed.length})</summary><ul>${passed.map(detail).join('')}</ul></details><details><summary>Independent validation: ${safe(pg.independent?.status||pg.independent?.verdict||'NOT EVALUATED')}</summary><p>No independent gate is presumed passed without a locked independent cohort.</p></details></section>`;
}
global.BandSyncGatePanel={render};
})(window);

(()=>{const root=document.getElementById('pprint-assessment-v82f');if(!root)return;const get=id=>root.querySelector('#'+id);const btn=get('v82f-assess'),status=get('v82f-status'),panel=get('v82f-progress'),phase=get('v82f-phase'),activity=get('v82f-activity'),elapsed=get('v82f-elapsed'),bar=get('v82f-progress-bar'),download=get('v82f-download');let busy=false,decision=null;panel.querySelector('p')?.remove();bar.style.animation='none';bar.style.width='0%';function showResult(data,id){
 decision=data;download.disabled=false;
 get('v82f-report').textContent=JSON.stringify(data,null,2);
 window.BandSyncGatePanel.render(data,get('v82f-gates'));
 status.textContent='Assessment complete. Promotion not authorised.';
 }
 download.addEventListener('click',()=>{if(!decision)return;const u=URL.createObjectURL(new Blob([JSON.stringify(decision,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=u;a.download='pprint_promotion_decision_'+decision.run_id+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)});btn.addEventListener('click',async()=>{if(busy)return;const id=get('v82f-run').value.trim();if(!/^[a-f0-9]{64}$/.test(id)){status.textContent='Invalid run ID';return}busy=true;btn.disabled=true;download.disabled=true;decision=null;panel.hidden=false;get('v82f-report').textContent='';get('v82f-gates').replaceChildren();const started=Date.now();try{const start=await fetch('/pprint-assessment/jobs/'+id,{method:'POST',cache:'no-store'});if(!start.ok)throw Error('Start HTTP '+start.status+': '+(await start.text()).slice(0,300));const job=await start.json();while(true){const response=await fetch('/pprint-assessment/jobs/status/'+job.job_id,{cache:'no-store'});if(!response.ok)throw Error('Status HTTP '+response.status);const j=await response.json();phase.textContent=j.stage;status.textContent=j.state;elapsed.textContent='Elapsed: '+Math.floor((Date.now()-started)/1000)+'s';const total=j.total_pages,done=j.completed_pages;activity.textContent=total!==null&&total!==undefined?'Pages scored: '+done+' / '+total+(j.current_page?' | Last completed: '+j.current_page:''):'Backend stage: '+j.stage;bar.style.width=total>0?Math.min(100,100*done/total)+'%':'0%';if(j.state==='SUCCEEDED'){showResult(j.result,id);break}if(j.state==='FAILED')throw Error(j.error||'Assessment failed');await new Promise(resolve=>setTimeout(resolve,1200))}}catch(e){status.textContent='Assessment failed: '+e.message}finally{busy=false;btn.disabled=false;panel.hidden=true}})})();
// Optional run picker. Original assessment polling, gates and download remain intact.
(()=>{'use strict';const picker=document.getElementById('v82f-run');if(!picker)return;
let all=[];const allToggle=document.getElementById('v82f-all-runs');
function draw(){const cohort=document.getElementById('training-cohort')?.value||'';const selected=picker.value;picker.replaceChildren(new Option('Select completed challenger run',''));for(const r of all){if(!allToggle.checked&&cohort&&r.cohort_id!==cohort)continue;const label='Challenger '+r.run_id.slice(0,10)+' · Cohort '+String(r.cohort_id||'unknown').slice(0,10)+' · '+r.folds+' folds · Completed';picker.add(new Option(label,r.run_id))}if([...picker.options].some(x=>x.value===selected))picker.value=selected}
async function refresh(){try{const response=await fetch('/api/pprint-training/runs/details',{cache:'no-store'});if(!response.ok)throw Error('HTTP '+response.status);all=(await response.json()).runs||[];draw()}catch(e){document.getElementById('v82f-status').textContent='Run listing unavailable: '+e.message}}
allToggle?.addEventListener('change',draw);document.getElementById('v82f-refresh-runs')?.addEventListener('click',refresh);window.addEventListener('pprint-cohort-changed',draw);refresh();
})();
