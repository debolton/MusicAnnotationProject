(()=>{
'use strict';
const root=document.getElementById('pprint-final-assessment');
if(!root)return;
const get=id=>document.getElementById(id);
const picker=get('final-assess-run'),status=get('final-assess-status'),start=get('final-assess-start');
const download=get('final-assess-download'),summary=get('final-assess-summary'),report=get('final-assess-report');
let result=null;
async function request(url,options){
 const response=await fetch(url,{cache:'no-store',...options});
 if(!response.ok){let detail;try{detail=(await response.json()).detail}catch{detail=response.statusText}throw Error(detail||`HTTP ${response.status}`)}
 return response.json();
}
async function refresh(){
 try{
  const data=await request('/api/pprint-training/final-runs'),previous=picker.value;
  picker.replaceChildren(new Option('Select completed final run',''));
  for(const run of data.runs||[]){
   if(!['FINAL_DEVELOPMENT_SCORED','FINAL_NO_FEASIBLE_THRESHOLD'].includes(run.status))continue;
   picker.add(new Option(`Final ${run.run_id.slice(0,10)} · Cohort ${run.development_cohort_id.slice(0,10)} · ${run.status}`,run.run_id));
  }
  if([...picker.options].some(option=>option.value===previous))picker.value=previous;
  status.textContent=`${picker.options.length-1} completed final run(s).`;
 }catch(error){status.textContent='Final run listing unavailable: '+error.message}
}
get('final-assess-refresh').addEventListener('click',refresh);
start.addEventListener('click',async()=>{
 const finalRun=picker.value,cohort=get('final-assess-cohort').value.trim();
 if(!/^[a-f0-9]{64}$/.test(finalRun)||!/^[a-f0-9]{64}$/.test(cohort)){
  status.textContent='Select a final run and enter a valid evaluation cohort ID.';return;
 }
 start.disabled=true;download.disabled=true;result=null;report.textContent='';summary.textContent='';
 try{
  const job=await request('/pprint-assessment/final/jobs',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({final_run_id:finalRun,evaluation_cohort_id:cohort})});
  while(true){
   const state=await request('/pprint-assessment/jobs/status/'+job.job_id);
   const count=state.total_pages!=null?` · ${state.completed_pages} / ${state.total_pages}`:'';
   status.textContent=`${state.state}: ${state.stage}${count}`;
   if(state.state==='FAILED')throw Error(state.error||'Assessment failed');
   if(state.state==='SUCCEEDED'){
    result=state.result;report.textContent=JSON.stringify(result,null,2);download.disabled=false;
    const c=result.challenger,i=result.incumbent;
    summary.textContent=`Development-only paired decisions on ${result.eligible_pixels.toLocaleString()} eligible pixels. Final CNN: ${c.true_print} true print, ${c.false_annotation} false annotation, ${c.truth_uncertain} uncertain truth. V8.2f: ${i.true_print} true print, ${i.false_annotation} false annotation, ${i.truth_uncertain} uncertain truth. No promotion authorised.`;
    break;
   }
   await new Promise(resolve=>setTimeout(resolve,1200));
  }
 }catch(error){status.textContent='Comparison failed: '+error.message}
 finally{start.disabled=false}
});
download.addEventListener('click',()=>{
 if(!result)return;
 const url=URL.createObjectURL(new Blob([JSON.stringify(result,null,2)],{type:'application/json'}));
 const link=document.createElement('a');link.href=url;link.download=`pprint_final_comparison_${result.run_id}.json`;link.click();
 setTimeout(()=>URL.revokeObjectURL(url),1000);
});
refresh();
})();
