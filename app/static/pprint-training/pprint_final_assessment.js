(()=>{
'use strict';
const root=document.getElementById('pprint-final-assessment');
if(!root)return;
const get=id=>document.getElementById(id);
const picker=get('final-assess-run'),status=get('final-assess-status'),start=get('final-assess-start');
const download=get('final-assess-download'),summary=get('final-assess-summary');
const context=get('final-assess-context'),report=get('final-assess-report');
let result=null;
function node(tag,text,className){
 const element=document.createElement(tag);
 if(text!==undefined)element.textContent=String(text);
 if(className)element.className=className;
 return element;
}
function fmt(value,digits=0){
 return value===null||value===undefined||value===''?'Not measured':
  Number.isFinite(Number(value))?Number(value).toLocaleString('en-GB',{minimumFractionDigits:digits,maximumFractionDigits:digits}):'Not measured';
}
function renderContext(data){
 context.replaceChildren();
 const truth=data.release2_diagnostics?.truth_counts||{};
 const challenger=data.challenger||{},incumbent=data.incumbent||{};
 const truePrint=Number(challenger.true_print)||0;
 const falseAnnotation=Number(challenger.false_annotation)||0;
 const uncertain=Number(challenger.truth_uncertain)||0;
 const binarySelected=truePrint+falseAnnotation;
 const binaryPrecision=binarySelected?truePrint/binarySelected:null;
 const target=Number(data.threshold_selection_target_precision);
 const eligiblePrint=Number(truth['1']);
 const observedRecall=eligiblePrint>0?truePrint/eligiblePrint:null;
 const pages=data.page_results||[];
 const added=Number(data.challenger_only??data.challenger_print)||0;
 const groups=new Map();
 for(const page of pages){
  const name=String(page.source_group||'Unreported source group');
  if(!groups.has(name))groups.set(name,{truePrint:0,falseAnnotation:0,uncertain:0,pages:0});
  const group=groups.get(name);
  group.truePrint+=Number(page.challenger_only_true)||0;
  group.falseAnnotation+=Number(page.challenger_only_false)||0;
  group.uncertain+=Number(page.challenger_only_uncertain)||0;
  group.pages++;
 }
 const namedGoldStandard=[...groups.keys()].some(name=>/gold[\s_-]*standard/i.test(name));
 const panel=node('section',undefined,'final-assessment-context-panel');
 const banner=node('div',undefined,namedGoldStandard?'final-assessment-banner warning':'final-assessment-banner');
 banner.append(node('h3',added?'Mixed signal: PRINT recovery found; safety questions remain open':'No additional PRINT candidates selected by this policy'));
 banner.append(node('p',
  `The final CNN selected ${fmt(data.challenger_print)} eligible pixels; frozen V8.2f selected ${fmt(data.incumbent_print)}. ${truePrint?'The observed recovery is a useful signal, but this is not a promotion verdict.':'This comparison provides no evidence of additional PRINT recovery.'}`));
 panel.append(banner);
 if(namedGoldStandard){
  panel.append(node('p',
   `Source-group names include “gold standard”, but this report says independent validation is ${data.independent_validation||'NOT TESTED'}. Confirm the evaluation cohort's role, provenance, and isolation before treating these numbers as gold-standard evidence.`,
   'final-assessment-warning'));
 }

 const table=node('table',undefined,'final-assessment-metrics');
 const head=node('thead'),header=node('tr');
 for(const label of ['Measure','Observed','Interpretation'])header.append(node('th',label));
 head.append(header);table.append(head);
 const body=node('tbody');
 const rows=[
  ['Incremental PRINT candidates',fmt(data.challenger_only??data.challenger_print),`${fmt(data.incumbent_print)} selected by frozen V8.2f; all challenger selections are additional.`],
  ['Correct PRINT-labelled candidates',fmt(truePrint),eligiblePrint>0?`${fmt(observedRecall*100,1)}% of the cohort's ${fmt(eligiblePrint)} eligible PRINT-labelled pixels.`:'Eligible PRINT denominator unavailable.'],
  ['Annotation-labelled candidates',fmt(falseAnnotation),binaryPrecision===null?'No binary-labelled selections to estimate precision.':`${fmt(binaryPrecision*100,1)}% binary-label precision (${fmt(truePrint)} / ${fmt(binarySelected)});${Number.isFinite(target)?` policy selection target was ${fmt(target*100,1)}%.`:''}`],
  ['Uncertain-truth candidates',fmt(uncertain),'These are uncertain ground-truth labels, not model UNCERTAIN decisions. They are excluded from binary precision.'],
  ['Coverage of this comparison',`${fmt(pages.length)} pages · ${fmt(groups.size)} source groups`,'Promising results on a small number of groups do not establish generalization.'],
 ];
 for(const [label,value,meaning] of rows){
  const row=node('tr');row.append(node('th',label),node('td',value),node('td',meaning));body.append(row);
 }
 table.append(body);panel.append(table);

 if(groups.size){
  panel.append(node('h4','Results by source group'));
  const groupTable=node('table',undefined,'final-assessment-groups');
  const groupHead=node('thead'),groupHeader=node('tr');
  for(const label of ['Source group','Pages','PRINT','Annotation','Uncertain truth'])groupHeader.append(node('th',label));
  groupHead.append(groupHeader);groupTable.append(groupHead);
  const groupBody=node('tbody');
  for(const [name,counts] of groups){
   const row=node('tr');
   row.append(node('th',name),node('td',fmt(counts.pages)),node('td',fmt(counts.truePrint)),
    node('td',fmt(counts.falseAnnotation)),node('td',fmt(counts.uncertain)));
   groupBody.append(row);
  }
  groupTable.append(groupBody);panel.append(groupTable);
 }

 const missing=data.missing_evidence||[];
 const verdict=node('div',undefined,'final-assessment-evidence');
 verdict.append(node('h4',`Assessment status: ${String(data.status||'INCOMPLETE').replaceAll('_',' ')}`));
 verdict.append(node('p',`Promotion authorized: ${data.promotion_authorised===true?'yes':'no'}. Independent validation: ${data.independent_validation||'NOT TESTED'}.`));
 verdict.append(node('p',`This compares paired p_print decisions only; incumbent PRINT decisions were ${fmt(incumbent.true_print)} true, ${fmt(incumbent.false_annotation)} false, and ${fmt(incumbent.truth_uncertain)} uncertain.`));
 if(missing.length){
  verdict.append(node('h4','Still needed before a safety conclusion'));
  const list=node('ul');
  for(const item of missing)list.append(node('li',String(item).replaceAll('_',' ')));
  verdict.append(list);
 }
 panel.append(verdict);
 const caveats=[`${fmt(falseAnnotation)} annotation-labelled selections`,`${fmt(uncertain)} uncertain-truth selections`,
  ...missing.map(item=>String(item).replaceAll('_',' ')),`only ${fmt(groups.size)} source groups`];
 panel.append(node('p',
  `${added&&Number(data.incumbent_print)===0?'Takeaway: this is a useful development signal because the challenger recovered PRINT-labelled pixels where the incumbent selected none.':'Takeaway: interpret this paired result only within the tested cohort.'} ${caveats.join('; ')} mean it is not yet evidence of safe end-to-end improvement.`,
  'final-assessment-takeaway'));
 context.append(panel);
}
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
 start.disabled=true;download.disabled=true;result=null;report.textContent='';summary.textContent='';context.replaceChildren();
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
    summary.textContent=`Assessment complete on ${fmt(result.eligible_pixels)} eligible pixels. Promotion is not authorized.`;
    renderContext(result);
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
