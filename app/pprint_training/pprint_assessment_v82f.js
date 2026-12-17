(()=>{const root=document.getElementById('pprint-assessment-v82f');if(!root)return;const get=id=>root.querySelector('#'+id);const btn=get('v82f-assess'),status=get('v82f-status'),panel=get('v82f-progress'),phase=get('v82f-phase'),activity=get('v82f-activity'),elapsed=get('v82f-elapsed'),bar=get('v82f-progress-bar'),download=get('v82f-download');let busy=false,decision=null;panel.querySelector('p')?.remove();bar.style.animation='none';bar.style.width='0%';function showResult(data,id){
 decision=data;download.disabled=false;
 get('v82f-report').textContent=JSON.stringify(data,null,2);
 const target=get('v82f-gates');target.replaceChildren();
 const pg=data.promotion_gateway||{},dev=pg.development||{},gates=dev.gates||[];
 const add=(tag,text,parent=target)=>{const n=document.createElement(tag);n.textContent=text;parent.append(n);return n};
 const block=(title,colour)=>{const n=document.createElement('section');n.style.cssText='border:1px solid #d6dfeb;border-left:5px solid '+colour+';padding:14px;margin:12px 0;border-radius:6px;background:#fff';const h=document.createElement('h3');h.textContent=title;h.style.margin='0 0 8px';n.append(h);target.append(n);return n};
 const verdict=dev.status||'INSUFFICIENT_EVIDENCE';
 status.textContent='Assessment complete. Promotion not authorised.';
 const head=block('Promotion decision: '+verdict.replaceAll('_',' '),'#b42318');
 add('p','This paired cohort has not been authenticated as development or independent validation evidence. Numerical failures are diagnostic; no automatic promotion.',head);
 const m=dev.metrics||{};
 const fmt=v=>v===null||v===undefined?'Not measured':String(v);
 const pct=v=>typeof v==='number'?(100*v).toFixed(2)+'%':'Not measured';
 const summary=block('Measured comparison','#1768a4');
 add('p',`True PRINT: ${fmt(m.true_print)} | False annotation: ${fmt(m.false_annotation)} | Challenger-only: ${fmt(data.challenger_only)} | Truth uncertain: ${fmt(data.challenger?.truth_uncertain)}`,summary);
 add('p',`False/true ratio: ${fmt(m.false_true_ratio)} (limit 0.10) | False preservation: ${pct(m.false_preservation_rate)} (limit 0.50%) | Utility before component penalty: ${fmt(data.challenger?.utility_without_component_penalty)}`,summary);
 for(const [state,label,colour] of [['FAIL','Failed gates','#b42318'],['PENDING','Evidence still required','#a66b00'],['PASS','Passed gates','#16803c']]){
 const list=gates.filter(g=>g.status===state);if(!list.length)continue;
 const section=block(`${label} (${list.length})`,colour);
 for(const g of list){const row=document.createElement('div');row.style.cssText='padding:9px 0;border-top:1px solid #e5eaf1';
 add('strong',`${g.id} · ${g.name}`,row);
 const keys=state==='FAIL'?g.failed_checks:state==='PENDING'?g.missing_checks:Object.keys(g.checks||{});
 add('div',state==='FAIL'?'Failed checks: '+keys.join(', ').replaceAll('_',' '):state==='PENDING'?'Missing evidence: '+keys.join(', ').replaceAll('_',' '):'All reported checks satisfied',row);
 section.append(row);
 }}
 const ind=block('Independent validation: NOT EVALUATED','#64748b');
 add('p','No locked independent-validation evidence has been supplied. I1–I12 are not a second assessment of this same cohort.',ind);
 if(pg.limitations?.length){const d=document.createElement('details');const t=document.createElement('summary');t.textContent='Outstanding evidence and limitations';d.append(t);const ul=document.createElement('ul');for(const x of pg.limitations)add('li',x,ul);d.append(ul);target.append(d)}
}
download.addEventListener('click',()=>{if(!decision)return;const u=URL.createObjectURL(new Blob([JSON.stringify(decision,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=u;a.download='pprint_promotion_decision_'+decision.run_id+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)});btn.addEventListener('click',async()=>{if(busy)return;const id=get('v82f-run').value.trim();if(!/^[a-f0-9]{64}$/.test(id)){status.textContent='Invalid run ID';return}busy=true;btn.disabled=true;download.disabled=true;decision=null;panel.hidden=false;get('v82f-report').textContent='';get('v82f-gates').replaceChildren();const started=Date.now();try{const start=await fetch('/pprint-assessment/jobs/'+id,{method:'POST',cache:'no-store'});if(!start.ok)throw Error('Start HTTP '+start.status+': '+(await start.text()).slice(0,300));const job=await start.json();while(true){const response=await fetch('/pprint-assessment/jobs/status/'+job.job_id,{cache:'no-store'});if(!response.ok)throw Error('Status HTTP '+response.status);const j=await response.json();phase.textContent=j.stage;status.textContent=j.state;elapsed.textContent='Elapsed: '+Math.floor((Date.now()-started)/1000)+'s';const total=j.total_pages,done=j.completed_pages;activity.textContent=total!==null&&total!==undefined?'Pages scored: '+done+' / '+total+(j.current_page?' | Last completed: '+j.current_page:''):'Backend stage: '+j.stage;bar.style.width=total>0?Math.min(100,100*done/total)+'%':'0%';if(j.state==='SUCCEEDED'){showResult(j.result,id);break}if(j.state==='FAILED')throw Error(j.error||'Assessment failed');await new Promise(resolve=>setTimeout(resolve,1200))}}catch(e){status.textContent='Assessment failed: '+e.message}finally{busy=false;btn.disabled=false;panel.hidden=true}})})();