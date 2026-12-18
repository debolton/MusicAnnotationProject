(() => {
'use strict';
const $ = id => document.getElementById(id);
const api='/api/paired-scan-ingestion';
let proposal=null, ecc=null, refining=false, busy=false, serial=0, timer=null, zoom=1, loaded=false, drag=null;
const batch=()=> $('psi-batches').value, page=()=> $('mart-rescue-page').value;
const url=(b,p,s)=>`${api}/batches/${encodeURIComponent(b)}/pages/${encodeURIComponent(p)}/${s}`;
const status=s=>{$('mart-refine-note').textContent=s;};
const report=x=>{$('mart-rescue-diagnostics').textContent=typeof x==='string'?x:JSON.stringify(x,null,2);};
async function json(u,opt={}){const r=await fetch(u,{cache:'no-store',...opt});if(!r.ok)throw Error(await r.text());return r.json();}
async function img(u){return new Promise((ok,no)=>{const i=new Image();i.onload=()=>ok(i);i.onerror=()=>no(Error('Cannot load preview'));i.src=u;});}
function resetInputs(){for(const id of ['mart-dx','mart-dy','mart-rot'])$(id).value='0';$('mart-scale').value='1';}
function buttons(){const pending=busy||!!timer;for(const id of ['mart-dx','mart-dy','mart-rot','mart-scale'])$(id).disabled=!refining && $('mart-rescue-method').value!=='manual';
 $('mart-propose').disabled=pending||refining||!loaded;
 $('mart-refine').disabled=pending||!ecc||refining;
 $('mart-save-refine').disabled=pending||!refining;
 $('mart-accept').disabled=pending||!proposal;
 $('mart-reject').disabled=pending||!proposal;
}
function invalidate(){serial++;clearTimeout(timer);timer=null;proposal=null;busy=false;buttons();}
function setZoom(z){zoom=Math.min(8,Math.max(.05,z));const c=$('mart-clean');if(!c.naturalWidth)return;
 const w=c.naturalWidth*zoom,h=c.naturalHeight*zoom;
 for(const i of [$('mart-clean'),$('mart-aligned')]){i.style.width=w+'px';i.style.height=h+'px';i.style.transform='none';}
 $('mart-stage').style.width=w+'px';$('mart-stage').style.height=h+'px';$('mart-zoom-label').textContent=Math.round(zoom*100)+'%';}
function fit(){const c=$('mart-clean'),v=$('mart-viewport');if(c.naturalWidth)setZoom(Math.min((v.clientWidth-24)/c.naturalWidth,(v.clientHeight-24)/c.naturalHeight));}
function methodReset(){invalidate();ecc=null;refining=false;resetInputs();$('mart-rescue-method').value='affine';$('mart-alpha').value='50';$('mart-aligned').style.opacity='.5';buttons();}
async function sources(){methodReset();loaded=false;const n=++serial,b=batch(),p=page();if(!b||!p)return;
 try{status('Loading original scans...');const images=await Promise.all(['clean','returned'].map(k=>img(url(b,p,'rescue/source/'+k))));if(n!==serial)return;
 $('mart-clean').src=images[0].src;$('mart-aligned').src=images[1].src;$('mart-clean').hidden=false;$('mart-aligned').hidden=false;loaded=true;fit();status('Original scans loaded. Run ECC affine to begin.');buttons();}catch(e){if(n===serial)report(e.message);}}
async function refresh(preferred) {
  invalidate();

  const b = batch();

  // The standalone button is redundant.
  // Rescue is launched from the individual page row.
  const openButton = $('mart-open-rescue');
  if (openButton) {
    openButton.hidden = true;
  }

  if (!b) {
    return;
  }

  try {
    const data = await json(
      `${api}/batches/${encodeURIComponent(b)}/rescue`
    );

    const sel = $('mart-rescue-page');
    const wanted = preferred || sel.value;

    sel.replaceChildren(
      ...data.pages.map(
        p => new Option(p.page, p.page)
      )
    );

    if (data.pages.some(p => p.page === wanted)) {
      sel.value = wanted;
    }

    if (data.pages.length) {
      await sources();
    }

  } catch (e) {
    report(e.message);
  }
}

async function proposalRequest(refine=false){const b=batch(),p=page(),n=++serial;
 if(!loaded||!b||!p)return;
 const body=refine?{method:'refine',base_proposal_id:ecc,dx:Number($('mart-dx').value),dy:Number($('mart-dy').value),rotation:Number($('mart-rot').value),scale:Number($('mart-scale').value)}:{method:$('mart-rescue-method').value,dx:0,dy:0,rotation:0,scale:1};
 if(![body.dx,body.dy,body.rotation,body.scale].every(Number.isFinite)||body.scale<=0){status('Invalid adjustment');return;}
 busy=true;proposal=null;buttons();status('Rendering exact OpenCV image...');
 try{const data=await json(url(b,p,'rescue/propose'),{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
 if(n!==serial||b!==batch()||p!==page())return;
 const image=await img(url(b,p,`rescue/${data.proposal_id}/preview`));if(n!==serial)return;
 $('mart-aligned').src=image.src;proposal=data.proposal_id;
 if(!refine&&body.method!=='manual'){ecc=data.proposal_id;refining=false;}else if(!refine){ecc=null;refining=true;}
 status(`OpenCV preview saved: ${data.proposal_id}. Overlap ${Math.round(100*data.overlap_fraction)}%. Review before accepting.`);report(data);setZoom(zoom);
 }catch(e){if(n===serial){status('Preview failed; acceptance blocked');report(e.message);}}
 finally{if(n===serial){busy=false;buttons();}}}
function schedule(){if(!refining)return;invalidate();status('Updating OpenCV preview...');timer=setTimeout(()=>{timer=null;buttons();proposalRequest(!!ecc);},350);buttons();}
function startRefine(){if(!ecc)return;invalidate();refining=true;resetInputs();buttons();status('Adjust values. The server will render the exact image after 350 ms.');}
async function decide(decision){if(!proposal||busy||timer)return;const id=proposal,b=batch(),p=page();busy=true;buttons();
 try{const result=await json(url(b,p,'rescue/decision'),{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({proposal_id:id,decision,notes:$('mart-notes').value})});report(result);
 if(decision==='ACCEPT'&&result.status==='NEEDS_REVIEW'){document.dispatchEvent(new CustomEvent('mart:rescue-accepted',{detail:{batch_id:b,page:p}}));$('psi-refresh')?.click();$('mart-rescue-dialog').close();await refresh();}
 else{invalidate();status('Decision recorded.');}}
 catch(e){report(e.message);}finally{busy=false;buttons();}}
function open(){const d=$('mart-rescue-dialog');if(!d.open)d.showModal();fit();}
window.addEventListener('DOMContentLoaded',()=>{
 const section=$('mart-rescue'),dialog=document.createElement('dialog');dialog.id='mart-rescue-dialog';dialog.setAttribute('aria-label','Registration rescue');
 const head=document.createElement('header');head.id='mart-modal-head';head.innerHTML='<strong>Registration rescue | OpenCV alignment</strong><button id="mart-close" type="button">Close</button>';
 dialog.append(head);section.hidden=false;dialog.append(section);document.body.append(dialog);
 $('mart-close').onclick=()=>dialog.close();const launch=$('mart-open-rescue');if(launch)launch.onclick=open;
 dialog.addEventListener('close',()=>{invalidate();refining=false;buttons();});
 $('psi-batches').addEventListener('change',()=>refresh());$('mart-rescue-page').addEventListener('change',sources);
 $('mart-rescue-method').addEventListener('change',()=>{invalidate();ecc=null;refining=false;resetInputs();buttons();status('Method changed. Unsaved adjustments discarded.');});
 $('mart-propose').onclick=()=>proposalRequest(false);$('mart-refine').onclick=startRefine;
 $('mart-save-refine').onclick=()=>{clearTimeout(timer);timer=null;proposalRequest(!!ecc);};
 for(const id of ['mart-dx','mart-dy','mart-rot','mart-scale'])$(id).addEventListener('input',schedule);
 $('mart-accept').onclick=()=>decide('ACCEPT');$('mart-reject').onclick=()=>decide('REJECT');
 $('mart-alpha').oninput=()=>{$('mart-aligned').style.opacity=Number($('mart-alpha').value)/100;};
 $('mart-fit').onclick=fit;$('mart-one').onclick=()=>setZoom(1);$('mart-minus').onclick=()=>setZoom(zoom/1.25);$('mart-plus').onclick=()=>setZoom(zoom*1.25);
 $('mart-full').onclick=()=>{$('mart-viewport').requestFullscreen();};
 const v=$('mart-viewport');v.addEventListener('wheel',e=>{if(!loaded)return;e.preventDefault();setZoom(zoom*(e.deltaY<0?1.15:1/1.15));},{passive:false});
 v.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY,l:v.scrollLeft,t:v.scrollTop};v.setPointerCapture(e.pointerId);});
 v.addEventListener('pointermove',e=>{if(drag){v.scrollLeft=drag.l+drag.x-e.clientX;v.scrollTop=drag.t+drag.y-e.clientY;}});
 for(const name of ['pointerup','pointercancel'])v.addEventListener(name,()=>drag=null);
 const onRescue=e=>{const selected=e.detail?.page;refresh(selected).then(()=>open()).catch(err=>report(err.message));};
 document.addEventListener('mart:rescue-page',onRescue);
 window.addEventListener('mart:rescue-page',onRescue);
 // Also handle row actions even when the main frontend does not emit a custom event.
 $('psi-rows').addEventListener('click',e=>{const button=e.target.closest('button');if(!button||!/rescue/i.test(button.textContent))return;
 const row=button.closest('tr');const name=row?.querySelector('td')?.textContent?.trim();if(!name)return;
 // Allow the main page handler to finish, then open the modal.
 setTimeout(()=>{refresh(name).then(open).catch(err=>report(err.message));},0);
 });
 buttons();refresh();
});
})();
