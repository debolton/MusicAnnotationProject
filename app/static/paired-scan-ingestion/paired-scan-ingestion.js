'use strict';
(() => {
  const BASE = '/api/paired-scan-ingestion';
  const $ = id => document.getElementById(id);
  const state = {batch: null, page: null, editor: null};
  const message = (text, error = false) => { $('psi-message').textContent = text; $('psi-message').classList.toggle('error', error); };
  const busy = async (button, task) => { button.disabled = true; try { await task(); } catch (e) { message(e.message, true); } finally { button.disabled = false; } };
  async function api(path, options = {}) {
    const response = await fetch(BASE + path, {credentials: 'same-origin', cache: 'no-store', ...options});
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail || data));
    return data;
  }
  const json = (method, body) => ({method, headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  const url = (page, kind) => `${BASE}/batches/${state.batch.batch_id}/pages/${encodeURIComponent(page)}/image/${kind}?v=${Date.now()}`;
  const badge = (text, klass) => { const span = document.createElement('span'); span.className = `psi-badge ${klass}`; span.textContent = text; return span; };
  async function listBatches(preferred) {
    const result = await api('/batches');
    const select = $('psi-batches'); const old = preferred || select.value;
    select.replaceChildren(new Option('Select batch', ''));
    for (const b of result.batches) select.add(new Option(`${b.name} (${b.pages} pages, ${b.state})`, b.batch_id));
    if (result.batches.some(b => b.batch_id === old)) select.value = old;
    if (select.value) await loadBatch();
  }
  async function loadBatch() {
    if (!$('psi-batches').value) { state.batch = null; $('psi-rows').replaceChildren(); return; }
    state.batch = await api(`/batches/${$('psi-batches').value}`);
    const b = state.batch;
    const resumeButton = $('psi-resume');
    if (resumeButton) resumeButton.hidden = !['PAUSED','CANCELLED','DRAFT','FAILED_WORKER'].includes(b.processing_state || 'DRAFT');
    $('psi-summary').textContent = `${b.name} · ${b.source_group} · ${b.processing_state || b.state} · ${b.pages.length} pages`;
      const stats = b.statistics || {}; $('psi-stats').textContent = ['total','registered','awaiting_review','rescue_required','failed_other','completed','remaining'].map(k => `${k.replaceAll('_',' ')}: ${stats[k] ?? 0}`).join(' · ');
      const rescue = $('psi-rescue-rows'); rescue.replaceChildren();
      for (const p of b.pages.filter(p => ['RESCUE_REQUIRED','REGISTRATION_FAILED'].includes(p.status))) {
        const row = document.createElement('tr');
        for (const value of [b.batch_id,p.page,p.failure?.reason || p.registration?.error || '',`${p.failure?.inliers ?? 'n/a'} / ${p.failure?.matches ?? 'n/a'}`,p.files?.clean?.sha256 || '',p.files?.returned?.sha256 || '',p.failure?.registration_config_sha256 || '',p.failure?.timestamp || '',p.status]) { const td=document.createElement('td'); td.textContent=value; row.append(td); } rescue.append(row);
      }
      $('psi-pause').disabled = b.processing_state !== 'RUNNING'; $('psi-cancel').disabled = !['RUNNING','PAUSED','QUEUED'].includes(b.processing_state);
    $('psi-rows').replaceChildren();
    for (const p of b.pages) {
      const row = document.createElement('tr');
      const cell = (value) => { const td = document.createElement('td'); td.textContent = value; row.append(td); return td; };
      cell(p.page);
      const reg = document.createElement('td'); reg.append(badge(['REGISTRATION_FAILED','RESCUE_REQUIRED'].includes(p.status) ? 'FAILED' : p.registration ? 'Processed' : 'Pending', ['REGISTRATION_FAILED','RESCUE_REQUIRED'].includes(p.status) ? 'fail' : p.registration?.automatic_gate === 'REVIEW' ? 'warn' : 'ok'));
      if (p.registration?.inlier_percentage != null) reg.append(` · ${p.registration.inlier_percentage}% inliers`);
      row.append(reg);
      const status = document.createElement('td'); status.append(badge(p.status, p.status === 'REVIEWED' ? 'ok' : p.status.includes('FAILED') ? 'fail' : 'warn')); row.append(status);
      const action = document.createElement('td'); const button = document.createElement('button'); button.textContent = 'Review'; button.disabled = !['REVIEWED', 'NEEDS_REVIEW', 'REGISTRATION_REVIEW', 'REGISTRATION_FAILED'].includes(p.status);
      button.addEventListener('click', () => inspect(p.page).catch(e => message(e.message, true))); action.append(button); row.append(action);
      $('psi-rows').append(row);
    }
    const finishButton = $('psi-finish');

    if (finishButton) {
      const allReviewed =
        b.pages.length > 0 &&
        b.pages.every(p => p.status === 'REVIEWED');

      finishButton.disabled =
        b.state !== 'DRAFT' || !allReviewed;
    }
  }
  async function inspect(page) {
    state.page = page; $('psi-review').hidden = false; $('psi-current-page').textContent = `· ${page}`;
    for (const kind of ['clean', 'returned', 'overlay', 'candidate']) $('psi-image-' + kind).src = url(page, kind);
    $('psi-notes').value = '';
    const record = state.batch.pages.find(p => p.page === page);
    $('psi-registration-status').textContent = record.status === 'REGISTRATION_FAILED' ? 'Alignment failed. Retry Alignment before review.' : record.registration?.automatic_gate === 'REVIEW' ? 'Alignment completed. Please check the comparison while reviewing the mask.' : 'Alignment completed.';
    $('psi-retry').hidden = record.status !== 'REGISTRATION_FAILED';
      if (!$('psi-qa').hidden) { $('psi-qa').hidden=true; qa=null; dirty=false; }
    $('psi-review').scrollIntoView({behavior: 'smooth', block: 'start'});
  }
  async function review(approved) {
    if (!state.page) throw new Error('Select a page first');
    if (approved && dirty) await qaSave();
    const notes = $('psi-notes').value.trim();
    const reviewNotes = notes.length >= 5 ? notes : 'Mask visually reviewed in paired-scan editor';
    await api(`/batches/${state.batch.batch_id}/pages/${encodeURIComponent(state.page)}/review`, json('POST', {approved, notes: reviewNotes}));
    message(`${state.page}: ${approved ? 'approved' : 'returned for correction'}`); await loadBatch();
  }
    // Whole-page QA editor. Mask coordinates always refer to source-image pixels.
    let dirty=false, qa=null, qaUndo=[], qaRedo=[], qaDrawing=false, qaLast=null, qaPanning=false, qaPanStart=null;
    const qaCanvas=$('psi-qa-canvas'), qaCtx=qaCanvas.getContext('2d',{willReadFrequently:true});
    const qaStage=qaCanvas.parentElement;
    qaStage.classList.add('psi-qa-whole-stage');
    const cursor=document.createElement('div');cursor.className='psi-qa-brush-cursor';cursor.hidden=true;
    qaStage.append(cursor);
    const qaStatus=text=>{$('psi-qa-state').textContent=text;};
    // Legacy tile controls remain in HTML but are removed from the visible workflow.
    for(const id of ['psi-qa-prev','psi-qa-next','psi-qa-tile','psi-qa-position']){
      const el=$(id);if(el){const wrapper=el.closest('label');(wrapper||el).hidden=true;}
    }
    const zoomControl=$('psi-qa-zoom');if(zoomControl){zoomControl.hidden=true;const label=zoomControl.closest('label');if(label)label.hidden=true;}
    const zoomTools=document.createElement('span');zoomTools.className='psi-qa-zoomtools';
    zoomTools.innerHTML='<button type="button" id="psi-qa-zoomout">−</button><span id="psi-qa-zoomread" aria-live="polite">Fit</span><button type="button" id="psi-qa-zoomin">+</button><button type="button" id="psi-qa-fit">Fit page</button>';
    const qaToolbar=$('psi-qa-tool')?.closest('.psi-qa-toolbar') || $('psi-qa-save')?.parentElement;
    if(qaToolbar)qaToolbar.append(zoomTools);else qaStage.parentElement.insertBefore(zoomTools,qaStage);
    function qaSnapshot(){if(!qa)return;qaUndo.push(qa.mask.slice());if(qaUndo.length>25)qaUndo.shift();qaRedo=[];}
    function qaFit(){if(!qa)return;const width=Math.max(100,qaStage.clientWidth-32),height=Math.max(100,qaStage.clientHeight-32);qaSetZoom(Math.min(width/qa.w,height/qa.h,1),null);qaStage.scrollTop=0;qaStage.scrollLeft=0;}
    function qaSetZoom(value,anchor){if(!qa)return;const old=qa.scale;const next=Math.max(.08,Math.min(8,value));
      let imageX=0,imageY=0;
      if(anchor){const rect=qaCanvas.getBoundingClientRect();imageX=(anchor.x-rect.left)/old;imageY=(anchor.y-rect.top)/old;}
      qa.scale=next;qaCanvas.style.width=`${qa.w*next}px`;qaCanvas.style.height=`${qa.h*next}px`;
      $('psi-qa-zoomread').textContent=`${Math.round(next*100)}%`;
      if(anchor){const rect=qaCanvas.getBoundingClientRect();qaStage.scrollLeft+=rect.left+imageX*next-anchor.x;qaStage.scrollTop+=rect.top+imageY*next-anchor.y;}
      qaCursorUpdate();
    }
    function qaRender(){if(!qa)return;
      qaCtx.clearRect(0,0,qa.w,qa.h);qaCtx.drawImage(qa.image,0,0);
      const pixels=qaCtx.getImageData(0,0,qa.w,qa.h),a=Number($('psi-qa-alpha').value)/100;
      for(let i=0;i<qa.mask.length;i++)if(qa.mask[i]){const k=i*4;pixels.data[k]=Math.round(pixels.data[k]*(1-a)+235*a);pixels.data[k+1]=Math.round(pixels.data[k+1]*(1-a)+42*a);pixels.data[k+2]=Math.round(pixels.data[k+2]*(1-a)+55*a);}
      qaCtx.putImageData(pixels,0,0);
      $('psi-qa-details').textContent=`${qa.w} × ${qa.h} original pixels · ${dirty?'Unsaved changes':'Saved mask loaded'}`;
    }
    async function qaImage(kind){const img=new Image();img.src=url(state.page,kind);await img.decode();return img;}
    async function qaOpen(){if(!state.page)throw Error('Select a page');const r=state.batch.pages.find(x=>x.page===state.page);
      if(!r||r.status==='REGISTRATION_FAILED'||!r.registration_review?.accepted)throw Error('Registration must succeed before editing the mask');
      const image=await qaImage('returned');let maskImg;try{maskImg=await qaImage('reviewed');}catch(_){maskImg=await qaImage('candidate');}
      if(maskImg.naturalWidth!==image.naturalWidth||maskImg.naturalHeight!==image.naturalHeight)throw Error('Mask and aligned page dimensions differ');
      const c=document.createElement('canvas');c.width=image.naturalWidth;c.height=image.naturalHeight;const cx=c.getContext('2d',{willReadFrequently:true});cx.drawImage(maskImg,0,0,c.width,c.height);
      const data=cx.getImageData(0,0,c.width,c.height).data,mask=new Uint8Array(c.width*c.height);
      for(let i=0;i<mask.length;i++)mask[i]=data[i*4]>127?255:0;
      qa={image,mask,w:c.width,h:c.height,scale:1};qaUndo=[];qaRedo=[];dirty=false;
      qaCanvas.width=qa.w;qaCanvas.height=qa.h;$('psi-qa-page').textContent=state.page;$('psi-qa').hidden=false;
      qaStatus('Ready');qaRender();requestAnimationFrame(qaFit);
    }
    function qaPoint(e){const rect=qaCanvas.getBoundingClientRect();return {x:(e.clientX-rect.left)/qa.scale,y:(e.clientY-rect.top)/qa.scale};}
    function qaBrushDiameter(){return Math.max(1,Number($('psi-qa-brush').value)||8);}
    function qaCursorUpdate(e){if(e)qaLastHover={x:e.clientX,y:e.clientY};if(!qa||!qaLastHover||$('psi-qa-tool').value==='pan'){cursor.hidden=true;return;}
      const rect=qaCanvas.getBoundingClientRect(),x=qaLastHover.x,y=qaLastHover.y;
      if(x<rect.left||x>rect.right||y<rect.top||y>rect.bottom){cursor.hidden=true;return;}
      const d=qaBrushDiameter()*qa.scale;cursor.hidden=false;cursor.classList.toggle('erase',$('psi-qa-tool').value==='erase');
      cursor.style.width=`${d}px`;cursor.style.height=`${d}px`;
      cursor.style.left=`${x}px`;cursor.style.top=`${y}px`;
    }
    let qaLastHover=null;
    let qaRenderPending=false;function qaScheduleRender(){if(qaRenderPending)return;qaRenderPending=true;requestAnimationFrame(()=>{qaRenderPending=false;if(qa)qaRender();});}
    function qaStroke(a,b){if(!qa)return;const radius=qaBrushDiameter()/2,paint=$('psi-qa-tool').value==='erase'?0:255;
      const dx=b.x-a.x,dy=b.y-a.y,steps=Math.max(1,Math.ceil(Math.hypot(dx,dy)/(Math.max(1,radius/2))));
      for(let s=0;s<=steps;s++){const x=a.x+dx*s/steps,y=a.y+dy*s/steps;
        for(let yy=Math.max(0,Math.floor(y-radius));yy<=Math.min(qa.h-1,Math.ceil(y+radius));yy++)
          for(let xx=Math.max(0,Math.floor(x-radius));xx<=Math.min(qa.w-1,Math.ceil(x+radius));xx++)
            if((xx+.5-x)**2+(yy+.5-y)**2<=radius**2)qa.mask[yy*qa.w+xx]=paint;
      }
      dirty=true;qaScheduleRender();qaStatus('Unsaved edits');
    }
    qaCanvas.addEventListener('auxclick',e=>{if(e.button===1)e.preventDefault();});
    qaCanvas.addEventListener('pointerdown',e=>{if(!qa)return;qaCanvas.setPointerCapture(e.pointerId);
      if($('psi-qa-tool').value==='pan'||e.button===1){qaPanning=true;qaPanStart={x:e.clientX,y:e.clientY,left:qaStage.scrollLeft,top:qaStage.scrollTop};e.preventDefault();return;}
      if(e.button!==0)return;qaSnapshot();qaDrawing=true;qaLast=qaPoint(e);qaStroke(qaLast,qaLast);e.preventDefault();});
    qaCanvas.addEventListener('pointermove',e=>{qaCursorUpdate(e);if(qaPanning&&qaPanStart){qaStage.scrollLeft=qaPanStart.left+qaPanStart.x-e.clientX;qaStage.scrollTop=qaPanStart.top+qaPanStart.y-e.clientY;return;}
      if(!qaDrawing)return;const next=qaPoint(e);qaStroke(qaLast,next);qaLast=next;});
    for(const ev of ['pointerup','pointercancel','lostpointercapture'])qaCanvas.addEventListener(ev,()=>{qaDrawing=false;qaPanning=false;qaLast=null;qaPanStart=null;});
    qaCanvas.addEventListener('pointerleave',()=>{cursor.hidden=true;});
    qaCanvas.addEventListener('wheel',e=>{if(!qa)return;e.preventDefault();qaSetZoom(qa.scale*(e.deltaY<0?1.15:1/1.15),{x:e.clientX,y:e.clientY});},{passive:false});
    $('psi-qa-zoomin').addEventListener('click',()=>qaSetZoom(qa.scale*1.25,null));
    $('psi-qa-zoomout').addEventListener('click',()=>qaSetZoom(qa.scale/1.25,null));
    $('psi-qa-fit').addEventListener('click',qaFit);
    $('psi-qa-brush').addEventListener('input',()=>qaCursorUpdate());
    $('psi-qa-tool').addEventListener('change',()=>{qaCanvas.style.cursor=$('psi-qa-tool').value==='pan'?'grab':'none';qaCursorUpdate();});
    $('psi-qa-alpha').addEventListener('input',qaRender);
    $('psi-open-qa').addEventListener('click',e=>busy(e.target,qaOpen));
    $('psi-qa-close').addEventListener('click',()=>{if(dirty&&!confirm('Discard unsaved edits?'))return;$('psi-qa').hidden=true;qa=null;dirty=false;cursor.hidden=true;});
    $('psi-qa-undo').addEventListener('click',()=>{if(qa&&qaUndo.length){qaRedo.push(qa.mask.slice());qa.mask=qaUndo.pop();dirty=true;qaRender();}});
    $('psi-qa-redo').addEventListener('click',()=>{if(qa&&qaRedo.length){qaUndo.push(qa.mask.slice());qa.mask=qaRedo.pop();dirty=true;qaRender();}});
    $('psi-qa-reset').addEventListener('click',e=>busy(e.target,qaOpen));
    document.addEventListener('keydown',e=>{if($('psi-qa').hidden||!e.ctrlKey)return;if(e.key.toLowerCase()==='z'){e.preventDefault();$('psi-qa-undo').click();}if(e.key.toLowerCase()==='y'){e.preventDefault();$('psi-qa-redo').click();}});
    async function qaSave(){if(!qa)throw Error('Open mask editor first');const c=document.createElement('canvas');c.width=qa.w;c.height=qa.h;
      const cx=c.getContext('2d'),pixels=cx.createImageData(qa.w,qa.h);for(let i=0;i<qa.mask.length;i++){const k=i*4;pixels.data[k]=pixels.data[k+1]=pixels.data[k+2]=qa.mask[i];pixels.data[k+3]=255;}cx.putImageData(pixels,0,0);
      const blob=await new Promise(resolve=>c.toBlob(resolve,'image/png'));if(!blob)throw Error('PNG encoding failed');const form=new FormData();form.append('mask',blob,'reviewed-mask.png');
      await api(`/batches/${state.batch.batch_id}/pages/${encodeURIComponent(state.page)}/mask`,{method:'PUT',body:form});dirty=false;qaUndo=[];qaRedo=[];qaStatus('Saved to batch manifest');qaRender();await loadBatch();
    }
    $('psi-qa-save').addEventListener('click',e=>busy(e.target,qaSave));
$('psi-clean').addEventListener('change', e => $('psi-clean-count').textContent = `${e.target.files.length} clean file(s)`);
  $('psi-returned').addEventListener('change', e => $('psi-returned-count').textContent = `${e.target.files.length} returned file(s)`);
  $('psi-upload').addEventListener('submit', e => { e.preventDefault(); busy(e.submitter, async () => {
    const data = new FormData(e.target); const result = await api('/batches/process', {method: 'POST', body: data});
    message(`Batch queued: ${result.batch_id}. Processing continues in the background.`); await listBatches(result.batch_id);
  }); });
  $('psi-resume').addEventListener('click', e => busy(e.target, async () => {
    if (!state.batch) throw Error('Select a batch');
    const result = await api(`/batches/${state.batch.batch_id}/resume`, {method: 'POST'});
      await loadBatch(); message(`Processing ${result.processing_state}`);
  }));
  for (const [id,action] of [['psi-pause','pause'],['psi-cancel','cancel']]) $(id).addEventListener('click', e => busy(e.target, async () => { if (!state.batch) return; await api(`/batches/${state.batch.batch_id}/${action}`,{method:'POST'}); await loadBatch(); }));
  setInterval(() => { if (state.batch && !document.hidden && !dirty) loadBatch().catch(e => message(e.message,true)); }, 3000);
  $('psi-refresh').addEventListener('click', e => busy(e.target, () => listBatches()));
  $('psi-batches').addEventListener('change', () => loadBatch().catch(e => message(e.message, true)));
  $('psi-approve').addEventListener('click', e => busy(e.target, () => review(true)));
  $('psi-finish').addEventListener('click', e =>
    busy(e.target, async () => {

      if (!state.batch) {
        throw new Error('Select a batch first');
      }

      const batch = state.batch;

      if (
        batch.pages.length === 0 ||
        !batch.pages.every(p => p.status === 'REVIEWED')
      ) {
        throw new Error(
          'All pages must be reviewed before finishing.'
        );
      }

      if (!confirm(
        'Finish this batch and publish the reviewed evidence?'
      )) {
        return;
      }

      const result = await api(
        `/batches/${batch.batch_id}/finish`,
        {method: 'POST'}
      );

      if (result.state !== 'PUBLISHED') {
        throw new Error(
          'The backend did not confirm publication.'
        );
      }

      message(
        `Batch published successfully: ${result.pages} pages.`
      );

      await listBatches(batch.batch_id);

    })
  );  
  listBatches().catch(e => message(e.message, true));
})();
