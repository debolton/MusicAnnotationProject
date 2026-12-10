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
    $('psi-summary').textContent = `${b.name} · ${b.source_group} · ${b.pages.length} page(s) · ${b.state} · ${b.pages.filter(p => p.status === 'REVIEWED').length} reviewed`;
    $('psi-rows').replaceChildren();
    for (const p of b.pages) {
      const row = document.createElement('tr');
      const cell = (value) => { const td = document.createElement('td'); td.textContent = value; row.append(td); return td; };
      cell(p.page);
      const reg = document.createElement('td'); reg.append(badge(p.registration_review?.accepted ? 'ACCEPTED' : (p.registration?.automatic_gate || 'NOT RUN'), p.registration_review?.accepted ? 'ok' : 'warn'));
      if (p.registration?.inlier_percentage != null) reg.append(` · ${p.registration.inlier_percentage}% inliers`);
      row.append(reg);
      const status = document.createElement('td'); status.append(badge(p.status, p.status === 'REVIEWED' ? 'ok' : p.status.includes('FAILED') ? 'fail' : 'warn')); row.append(status);
      const action = document.createElement('td'); const button = document.createElement('button'); button.textContent = 'Inspect'; button.disabled = !['REVIEWED', 'NEEDS_REVIEW', 'REGISTRATION_REVIEW'].includes(p.status);
      button.addEventListener('click', () => inspect(p.page).catch(e => message(e.message, true))); action.append(button); row.append(action);
      $('psi-rows').append(row);
    }
    $('psi-prepare').disabled = b.state !== 'DRAFT' || !b.pages.every(p => p.status === 'REVIEWED');
    $('psi-publish').disabled = b.state !== 'PREPARED';
    $('psi-lock').textContent = b.lock_id ? `Prepared evidence lock: ${b.lock_id}` : 'No evidence lock prepared.';
  }
  async function inspect(page) {
    state.page = page; $('psi-review').hidden = false; $('psi-current-page').textContent = `· ${page}`;
    for (const kind of ['clean', 'returned', 'overlay', 'candidate']) $('psi-image-' + kind).src = url(page, kind);
    $('psi-mask').value = ''; $('psi-notes').value = '';
    const record = state.batch.pages.find(p => p.page === page);
    $('psi-registration-status').textContent = record.registration_review?.accepted ? 'Alignment accepted' : 'Alignment requires explicit acceptance';
    if (!$('psi-qa').hidden) { $('psi-qa').hidden=true; qa=null; dirty=false; }
    $('psi-review').scrollIntoView({behavior: 'smooth', block: 'start'});
  }
  async function review(approved) {
    if (!state.page) throw new Error('Select a page first');
    if (approved && dirty) throw new Error('Save your mask edits before approval');
    const notes = $('psi-notes').value.trim();
    if (notes.length < 5) throw new Error('Add meaningful review notes (at least 5 characters)');
    await api(`/batches/${state.batch.batch_id}/pages/${encodeURIComponent(state.page)}/review`, json('POST', {approved, notes}));
    message(`${state.page}: ${approved ? 'approved' : 'returned for correction'}`); await loadBatch();
  }
    let dirty = false;
    const qaCanvas=$('psi-qa-canvas'), qaCtx=qaCanvas.getContext('2d');
    let qa=null, qaUndo=[], qaRedo=[], qaDrawing=false, qaLast=null;
    const qaStatus=t=>{$('psi-qa-state').textContent=t;};
    function qaSnapshot(){if(!qa)return;qaUndo.push(qa.mask.slice());if(qaUndo.length>30)qaUndo.shift();qaRedo=[];}
    function qaTile(){const size=Number($('psi-qa-tile').value),cols=Math.ceil(qa.w/size),rows=Math.ceil(qa.h/size);qa.index=Math.min(Math.max(qa.index,0),cols*rows-1);return {size,cols,rows,x:(qa.index%cols)*size,y:Math.floor(qa.index/cols)*size};}
    function qaRender(){if(!qa)return;const t=qaTile(),w=Math.min(t.size,qa.w-t.x),h=Math.min(t.size,qa.h-t.y),scale=Number($('psi-qa-zoom').value),alpha=Number($('psi-qa-alpha').value)/100;
      qaCanvas.width=w;qaCanvas.height=h;qaCanvas.style.width=`${w*scale}px`;qaCanvas.style.height=`${h*scale}px`;
      qaCtx.drawImage(qa.image,t.x,t.y,w,h,0,0,w,h);const frame=qaCtx.getImageData(0,0,w,h);
      for(let y=0;y<h;y++)for(let x=0;x<w;x++){const i=(t.y+y)*qa.w+t.x+x;if(!qa.mask[i])continue;const k=(y*w+x)*4;frame.data[k]=Math.round(frame.data[k]*(1-alpha)+235*alpha);frame.data[k+1]=Math.round(frame.data[k+1]*(1-alpha)+42*alpha);frame.data[k+2]=Math.round(frame.data[k+2]*(1-alpha)+55*alpha);}
      qaCtx.putImageData(frame,0,0);$('psi-qa-position').textContent=`Tile ${qa.index+1} of ${t.cols*t.rows}`;$('psi-qa-details').textContent=`${qa.w} x ${qa.h} pixels | ${dirty?'Unsaved changes':'Saved mask loaded'}`;
    }
    async function qaImage(kind){const img=new Image();img.src=url(state.page,kind);await img.decode();return img;}
    async function qaOpen(){if(!state.page)throw Error('Select a page');const r=state.batch.pages.find(x=>x.page===state.page);if(!r.registration_review?.accepted)throw Error('Accept registration before editing the mask');
      const image=await qaImage('returned');let maskImg;try{maskImg=await qaImage('reviewed');}catch(_){maskImg=await qaImage('candidate');}
      const c=document.createElement('canvas');c.width=image.naturalWidth;c.height=image.naturalHeight;const cx=c.getContext('2d',{willReadFrequently:true});cx.drawImage(maskImg,0,0,c.width,c.height);const data=cx.getImageData(0,0,c.width,c.height).data,mask=new Uint8Array(c.width*c.height);
      for(let i=0;i<mask.length;i++)mask[i]=data[i*4]>127?255:0;
      qa={image,mask,w:c.width,h:c.height,index:0};qaUndo=[];qaRedo=[];dirty=false;$('psi-qa-page').textContent=state.page;$('psi-qa').hidden=false;qaStatus('Ready');qaRender();
    }
    function qaPoint(e){const rect=qaCanvas.getBoundingClientRect(),t=qaTile();return {x:Math.floor((e.clientX-rect.left)*qaCanvas.width/rect.width)+t.x,y:Math.floor((e.clientY-rect.top)*qaCanvas.height/rect.height)+t.y};}
    function qaStroke(a,b){if(!qa)return;const radius=Number($('psi-qa-brush').value),paint=$('psi-qa-tool').value==='paint'?255:0,dx=b.x-a.x,dy=b.y-a.y,steps=Math.max(1,Math.ceil(Math.hypot(dx,dy)));
      for(let s=0;s<=steps;s++){const x=Math.round(a.x+dx*s/steps),y=Math.round(a.y+dy*s/steps);for(let yy=Math.max(0,y-radius);yy<=Math.min(qa.h-1,y+radius);yy++)for(let xx=Math.max(0,x-radius);xx<=Math.min(qa.w-1,x+radius);xx++)if((xx-x)**2+(yy-y)**2<=radius**2)qa.mask[yy*qa.w+xx]=paint;}
      dirty=true;qaRender();qaStatus('Unsaved edits');
    }
    qaCanvas.addEventListener('pointerdown',e=>{if(!qa||$('psi-qa-tool').value==='pan')return;qaSnapshot();qaDrawing=true;qaLast=qaPoint(e);qaCanvas.setPointerCapture(e.pointerId);qaStroke(qaLast,qaLast);});
    qaCanvas.addEventListener('pointermove',e=>{if(!qaDrawing)return;const next=qaPoint(e);qaStroke(qaLast,next);qaLast=next;});
    for(const ev of ['pointerup','pointercancel'])qaCanvas.addEventListener(ev,()=>{qaDrawing=false;qaLast=null;});
    $('psi-open-qa').addEventListener('click',e=>busy(e.target,qaOpen));
    $('psi-qa-close').addEventListener('click',()=>{if(dirty&&!confirm('Discard unsaved edits?'))return;$('psi-qa').hidden=true;qa=null;dirty=false;});
    $('psi-qa-prev').addEventListener('click',()=>{if(qa){qa.index--;qaRender();}});$('psi-qa-next').addEventListener('click',()=>{if(qa){qa.index++;qaRender();}});
    for(const id of ['psi-qa-alpha','psi-qa-zoom','psi-qa-tile'])$(id).addEventListener('change',qaRender);
    $('psi-qa-undo').addEventListener('click',()=>{if(qa&&qaUndo.length){qaRedo.push(qa.mask.slice());qa.mask=qaUndo.pop();dirty=true;qaRender();}});
    $('psi-qa-redo').addEventListener('click',()=>{if(qa&&qaRedo.length){qaUndo.push(qa.mask.slice());qa.mask=qaRedo.pop();dirty=true;qaRender();}});
    $('psi-qa-reset').addEventListener('click',e=>busy(e.target,qaOpen));
    document.addEventListener('keydown',e=>{if($('psi-qa').hidden||!e.ctrlKey)return;if(e.key.toLowerCase()==='z'){e.preventDefault();$('psi-qa-undo').click();}if(e.key.toLowerCase()==='y'){e.preventDefault();$('psi-qa-redo').click();}});
    async function qaSave(){if(!qa)throw Error('Open mask QA first');const c=document.createElement('canvas');c.width=qa.w;c.height=qa.h;const cx=c.getContext('2d'),pixels=cx.createImageData(qa.w,qa.h);for(let i=0;i<qa.mask.length;i++){const k=i*4;pixels.data[k]=pixels.data[k+1]=pixels.data[k+2]=qa.mask[i];pixels.data[k+3]=255;}cx.putImageData(pixels,0,0);
      const blob=await new Promise(resolve=>c.toBlob(resolve,'image/png'));if(!blob)throw Error('PNG encoding failed');const form=new FormData();form.append('mask',blob,'reviewed-mask.png');
      await api(`/batches/${state.batch.batch_id}/pages/${encodeURIComponent(state.page)}/mask`,{method:'PUT',body:form});dirty=false;qaUndo=[];qaRedo=[];qaStatus('Saved to batch manifest');qaRender();await loadBatch();
    }
    $('psi-qa-save').addEventListener('click',e=>busy(e.target,qaSave));
    async function registrationDecision(accepted) {
      const notes=$('psi-registration-notes').value.trim();if(notes.length<5)throw new Error('Registration notes require at least 5 characters');
      await api(`/batches/${state.batch.batch_id}/pages/${encodeURIComponent(state.page)}/registration-review`,json('POST',{accepted,notes}));
      await loadBatch();$('psi-registration-status').textContent=accepted?'Alignment accepted':'Alignment rejected';
      message(accepted?'Registration accepted. Edit and save the mask.':'Registration rejected; page cannot be approved.');
    }
    $('psi-registration-accept').addEventListener('click',e=>busy(e.target,()=>registrationDecision(true)));
    $('psi-registration-reject').addEventListener('click',e=>busy(e.target,()=>registrationDecision(false)));
    $('psi-clean').addEventListener('change', e => $('psi-clean-count').textContent = `${e.target.files.length} clean file(s)`);
  $('psi-returned').addEventListener('change', e => $('psi-returned-count').textContent = `${e.target.files.length} returned file(s)`);
  $('psi-upload').addEventListener('submit', e => { e.preventDefault(); busy(e.submitter, async () => {
    const data = new FormData(e.target); const result = await api('/batches', {method: 'POST', body: data});
    message(`Batch created: ${result.pages} matched pages. Next: align.`); await listBatches(result.batch_id);
  }); });
  $('psi-refresh').addEventListener('click', e => busy(e.target, () => listBatches()));
  $('psi-batches').addEventListener('change', () => loadBatch().catch(e => message(e.message, true)));
  $('psi-align').addEventListener('click', e => busy(e.target, async () => {
    if (!state.batch) throw new Error('Select a batch');
    await api(`/batches/${state.batch.batch_id}/align`, {method: 'POST'}); await loadBatch(); message('Alignment finished. Inspect every page and upload reviewed masks.');
  }));
  $('psi-mask-upload').addEventListener('click', e => busy(e.target, async () => {
    if (!state.page) throw new Error('Select a page');
    const file = $('psi-mask').files[0]; if (!file) throw new Error('Choose a reviewed mask file');
    const body = new FormData(); body.append('mask', file);
    await api(`/batches/${state.batch.batch_id}/pages/${encodeURIComponent(state.page)}/mask`, {method: 'PUT', body});
    message(`Reviewed mask uploaded for ${state.page}. Approval remains separate.`); await loadBatch();
  }));
  $('psi-approve').addEventListener('click', e => busy(e.target, () => review(true)));
  $('psi-reject').addEventListener('click', e => busy(e.target, () => review(false)));
  $('psi-prepare').addEventListener('click', e => busy(e.target, async () => {
    const b = state.batch; if (!b) throw new Error('Select a batch');
    const result = await api(`/batches/${b.batch_id}/prepare`, json('POST', {expected_pages: b.pages.map(p => p.page)}));
    await loadBatch(); message(`Prepared ${result.pages} pages. Review the lock before publishing.`);
  }));
  $('psi-publish').addEventListener('click', e => busy(e.target, async () => {
    const b = state.batch; if (!b?.lock_id) throw new Error('Prepare first');
    if (!window.confirm('Publish this immutable paired evidence record? This does NOT release training data or change any model.')) return;
    const result = await api(`/batches/${b.batch_id}/publish`, json('POST', {lock_id: b.lock_id}));
    await loadBatch(); message(`Published ${result.pages} reviewed paired evidence pages. Dataset-builder audit still required.`);
  }));
  listBatches().catch(e => message(e.message, true));
})();
