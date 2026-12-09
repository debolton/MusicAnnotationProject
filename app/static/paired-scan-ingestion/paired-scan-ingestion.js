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
    await loadEditor(record);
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
    const canvas = $('psi-editor'), ctx = canvas.getContext('2d', {willReadFrequently:true});
    let active = false, history = [], dirty = false;
    function renderEditor() {
      const e = state.editor; if (!e) return;
      canvas.width = e.width; canvas.height = e.height;
      canvas.style.width = `${e.width * Number($('psi-zoom').value)}px`;
      canvas.style.height = `${e.height * Number($('psi-zoom').value)}px`;
      ctx.putImageData(e.returned, 0, 0);
      const overlay = ctx.getImageData(0,0,e.width,e.height);
      const alpha = Number($('psi-opacity').value)/100;
      for(let i=0;i<e.mask.length;i++) if(e.mask[i]) {
        const k=i*4; overlay.data[k]=Math.round(overlay.data[k]*(1-alpha)+230*alpha);
        overlay.data[k+1]=Math.round(overlay.data[k+1]*(1-alpha)+30*alpha);
        overlay.data[k+2]=Math.round(overlay.data[k+2]*(1-alpha)+50*alpha);
      }
      ctx.putImageData(overlay,0,0);
      $('psi-editor-status').textContent = `${e.width} x ${e.height} | ${dirty?'Unsaved changes':'Saved or loaded draft'}`;
    }
    async function imageData(kind) {
      const img = new Image(); img.src=url(state.page,kind);
      await img.decode(); const c=document.createElement('canvas');c.width=img.naturalWidth;c.height=img.naturalHeight;
      const x=c.getContext('2d',{willReadFrequently:true});x.drawImage(img,0,0);
      return {width:c.width,height:c.height,data:x.getImageData(0,0,c.width,c.height)};
    }
    async function loadEditor(record) {
      const page=state.page;
      const returned=await imageData('returned');
      let maskImage;
      try { maskImage=await imageData(record.mask_revision ? 'reviewed' : 'candidate'); }
      catch(e) { throw new Error('Unable to load mask: '+e.message); }
      if(page!==state.page) return;
      if(returned.width!==maskImage.width||returned.height!==maskImage.height) throw new Error('Mask shape differs from returned page');
      const pixels=new Uint8Array(returned.width*returned.height);
      for(let i=0;i<pixels.length;i++) pixels[i]=maskImage.data.data[i*4]>127?1:0;
      state.editor={width:returned.width,height:returned.height,returned:returned.data,mask:pixels};
      history=[];dirty=false;renderEditor();
    }
    function point(event) {
      const rect=canvas.getBoundingClientRect(),e=state.editor;
      return [Math.max(0,Math.min(e.width-1,Math.floor((event.clientX-rect.left)*e.width/rect.width))),
              Math.max(0,Math.min(e.height-1,Math.floor((event.clientY-rect.top)*e.height/rect.height)))];
    }
    function stroke(event) {
      const e=state.editor;if(!e)return;
      const [x,y]=point(event),radius=Math.max(1,Math.min(80,Number($('psi-brush').value)||5));
      const value=$('psi-tool').value==='paint'?1:0;
      for(let yy=Math.max(0,y-radius);yy<=Math.min(e.height-1,y+radius);yy++)
        for(let xx=Math.max(0,x-radius);xx<=Math.min(e.width-1,x+radius);xx++)
          if((xx-x)**2+(yy-y)**2<=radius**2)e.mask[yy*e.width+xx]=value;
      dirty=true;renderEditor();
    }
    canvas.addEventListener('pointerdown',e=>{if(!state.editor)return;history.push(state.editor.mask.slice());if(history.length>20)history.shift();active=true;canvas.setPointerCapture(e.pointerId);stroke(e);});
    canvas.addEventListener('pointermove',e=>{if(active)stroke(e);});
    for(const name of ['pointerup','pointercancel'])canvas.addEventListener(name,()=>active=false);
    for(const name of ['psi-zoom','psi-opacity'])$(name).addEventListener('input',renderEditor);
    $('psi-undo').addEventListener('click',()=>{if(!history.length)return;state.editor.mask=history.pop();dirty=true;renderEditor();});
    $('psi-reset').addEventListener('click',e=>busy(e.target,async()=>{const p=state.batch.pages.find(x=>x.page===state.page);await loadEditor(p);}));
    async function saveEditor() {
      if(!state.editor)throw new Error('Open a page first');
      const e=state.editor,c=document.createElement('canvas');c.width=e.width;c.height=e.height;
      const x=c.getContext('2d'),out=x.createImageData(e.width,e.height);
      for(let i=0;i<e.mask.length;i++){const v=e.mask[i]?255:0,k=i*4;out.data[k]=v;out.data[k+1]=v;out.data[k+2]=v;out.data[k+3]=255;}
      x.putImageData(out,0,0);
      const blob=await new Promise(resolve=>c.toBlob(resolve,'image/png'));
      if(!blob)throw new Error('Could not encode mask');
      const form=new FormData();form.append('mask',blob,'reviewed-mask.png');
      await api(`/batches/${state.batch.batch_id}/pages/${encodeURIComponent(state.page)}/mask`,{method:'PUT',body:form});
      dirty=false;renderEditor();await loadBatch();message('Mask draft saved. Page approval is separate.');
    }
    $('psi-save').addEventListener('click',e=>busy(e.target,saveEditor));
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
