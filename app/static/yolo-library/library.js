const api = '/api/training-library';
let state = { revision: null, items: [], returned: 0, totals: {} };
let active = null;
const staged = new Map();
const correctedMasks = new Map();
const cardNodes = new Map();
window.correctedMasks = correctedMasks;
const $ = (id) => document.getElementById(id);

async function read(response) {
  const data = await response.json().catch(() => ({ detail: 'Invalid server response' }));
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail));
  return data;
}
function esc(value) { return String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
function fileUrl(path) { return path ? `${api}/file?path=${encodeURIComponent(path)}` : ''; }
function overlayUrl(item) { return item.has_overlay ? `${api}/items/${encodeURIComponent(item.id)}/annotated-preview?alpha=.48` : fileUrl(item.image_path); }
function maskUrl(item) { return `${api}/items/${encodeURIComponent(item.id)}/mask-preview`; }
function msg(text) { if ($('library-status')) $('library-status').textContent = text; }
function newRequestId() { return globalThis.crypto?.randomUUID ? crypto.randomUUID() : `review-${Date.now()}-${Math.random().toString(16).slice(2)}`; }

async function load() {
  const limit = $('library-limit')?.value || '50';
  const status = $('library-filter')?.value || 'all';
  const q = $('library-search')?.value?.trim() || '';
  msg(`Loading first ${limit} matching items from HF…`);
  try {
    state = await read(await fetch(`${api}/items?limit=${encodeURIComponent(limit)}&status=${encodeURIComponent(status)}&q=${encodeURIComponent(q)}`, {cache:'no-store'}));
    staged.clear(); correctedMasks.clear(); renderGrid(); updateSummary();
    msg(`Loaded ${state.returned ?? state.items.length} item(s) from ${state.totals?.all ?? state.total_items ?? 'the'} total at revision ${state.revision || 'unknown'}.`);
  } catch (error) { msg(`Training library unavailable: ${error.message}`); }
}

function cardMarkup(item) {
  return `<article class="training-card" data-item-id="${esc(item.id)}">
    <div class="training-card__imagewrap">
      <img loading="lazy" src="${overlayUrl(item)}" alt="${esc(item.image_path)}" onerror="this.onerror=null;this.src='${fileUrl(item.image_path)}';">
      <button class="tri-check tri-check--neutral" type="button" data-action="cycle" ${item.protected?'disabled':''} title="Click once: approve. Click twice: quarantine. Click three times: clear."></button>
    </div>
    <div class="training-card__body">
      <div class="training-card__path">${esc(item.image_path)}</div>
      <div class="training-card__meta">${esc(item.source_group)} · ${esc(item.role)}</div>
      <span class="status-pill status-pill--${esc(item.status)}" data-role="status">${esc((item.status || 'needs_review').replaceAll('_',' '))}</span>
      <p>${esc(item.issue || '')}</p>
      ${item.protected?'<p class="protected-warning">Protected evidence: excluded from batch decisions.</p>':''}
      <button type="button" data-action="review">Review / correct</button>
    </div>
  </article>`;
}

function renderGrid() {
  const grid = $('library-grid'); if (!grid) return;
  grid.innerHTML = state.items.map(cardMarkup).join('');
  cardNodes.clear();
  grid.querySelectorAll('.training-card').forEach(card => cardNodes.set(card.dataset.itemId, card));
  grid.onclick = event => {
    const button = event.target.closest('button[data-action]'); if (!button) return;
    const card = button.closest('.training-card'); if (!card) return;
    if (button.dataset.action === 'cycle') cycle(card.dataset.itemId);
    if (button.dataset.action === 'review') openReview(card.dataset.itemId);
  };
}

function cycle(id) {
  const item = state.items.find(x => x.id === id);
  if (!item || item.protected) return msg('Protected regression/independent evidence cannot be batch-disposed.');
  const current = staged.get(id);
  if (!current) staged.set(id, 'approved');
  else if (current === 'approved') staged.set(id, 'quarantined');
  else staged.delete(id);
  updateCardState(id); updateSummary();
}

function updateCardState(id) {
  const item = state.items.find(x => x.id === id), card = cardNodes.get(id);
  if (!item || !card) return;
  const disposition = staged.get(id), corrected = correctedMasks.has(id);
  const stateName = corrected || disposition === 'approved' ? 'approved' : disposition === 'quarantined' ? 'quarantined' : 'neutral';
  card.classList.toggle('is-staged-approve', stateName === 'approved');
  card.classList.toggle('is-staged-reject', stateName === 'quarantined');
  const check = card.querySelector('.tri-check');
  check.className = `tri-check tri-check--${stateName}`;
  check.textContent = stateName === 'approved' ? '✓' : stateName === 'quarantined' ? '×' : '';
  const badge = card.querySelector('[data-role="status"]');
  const label = corrected ? 'STAGED CORRECTION' : disposition === 'approved' ? 'STAGED APPROVAL' : disposition === 'quarantined' ? 'STAGED QUARANTINE' : (item.status || 'needs_review').replaceAll('_',' ');
  badge.className = `status-pill status-pill--${stateName === 'neutral' ? item.status : stateName}`;
  badge.textContent = label;
}

function updateSummary() {
  const values=[...staged.values()], approved=values.filter(x=>x==='approved').length, quarantined=values.filter(x=>x==='quarantined').length;
  if ($('staged-count')) $('staged-count').textContent=`${approved} approval(s), ${quarantined} quarantine(s), ${correctedMasks.size} corrected mask(s) staged`;
  if ($('save-staged')) $('save-staged').disabled=staged.size===0 && correctedMasks.size===0;
  if ($('count-all')) $('count-all').textContent=state.totals?.all ?? state.total_items ?? 0;
  if ($('count-review')) $('count-review').textContent=state.totals?.needs_review ?? 0;
  if ($('count-approved')) $('count-approved').textContent=state.totals?.approved ?? 0;
  if ($('count-quarantined')) $('count-quarantined').textContent=state.totals?.quarantined ?? 0;
}

const editor = {
  canvas: null, ctx: null, image: null, mask: null, original: null,
  history: [], future: [], tool: 'paint', brush: 18, opacity: 0.48,
  zoom: 1, panX: 0, panY: 0, mode: 'idle', last: null,
  boundCanvas: null, resizeObserver: null, loadToken: 0
};

function setEditorError(message = '') {
  const box = $('mask-editor-error');
  if (!box) return;
  box.textContent = message;
  box.hidden = !message;
}
function setEditorBusy(busy, text = '') {
  const loading = $('mask-editor-loading');
  if (loading) { loading.hidden = !busy; loading.textContent = text || 'Loading image and mask…'; }
  if ($('stage-mask-correction')) $('stage-mask-correction').disabled = busy || !editor.mask || active?.protected;
}
function editorRasterSize() {
  return editor.image ? { width: editor.image.naturalWidth, height: editor.image.naturalHeight } : { width: 0, height: 0 };
}
function ensureEditorCanvas() {
  const canvas = $('mask-editor-canvas');
  const stage = $('mask-editor-stage');
  if (!canvas || !stage) throw new Error('Mask editor markup is missing from the page.');
  editor.canvas = canvas;
  editor.ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!editor.ctx) throw new Error('This browser could not create the mask-editing canvas.');
  if (editor.boundCanvas !== canvas) bindCanvasEvents(canvas);
  if (!editor.resizeObserver) {
    editor.resizeObserver = new ResizeObserver(() => {
      if ($('review-dialog')?.open && editor.image) resizeDisplayCanvas();
    });
    editor.resizeObserver.observe(stage);
  }
}
function resizeDisplayCanvas() {
  const stage = $('mask-editor-stage');
  if (!stage || !editor.canvas || !editor.ctx) return;
  const rect = stage.getBoundingClientRect();
  const ratio = Math.max(1, window.devicePixelRatio || 1);
  const cssWidth = Math.max(320, Math.floor(rect.width));
  const cssHeight = Math.max(360, Math.floor(rect.height));
  editor.canvas.width = Math.floor(cssWidth * ratio);
  editor.canvas.height = Math.floor(cssHeight * ratio);
  editor.canvas.style.width = `${cssWidth}px`;
  editor.canvas.style.height = `${cssHeight}px`;
  editor.ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  drawEditor();
}
function snapshot() {
  if (!editor.mask) return;
  editor.history.push(new Uint8ClampedArray(editor.mask));
  if (editor.history.length > 40) editor.history.shift();
  editor.future.length = 0;
  updateEditorButtons();
}
function updateEditorButtons() {
  if ($('mask-undo')) $('mask-undo').disabled = !editor.history.length;
  if ($('mask-redo')) $('mask-redo').disabled = !editor.future.length;
}
function updateZoomLabel() {
  if ($('mask-zoom-value')) $('mask-zoom-value').textContent = `${Math.round(editor.zoom * 100)}%`;
}
function fitEditor() {
  const stage = $('mask-editor-stage');
  if (!stage || !editor.image) return;
  const rect = stage.getBoundingClientRect();
  editor.zoom = Math.max(0.05, Math.min((rect.width - 24) / editor.image.naturalWidth, (rect.height - 24) / editor.image.naturalHeight));
  editor.panX = (rect.width - editor.image.naturalWidth * editor.zoom) / 2;
  editor.panY = (rect.height - editor.image.naturalHeight * editor.zoom) / 2;
  updateZoomLabel(); drawEditor();
}
function setZoom(next, anchorX, anchorY) {
  if (!editor.image) return;
  const old = editor.zoom;
  const value = Math.max(0.05, Math.min(12, next));
  const rect = editor.canvas.getBoundingClientRect();
  const ax = anchorX ?? rect.width / 2, ay = anchorY ?? rect.height / 2;
  editor.panX = ax - (ax - editor.panX) * (value / old);
  editor.panY = ay - (ay - editor.panY) * (value / old);
  editor.zoom = value; updateZoomLabel(); drawEditor();
}
function drawEditor() {
  if (!editor.ctx || !editor.canvas) return;
  const ratio = Math.max(1, window.devicePixelRatio || 1);
  const width = editor.canvas.width / ratio, height = editor.canvas.height / ratio;
  const ctx = editor.ctx;
  ctx.save(); ctx.setTransform(ratio, 0, 0, ratio, 0, 0); ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = '#d9dde2'; ctx.fillRect(0, 0, width, height);
  if (!editor.image || !editor.mask) { ctx.restore(); return; }
  ctx.translate(editor.panX, editor.panY); ctx.scale(editor.zoom, editor.zoom); ctx.drawImage(editor.image, 0, 0);
  const { width: w, height: h } = editorRasterSize();
  const overlay = document.createElement('canvas'); overlay.width = w; overlay.height = h;
  const octx = overlay.getContext('2d'); const pixels = octx.createImageData(w, h);
  const alpha = Math.round(editor.opacity * 255);
  for (let i = 0; i < editor.mask.length; i++) if (editor.mask[i]) { const j=i*4; pixels.data[j]=255; pixels.data[j+1]=0; pixels.data[j+2]=0; pixels.data[j+3]=alpha; }
  octx.putImageData(pixels, 0, 0); ctx.drawImage(overlay, 0, 0); ctx.restore();
}
function imagePoint(event) {
  const rect = editor.canvas.getBoundingClientRect();
  return { x: (event.clientX - rect.left - editor.panX) / editor.zoom, y: (event.clientY - rect.top - editor.panY) / editor.zoom };
}
function paintAt(point) {
  const { width:w, height:h } = editorRasterSize();
  const radius = Math.max(1, editor.brush / 2), value = editor.tool === 'paint' ? 255 : 0;
  const x0=Math.max(0,Math.floor(point.x-radius)), x1=Math.min(w-1,Math.ceil(point.x+radius));
  const y0=Math.max(0,Math.floor(point.y-radius)), y1=Math.min(h-1,Math.ceil(point.y+radius));
  for(let y=y0;y<=y1;y++) for(let x=x0;x<=x1;x++) if((x-point.x)**2+(y-point.y)**2<=radius**2) editor.mask[y*w+x]=value;
}
function paintStroke(a,b) {
  const distance=Math.hypot(b.x-a.x,b.y-a.y), steps=Math.max(1,Math.ceil(distance/Math.max(1,editor.brush/4)));
  for(let i=0;i<=steps;i++) paintAt({x:a.x+(b.x-a.x)*i/steps,y:a.y+(b.y-a.y)*i/steps});
  drawEditor();
}
function bindCanvasEvents(canvas) {
  editor.boundCanvas = canvas;
  canvas.addEventListener('contextmenu', e => e.preventDefault());
  canvas.addEventListener('pointerdown', event => {
    if (!editor.mask || active?.protected) return;
    canvas.setPointerCapture(event.pointerId);
    const pan = event.button === 1 || event.button === 2 || event.shiftKey || editor.tool === 'pan';
    editor.mode = pan ? 'pan' : 'draw'; editor.last = { clientX:event.clientX, clientY:event.clientY };
    if (!pan) { snapshot(); const point=imagePoint(event); paintAt(point); editor.lastPoint=point; drawEditor(); }
    canvas.classList.toggle('is-panning', pan);
  });
  canvas.addEventListener('pointermove', event => {
    if (editor.mode === 'pan') {
      editor.panX += event.clientX-editor.last.clientX; editor.panY += event.clientY-editor.last.clientY;
      editor.last={clientX:event.clientX,clientY:event.clientY}; drawEditor();
    } else if (editor.mode === 'draw') {
      const point=imagePoint(event); paintStroke(editor.lastPoint,point); editor.lastPoint=point;
    }
  });
  const finish=event=>{ editor.mode='idle'; editor.last=null; editor.lastPoint=null; canvas.classList.remove('is-panning'); if(event?.pointerId!=null && canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId); };
  canvas.addEventListener('pointerup',finish); canvas.addEventListener('pointercancel',finish); canvas.addEventListener('pointerleave',event=>{if(editor.mode==='draw')finish(event);});
  canvas.addEventListener('wheel', event => { if(!editor.image)return; event.preventDefault(); const r=canvas.getBoundingClientRect(); setZoom(editor.zoom*(event.deltaY<0?1.12:0.89),event.clientX-r.left,event.clientY-r.top); }, {passive:false});
}
function loadImage(src) { return new Promise((resolve,reject)=>{ const image=new Image(); image.onload=()=>resolve(image); image.onerror=()=>reject(new Error('The server did not return a readable image.')); image.src=`${src}${src.includes('?')?'&':'?'}_=${Date.now()}`; }); }
async function initialiseEditor(item, token) {
  setEditorError(''); setEditorBusy(true, 'Loading training image and current mask…');
  try {
    ensureEditorCanvas(); resizeDisplayCanvas();
    const [image, maskImage] = await Promise.all([loadImage(fileUrl(item.image_path)), loadImage(maskUrl(item))]);
    if (token !== editor.loadToken || !$('review-dialog')?.open) return;
    editor.image = image;
    const raster=document.createElement('canvas'); raster.width=image.naturalWidth; raster.height=image.naturalHeight;
    const rctx=raster.getContext('2d',{willReadFrequently:true}); rctx.imageSmoothingEnabled=false; rctx.drawImage(maskImage,0,0,raster.width,raster.height);
    const rgba=rctx.getImageData(0,0,raster.width,raster.height).data;
    editor.mask=new Uint8ClampedArray(raster.width*raster.height);
    for(let i=0;i<editor.mask.length;i++) editor.mask[i]=(rgba[i*4]||rgba[i*4+1]||rgba[i*4+2])>127?255:0;
    if (!editor.mask.some(Boolean)) throw new Error('The mask endpoint returned an empty mask. Correction has been disabled.');
    editor.original=new Uint8ClampedArray(editor.mask); editor.history=[]; editor.future=[]; updateEditorButtons();
    setEditorBusy(false); fitEditor();
  } catch(error) {
    if (token !== editor.loadToken) return;
    editor.image=null; editor.mask=null; editor.original=null; drawEditor(); setEditorBusy(false);
    setEditorError(`Mask could not be loaded. Correction is disabled. ${error.message}`);
  }
}
async function openReview(id) {
  const item=state.items.find(x=>x.id===id); if(!item)return; active=item;
  const dialog=$('review-dialog'); if(!dialog){msg('Mask editor dialog is missing from the page.');return;}
  if($('review-title'))$('review-title').textContent=item.image_path;
  if($('review-reason'))$('review-reason').value=item.issue||'Mask corrected';
  if($('review-note'))$('review-note').value='';
  editor.image=null; editor.mask=null; editor.original=null; editor.history=[]; editor.future=[]; editor.tool='paint';
  setEditorError(''); dialog.showModal(); const token=++editor.loadToken;
  requestAnimationFrame(()=>requestAnimationFrame(()=>initialiseEditor(item,token)));
}
window.openReview=openReview;
function maskDataUrl() {
  const {width,height}=editorRasterSize(); const c=document.createElement('canvas'); c.width=width;c.height=height;
  const x=c.getContext('2d'),d=x.createImageData(width,height); for(let i=0;i<editor.mask.length;i++){const v=editor.mask[i],j=i*4;d.data[j]=v;d.data[j+1]=v;d.data[j+2]=v;d.data[j+3]=255;} x.putImageData(d,0,0); return c.toDataURL('image/png');
}
function bindEditorControls() {
  const bindings = [
    ['mask-paint',()=>{editor.tool='paint';}],['mask-erase',()=>{editor.tool='erase';}],['mask-pan',()=>{editor.tool='pan';}],
    ['mask-fit',fitEditor],['mask-zoom-in',()=>setZoom(editor.zoom*1.25)],['mask-zoom-out',()=>setZoom(editor.zoom/1.25)],
    ['mask-undo',()=>{if(editor.history.length){editor.future.push(new Uint8ClampedArray(editor.mask));editor.mask=editor.history.pop();drawEditor();updateEditorButtons();}}],
    ['mask-redo',()=>{if(editor.future.length){editor.history.push(new Uint8ClampedArray(editor.mask));editor.mask=editor.future.pop();drawEditor();updateEditorButtons();}}],
    ['mask-reset',()=>{if(editor.original){snapshot();editor.mask=new Uint8ClampedArray(editor.original);drawEditor();}}]
  ];
  for(const [id,handler] of bindings) if($(id)) $(id).onclick=()=>{handler(); for(const key of ['mask-paint','mask-erase','mask-pan']) $(key)?.classList.toggle('is-active',key===id);};
  if($('mask-brush')) $('mask-brush').oninput=e=>{editor.brush=Number(e.target.value);$('mask-brush-value').textContent=`${editor.brush}px`;};
  if($('mask-opacity')) $('mask-opacity').oninput=e=>{editor.opacity=Number(e.target.value)/100;$('mask-opacity-value').textContent=`${e.target.value}%`;drawEditor();};
  if($('stage-mask-correction')) $('stage-mask-correction').onclick=()=>{
    if(!active||!editor.mask)return;
    correctedMasks.set(active.id,{item_id:active.id,mask_png_base64:maskDataUrl(),reason:$('review-reason')?.value||'Mask corrected',note:$('review-note')?.value||'',mask_path:active.mask_path||null});
    staged.delete(active.id); updateCardState(active.id);updateSummary();$('review-dialog').close();msg('Corrected mask staged locally. It will join the next atomic Save.');
  };
  $('review-dialog')?.addEventListener('close',()=>{editor.loadToken++;editor.mode='idle';});
}

if($('save-staged')) $('save-staged').onclick=async()=>{const approve_ids=[],quarantine_ids=[];for(const[id,d]of staged)(d==='approved'?approve_ids:quarantine_ids).push(id);const corrected_masks=[...correctedMasks.values()];if(!approve_ids.length&&!quarantine_ids.length&&!corrected_masks.length)return;const request_id=newRequestId();$('save-staged').disabled=true;msg(`Saving one HF commit: ${approve_ids.length} approval(s), ${quarantine_ids.length} quarantine(s), ${corrected_masks.length} corrected mask(s)…`);try{const result=await read(await fetch(`${api}/save`,{method:'POST',headers:{'Content-Type':'application/json','Idempotency-Key':request_id},body:JSON.stringify({approve_ids,quarantine_ids,corrected_masks,expected_revision:state.revision,note:'Staged on training-library screen',request_id})}));if(result.one_commit!==true||!result.commit_oid)throw new Error('Server did not confirm one-commit save semantics.');staged.clear();correctedMasks.clear();msg(`Saved as one HF commit ${result.commit_oid}. Refreshing…`);await load();}catch(error){msg(`Save failed. Staged work retained: ${error.message}`);$('save-staged').disabled=false;}};
if($('clear-staged')) $('clear-staged').onclick=()=>{staged.clear();correctedMasks.clear();for(const id of cardNodes.keys())updateCardState(id);updateSummary();msg('Staged work cleared. No HF changes made.');};
let searchTimer;if($('library-search'))$('library-search').oninput=()=>{clearTimeout(searchTimer);searchTimer=setTimeout(load,350);};if($('library-filter'))$('library-filter').onchange=load;if($('library-limit'))$('library-limit').onchange=load;if($('library-refresh'))$('library-refresh').onclick=load;
bindEditorControls();load();
