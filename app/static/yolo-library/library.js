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
  canvas:null, ctx:null, image:null, mask:null, original:null, history:[], future:[], tool:'paint', brush:18, zoom:1, panX:0, panY:0, drawing:false, last:null
};

function editorElements() { editor.canvas=$('mask-editor-canvas'); editor.ctx=editor.canvas?.getContext('2d',{willReadFrequently:true}); }
function snapshot() { editor.history.push(new Uint8ClampedArray(editor.mask)); if (editor.history.length>30) editor.history.shift(); editor.future.length=0; updateEditorButtons(); }
function updateEditorButtons() { if ($('mask-undo')) $('mask-undo').disabled=!editor.history.length; if ($('mask-redo')) $('mask-redo').disabled=!editor.future.length; }
function fitEditor() {
  const box=$('mask-editor-stage'); if (!box || !editor.image) return;
  editor.zoom=Math.min((box.clientWidth-20)/editor.image.naturalWidth,(box.clientHeight-20)/editor.image.naturalHeight,1);
  editor.panX=(box.clientWidth-editor.image.naturalWidth*editor.zoom)/2; editor.panY=(box.clientHeight-editor.image.naturalHeight*editor.zoom)/2; drawEditor();
}
function drawEditor() {
  if (!editor.ctx || !editor.image || !editor.mask) return;
  const c=editor.canvas, box=$('mask-editor-stage'); c.width=box.clientWidth; c.height=box.clientHeight;
  const ctx=editor.ctx; ctx.clearRect(0,0,c.width,c.height); ctx.save(); ctx.translate(editor.panX,editor.panY); ctx.scale(editor.zoom,editor.zoom); ctx.drawImage(editor.image,0,0);
  const overlay=document.createElement('canvas'); overlay.width=editor.image.naturalWidth; overlay.height=editor.image.naturalHeight; const o=overlay.getContext('2d'); const pixels=o.createImageData(overlay.width,overlay.height);
  for(let i=0;i<editor.mask.length;i++){ if(editor.mask[i]){ const j=i*4; pixels.data[j]=255; pixels.data[j+1]=35; pixels.data[j+2]=35; pixels.data[j+3]=125; } }
  o.putImageData(pixels,0,0); ctx.drawImage(overlay,0,0); ctx.restore();
}
function canvasPoint(event) { const r=editor.canvas.getBoundingClientRect(); return {x:(event.clientX-r.left-editor.panX)/editor.zoom,y:(event.clientY-r.top-editor.panY)/editor.zoom}; }
function brushAt(point) {
  const w=editor.image.naturalWidth,h=editor.image.naturalHeight,r=Math.max(1,editor.brush/2),x0=Math.max(0,Math.floor(point.x-r)),x1=Math.min(w-1,Math.ceil(point.x+r)),y0=Math.max(0,Math.floor(point.y-r)),y1=Math.min(h-1,Math.ceil(point.y+r));
  const value=editor.tool==='paint'?255:0;
  for(let y=y0;y<=y1;y++) for(let x=x0;x<=x1;x++) if((x-point.x)**2+(y-point.y)**2<=r*r) editor.mask[y*w+x]=value;
}
function stroke(a,b) { const d=Math.hypot(b.x-a.x,b.y-a.y), steps=Math.max(1,Math.ceil(d/Math.max(1,editor.brush/4))); for(let i=0;i<=steps;i++) brushAt({x:a.x+(b.x-a.x)*i/steps,y:a.y+(b.y-a.y)*i/steps}); drawEditor(); }

async function openReview(id) {
  const item=state.items.find(x=>x.id===id); if(!item) return; active=item; editorElements();
  if($('review-title')) $('review-title').textContent=item.image_path;
  if($('review-status')) { $('review-status').value=item.protected?'needs_review':item.status; $('review-status').disabled=!!item.protected; }
  if($('review-reason')) $('review-reason').value=item.issue||''; if($('review-note')) $('review-note').value='';
  try {
    const [image,maskImage]=await Promise.all([loadImage(fileUrl(item.image_path)),loadImage(maskUrl(item))]);
    editor.image=image; const temp=document.createElement('canvas'); temp.width=image.naturalWidth; temp.height=image.naturalHeight; const t=temp.getContext('2d'); t.drawImage(maskImage,0,0,temp.width,temp.height); const rgba=t.getImageData(0,0,temp.width,temp.height).data;
    editor.mask=new Uint8ClampedArray(temp.width*temp.height); for(let i=0;i<editor.mask.length;i++) editor.mask[i]=rgba[i*4]>127?255:0;
    editor.original=new Uint8ClampedArray(editor.mask); editor.history=[]; editor.future=[]; editor.tool='paint'; editor.zoom=1; updateEditorButtons();
    $('review-dialog')?.showModal(); requestAnimationFrame(fitEditor);
  } catch(error) { msg(`Mask editor could not open: ${error.message}`); }
}
window.openReview=openReview;
function loadImage(src){return new Promise((resolve,reject)=>{const im=new Image();im.onload=()=>resolve(im);im.onerror=()=>reject(new Error(`Unable to load ${src}`));im.src=src;});}
function maskDataUrl(){ const c=document.createElement('canvas');c.width=editor.image.naturalWidth;c.height=editor.image.naturalHeight;const x=c.getContext('2d'),d=x.createImageData(c.width,c.height);for(let i=0;i<editor.mask.length;i++){const v=editor.mask[i],j=i*4;d.data[j]=v;d.data[j+1]=v;d.data[j+2]=v;d.data[j+3]=255;}x.putImageData(d,0,0);return c.toDataURL('image/png'); }

function bindEditor() {
  editorElements(); if(!editor.canvas) return;
  editor.canvas.onpointerdown=e=>{ if(!active?.protected){ snapshot();editor.drawing=true;editor.last=canvasPoint(e);editor.canvas.setPointerCapture(e.pointerId);brushAt(editor.last);drawEditor(); } };
  editor.canvas.onpointermove=e=>{if(editor.drawing){const p=canvasPoint(e);stroke(editor.last,p);editor.last=p;}};
  editor.canvas.onpointerup=editor.canvas.onpointercancel=()=>{editor.drawing=false;editor.last=null;};
  editor.canvas.onwheel=e=>{e.preventDefault();const p={x:e.offsetX,y:e.offsetY},old=editor.zoom;editor.zoom=Math.max(.2,Math.min(5,editor.zoom*(e.deltaY<0?1.12:.89)));editor.panX=p.x-(p.x-editor.panX)*(editor.zoom/old);editor.panY=p.y-(p.y-editor.panY)*(editor.zoom/old);drawEditor();};
  $('mask-paint').onclick=()=>{editor.tool='paint';$('mask-paint').classList.add('is-active');$('mask-erase').classList.remove('is-active');};
  $('mask-erase').onclick=()=>{editor.tool='erase';$('mask-erase').classList.add('is-active');$('mask-paint').classList.remove('is-active');};
  $('mask-brush').oninput=e=>{editor.brush=Number(e.target.value);$('mask-brush-value').textContent=`${editor.brush}px`;};
  $('mask-fit').onclick=fitEditor;
  $('mask-undo').onclick=()=>{if(editor.history.length){editor.future.push(new Uint8ClampedArray(editor.mask));editor.mask=editor.history.pop();drawEditor();updateEditorButtons();}};
  $('mask-redo').onclick=()=>{if(editor.future.length){editor.history.push(new Uint8ClampedArray(editor.mask));editor.mask=editor.future.pop();drawEditor();updateEditorButtons();}};
  $('mask-reset').onclick=()=>{snapshot();editor.mask=new Uint8ClampedArray(editor.original);drawEditor();};
  $('stage-mask-correction').onclick=()=>{if(!active)return;correctedMasks.set(active.id,{item_id:active.id,mask_png_base64:maskDataUrl(),reason:$('review-reason')?.value||'Mask corrected',note:$('review-note')?.value||'',mask_path:active.mask_path||null});staged.delete(active.id);updateCardState(active.id);updateSummary();$('review-dialog')?.close();msg('Corrected mask staged locally. It will join the next atomic Save.');};
}

if($('save-review')) $('save-review').onclick=()=>{if(!active||active.protected)return;const d=$('review-status')?.value||'needs_review';if(d==='approved'||d==='quarantined')staged.set(active.id,d);else staged.delete(active.id);updateCardState(active.id);updateSummary();$('review-dialog')?.close();msg('Decision staged locally.');};
if($('save-staged')) $('save-staged').onclick=async()=>{const approve_ids=[],quarantine_ids=[];for(const[id,d]of staged)(d==='approved'?approve_ids:quarantine_ids).push(id);const corrected_masks=[...correctedMasks.values()];if(!approve_ids.length&&!quarantine_ids.length&&!corrected_masks.length)return;const request_id=newRequestId();$('save-staged').disabled=true;msg(`Saving one HF commit: ${approve_ids.length} approval(s), ${quarantine_ids.length} quarantine(s), ${corrected_masks.length} corrected mask(s)…`);try{const result=await read(await fetch(`${api}/save`,{method:'POST',headers:{'Content-Type':'application/json','Idempotency-Key':request_id},body:JSON.stringify({approve_ids,quarantine_ids,corrected_masks,expected_revision:state.revision,note:'Staged on training-library screen',request_id})}));if(result.one_commit!==true||!result.commit_oid)throw new Error('Server did not confirm one-commit save semantics.');staged.clear();correctedMasks.clear();msg(`Saved as one HF commit ${result.commit_oid}. Refreshing…`);await load();}catch(error){msg(`Save failed. Staged work retained: ${error.message}`);$('save-staged').disabled=false;}};
if($('clear-staged')) $('clear-staged').onclick=()=>{staged.clear();correctedMasks.clear();for(const id of cardNodes.keys())updateCardState(id);updateSummary();msg('Staged work cleared. No HF changes made.');};
let searchTimer;if($('library-search'))$('library-search').oninput=()=>{clearTimeout(searchTimer);searchTimer=setTimeout(load,350);};if($('library-filter'))$('library-filter').onchange=load;if($('library-limit'))$('library-limit').onchange=load;if($('library-refresh'))$('library-refresh').onclick=load;
bindEditor();load();
