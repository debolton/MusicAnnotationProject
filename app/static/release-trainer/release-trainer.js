const api='/api/release-trainer',$=id=>document.getElementById(id);let runId=null,timer=null;
async function read(r){const d=await r.json().catch(()=>({detail:'Invalid response'}));if(!r.ok)throw new Error(typeof d.detail==='string'?d.detail:JSON.stringify(d.detail));return d}
function out(id,v){$(id).textContent=typeof v==='string'?v:JSON.stringify(v,null,2)}
async function loadReleases(){const rows=await read(await fetch(`${api}/releases`,{cache:'no-store'}));$('training-release').innerHTML=rows.map(x=>`<option>${x.release_id}</option>`).join('')||'<option value="">No releases</option>'}
$('preflight').onclick=async()=>{try{out('preflight-output',await read(await fetch(`${api}/preflight?validation_percent=${$('validation').value}`,{cache:'no-store'})))}catch(e){out('preflight-output',e.message)}};
$('build-release').onclick=async()=>{try{const d=await read(await fetch(`${api}/releases`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({release_id:$('release-id').value,validation_percent:+$('validation').value,seed:+$('seed').value,note:$('release-note').value})}));out('preflight-output',d);await loadReleases()}catch(e){out('preflight-output',e.message)}};
async function poll(){if(!runId)return;try{const d=await read(await fetch(`${api}/training-runs/${runId}`,{cache:'no-store'}));$('run-state').textContent=d.state;$('run-id').textContent=d.run_id;out('training-log',(d.log_tail||[]).join('\n'));$('training-log').scrollTop=$('training-log').scrollHeight;const active=['queued','running','uploading','cancelling'].includes(d.state);$('cancel-training').disabled=!active;if(!active){clearInterval(timer);timer=null}}catch(e){out('training-log',e.message)}}
$('start-training').onclick = async () => {
  try {
    const d = await read(
      await fetch(`${api}/training-runs`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify(trainingPayload())
      })
    );

    runId = d.run_id;
    timer = setInterval(poll, 3000);
    await poll();

  } catch (e) {
    out('training-log', e.message);
  }
};
$('cancel-training').onclick=async()=>{if(runId)await read(await fetch(`${api}/training-runs/${runId}/cancel`,{method:'POST'}));};
(async()=>{try{const c=await read(await fetch(`${api}/capabilities`,{cache:'no-store'}));out('capability',c);await loadReleases()}catch(e){out('capability',e.message)}})();
