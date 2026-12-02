(() => {
  const body=document.body,page=body.dataset.suitePage||'';
  const button=document.getElementById('suite-release-menu-button'),menu=document.getElementById('suite-menu');
  const releaseName=document.getElementById('suite-release-name');
  const workflowOrder=['ingestion','review','release','training','evaluation'];
  function close(){if(!menu||!button)return;menu.hidden=true;button.setAttribute('aria-expanded','false')}
  function open(){menu.hidden=false;button.setAttribute('aria-expanded','true')}
  button?.addEventListener('click',e=>{e.stopPropagation();menu.hidden?open():close()});
  document.addEventListener('click',e=>{if(menu&&!menu.contains(e.target)&&e.target!==button)close()});
  document.addEventListener('keydown',e=>{if(e.key==='Escape')close()});
  document.querySelector(`[data-suite-link="${page}"]`)?.classList.add('is-current');
  let workflowPage=page;
  if(page==='release' && location.hash==='#model-training')workflowPage='training';
  document.querySelector(`[data-workflow-step="${workflowPage}"]`)?.classList.add('is-current');
  const currentIndex=workflowOrder.indexOf(workflowPage);
  if(currentIndex>=0)document.querySelectorAll('[data-workflow-step]').forEach(a=>{const i=workflowOrder.indexOf(a.dataset.workflowStep);if(i>=0&&i<currentIndex)a.classList.add('is-complete')});
  // Pages can set data-release-name on <body>; otherwise keep the neutral label.
  if(releaseName && body.dataset.releaseName)releaseName.textContent=body.dataset.releaseName;
  // On the combined Releases & Training page, keep the step highlighted as the user moves between sections.
  if(page==='release'){
    const releaseSection=document.getElementById('dataset-release'),trainingSection=document.getElementById('model-training');
    if(releaseSection&&trainingSection){
      const observer=new IntersectionObserver(entries=>{const visible=entries.filter(x=>x.isIntersecting).sort((a,b)=>b.intersectionRatio-a.intersectionRatio)[0];if(!visible)return;document.querySelectorAll('[data-workflow-step]').forEach(x=>x.classList.remove('is-current'));const step=visible.target.id==='model-training'?'training':'release';document.querySelector(`[data-workflow-step="${step}"]`)?.classList.add('is-current')},{rootMargin:'-20% 0px -55% 0px',threshold:[0,.25,.5]});observer.observe(releaseSection);observer.observe(trainingSection);
    }
  }
})();
