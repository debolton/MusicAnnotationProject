(() => {
  'use strict';

  const body = document.body;

  const page =
    body.dataset.suitePage || '';

  const button = document.getElementById(
    'suite-release-menu-button'
  );

  const menu = document.getElementById(
    'suite-menu'
  );

  const releaseName = document.getElementById(
    'suite-release-name'
  );

  /* ==========================================================
     Workflow stages
     ========================================================== */

  const workflowOrder = [
    'ingestion',
    'review',
    'release',
    'training',
    'evaluation'
  ];

  /*
   * Map individual application pages to their workflow stage.
   *
   * Dataset Ingestion and Paired Scan Ingestion are both Stage 01.
   */

  const workflowPageMap = {
    ingestion: 'ingestion',

    'paired-ingestion': 'ingestion',

    review: 'review',

    'dataset-releases': 'release',
    release: 'release',

    'model-trainer': 'training',
    training: 'training',

    evaluation: 'evaluation',
    'model-evaluation': 'evaluation'
  };

  const workflowPage =
    workflowPageMap[page] || page;

  /* ==========================================================
     Application menu
     ========================================================== */

  function closeMenu() {
    if (!menu || !button) {
      return;
    }

    menu.hidden = true;

    button.setAttribute(
      'aria-expanded',
      'false'
    );
  }

  function openMenu() {
    if (!menu || !button) {
      return;
    }

    menu.hidden = false;

    button.setAttribute(
      'aria-expanded',
      'true'
    );
  }

  if (button && menu) {

    button.addEventListener(
      'click',
      event => {
        event.stopPropagation();

        if (menu.hidden) {
          openMenu();
        } else {
          closeMenu();
        }
      }
    );

    document.addEventListener(
      'click',
      event => {
        if (
          !menu.hidden &&
          !menu.contains(event.target) &&
          !button.contains(event.target)
        ) {
          closeMenu();
        }
      }
    );

    document.addEventListener(
      'keydown',
      event => {
        if (
          event.key === 'Escape' &&
          !menu.hidden
        ) {
          closeMenu();
          button.focus();
        }
      }
    );

  }

  /* ==========================================================
     Current application page
     ========================================================== */

  document.querySelectorAll(
    '[data-suite-link]'
  ).forEach(link => {

    const isCurrent =
      link.dataset.suiteLink === page;

    link.classList.toggle(
      'is-current',
      isCurrent
    );

    if (isCurrent) {
      link.setAttribute(
        'aria-current',
        'page'
      );
    } else {
      link.removeAttribute(
        'aria-current'
      );
    }

  });

  /* ==========================================================
     Current workflow stage
     ========================================================== */

  document.querySelectorAll(
    '[data-workflow-step]'
  ).forEach(link => {

    const stage =
      link.dataset.workflowStep;

    const isCurrent =
      stage === workflowPage;

    const stageIndex =
      workflowOrder.indexOf(stage);

    const currentIndex =
      workflowOrder.indexOf(workflowPage);

    const isComplete =
      currentIndex >= 0 &&
      stageIndex >= 0 &&
      stageIndex < currentIndex;

    link.classList.toggle(
      'is-current',
      isCurrent
    );

    link.classList.toggle(
      'is-complete',
      isComplete
    );

    if (isCurrent) {
      link.setAttribute(
        'aria-current',
        'step'
      );
    } else {
      link.removeAttribute(
        'aria-current'
      );
    }

  });

  /* ==========================================================
     Page identity
     ========================================================== */

  if (
    releaseName &&
    body.dataset.releaseName
  ) {
    releaseName.textContent =
      body.dataset.releaseName;
  }

})();
/* MART Space badge: independent public HF API fallback when MART is unavailable. */
(() => {
  'use strict';
  const header = document.querySelector('header') || document.querySelector('.suite-header') || document.querySelector('.site-header');
  if (!header || document.getElementById('mart-space-status')) return;
  const badge = document.createElement('button');
  badge.type = 'button'; badge.id = 'mart-space-status'; badge.className = 'mart-space-status';
  badge.textContent = 'HF UNKNOWN'; badge.title = 'Hugging Face status not checked';
  const menu = document.getElementById('suite-release-menu-button') || header.querySelector('button[aria-label*="menu" i]');
  if (menu && menu.parentNode) menu.parentNode.insertBefore(badge, menu); else header.appendChild(badge);
  const spaceId = document.documentElement.dataset.hfSpaceId || document.body.dataset.hfSpaceId || '';
  const map = (stage) => {
    const s = String(stage || '').toUpperCase();
    if (s.includes('BUILD')) return 'BUILDING';
    if (s.includes('START') || s.includes('RESTART') || s.includes('RUNNING_BUILD')) return 'STARTING';
    if (s === 'RUNNING') return 'RUNNING';
    if (s.includes('ERROR') || s.includes('FAIL')) return 'ERROR';
    if (s.includes('SLEEP') || s.includes('PAUSE') || s.includes('STOP')) return 'STOPPED';
    return 'UNKNOWN';
  };
  async function read(url) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 4500);
    try { const r = await fetch(url, {cache:'no-store', signal:controller.signal}); if (!r.ok) throw Error(String(r.status)); return await r.json(); }
    finally { clearTimeout(timer); }
  }
  async function refresh() {
    let stage = 'UNKNOWN', app = 'UNREACHABLE', source = 'none';
    try { const r = await read('/api/system/space-status'); stage = r.stage; app = 'RUNNING'; source = 'MART'; }
    catch (_) {
      if (spaceId) {
        try { const r = await read('https://huggingface.co/api/spaces/' + encodeURI(spaceId)); stage = r.runtime && r.runtime.stage; source = 'Hugging Face'; }
        catch (_) { /* browser CORS or network restrictions: remain UNKNOWN */ }
      }
    }
    const status = map(stage);
    badge.dataset.stage = status;
    badge.textContent = 'HF ' + status + (app === 'UNREACHABLE' ? ' · APP OFFLINE' : '');
    badge.title = 'HF: ' + String(stage || 'UNKNOWN') + ' | MART: ' + app + ' | Source: ' + source;
  }
  badge.addEventListener('click', refresh);
  refresh(); setInterval(refresh, 15000);
})();
