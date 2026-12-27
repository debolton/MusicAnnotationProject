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

  const badge = document.getElementById('mart-space-status');
  const spaceId = document.documentElement.dataset.hfSpaceId || body.dataset.hfSpaceId || '';
  let statusTimer;
  let statusController;

  function mapStage(stage) {
    const s = String(stage || '').toUpperCase();
    if (s.includes('BUILD')) return 'BUILDING';
    if (s.includes('START') || s.includes('RESTART')) return 'STARTING';
    if (s === 'RUNNING') return 'RUNNING';
    if (s.includes('ERROR') || s.includes('FAIL')) return 'ERROR';
    if (s.includes('SLEEP') || s.includes('PAUSE') || s.includes('STOP')) return 'STOPPED';
    return 'UNKNOWN';
  }

  async function readStatus(url, signal) {
    const controller = new AbortController();
    const abort = () => controller.abort();
    signal.addEventListener('abort', abort, {once: true});
    const timer = setTimeout(abort, 4500);
    try {
      const response = await fetch(url, {cache: 'no-store', signal: controller.signal});
      if (!response.ok) throw Error(String(response.status));
      return await response.json();
    } finally {
      clearTimeout(timer);
      signal.removeEventListener('abort', abort);
    }
  }

  async function refreshStatus(signal) {
    let stage = 'UNKNOWN', app = 'UNREACHABLE', source = 'none', device;
    try {
      const result = await readStatus('/api/system/space-status', signal);
      stage = result.stage;
      device = result.device;
      app = 'RUNNING';
      source = 'MART';
    } catch (_) {
      if (spaceId && !signal.aborted) {
        try {
          const result = await readStatus('https://huggingface.co/api/spaces/' + encodeURI(spaceId), signal);
          stage = result.runtime && result.runtime.stage;
          source = 'Hugging Face';
        } catch (_) { /* Network or CORS restrictions leave the status unknown. */ }
      }
    }
    if (signal.aborted) return;
    const status = mapStage(stage);
    const hardware = device === 'cuda' ? 'GPU' : device === 'cpu' ? 'CPU' : 'UNKNOWN';
    badge.dataset.stage = status;
    badge.textContent = 'HF ' + status + ' · APP ' +
      (app === 'UNREACHABLE' ? 'OFFLINE' : hardware);
    badge.title = 'HF: ' + String(stage || 'UNKNOWN') + ' | MART: ' + app +
      ' | Processing device: ' + hardware + ' | Source: ' + source;
  }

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

    clearInterval(statusTimer);
    if (statusController) statusController.abort();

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

    if (badge) {
      badge.dataset.stage = 'UNKNOWN';
      badge.textContent = 'HF CHECKING';
      badge.title = 'Checking Hugging Face status and application device';
      statusController = new AbortController();
      const signal = statusController.signal;
      refreshStatus(signal);
      statusTimer = setInterval(() => refreshStatus(signal), 15000);
    }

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
