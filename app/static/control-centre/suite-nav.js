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
  const hardwareToggle = document.getElementById('hf-hardware-toggle');
  const hardwareForm = document.getElementById('hf-hardware-form');
  const hardwareTarget = document.getElementById('hf-hardware-target');
  const hardwarePassword = document.getElementById('hf-hardware-password');
  const hardwareMessage = document.getElementById('hf-hardware-message');
  const hardwareRunLink = document.getElementById('hf-hardware-run-link');
  const spaceId = document.documentElement.dataset.hfSpaceId || body.dataset.hfSpaceId || '';
  let statusTimer;
  let statusController;
  const hardwareRunKey = 'mart-hardware-run-id';
  const actionButtons = new WeakMap();

  function clearActionButton(button) {
    const state = actionButtons.get(button);
    if (!state) return;
    clearTimeout(state.timer);
    button.classList.remove('processing');
    actionButtons.delete(button);
  }

  function showActionButton(button) {
    if (button.disabled) return;
    clearActionButton(button);
    const state = {timer: null, waitingForEnable: false};
    actionButtons.set(button, state);
    button.classList.add('processing');
    state.timer = setTimeout(() => {
      if (!button.disabled) clearActionButton(button);
    }, 1200);
  }

  document.addEventListener('click', event => {
    const actionButton = event.target.closest?.('button');
    if (actionButton && !actionButton.disabled) showActionButton(actionButton);
  }, true);

  document.addEventListener('submit', event => {
    const actionButton = event.submitter;
    if (actionButton && !actionButton.disabled) showActionButton(actionButton);
  }, true);

  const actionButtonObserver = new MutationObserver(records => {
    for (const record of records) {
      const actionButton = record.target;
      const state = actionButtons.get(actionButton);
      if (!state) continue;
      if (actionButton.disabled) {
        state.waitingForEnable = true;
        clearTimeout(state.timer);
        state.timer = setTimeout(() => clearActionButton(actionButton), 30000);
      } else if (state.waitingForEnable) {
        clearActionButton(actionButton);
      }
    }
  });
  actionButtonObserver.observe(document, {
    attributes: true,
    attributeFilter: ['disabled'],
    subtree: true
  });

  async function refreshHardwareRun(signal) {
    const runId = sessionStorage.getItem(hardwareRunKey);
    if (!runId || !hardwareMessage) return;
    if (hardwareRunLink && /^\d+$/.test(runId)) {
      hardwareRunLink.href = 'https://github.com/debolton/MusicAnnotationProject/actions/runs/' + runId;
      hardwareRunLink.hidden = false;
    }
    try {
      const result = await readStatus('/api/system/space-hardware/' + encodeURIComponent(runId), signal);
      if (signal.aborted) return;
      if (result.status !== 'completed') {
        hardwareMessage.textContent = 'Hardware change in progress. Reopen this menu to check again.';
      } else {
        sessionStorage.removeItem(hardwareRunKey);
        hardwareMessage.textContent = result.conclusion === 'success'
          ? 'Hardware change verified.'
          : result.rollback_verified
            ? 'Hardware change failed; CPU rollback verified.'
            : 'Hardware change was not verified. Check the GitHub Actions run and HF settings; CPU rollback may have failed.';
      }
    } catch (_) {
      if (!signal.aborted) hardwareMessage.textContent = 'Could not check the controller. Check GitHub Actions and HF settings.';
    }
  }

  if (hardwareToggle && hardwareForm && hardwareTarget && hardwarePassword && hardwareMessage) {
    hardwareToggle.addEventListener('click', () => {
      hardwareForm.hidden = !hardwareForm.hidden;
      hardwareToggle.setAttribute('aria-expanded', String(!hardwareForm.hidden));
      if (hardwareForm.hidden) hardwarePassword.value = '';
    });
    hardwareForm.addEventListener('submit', async event => {
      event.preventDefault();
      const target = hardwareTarget.value;
      const label = target === 't4-small' ? 'GPU T4 Small (paid; 15-minute inactivity sleep)' : 'CPU Basic';
      if (!window.confirm('Switch to ' + label + '? The Space will restart and any active jobs may be interrupted.')) return;
      const password = hardwarePassword.value;
      hardwarePassword.value = '';
      hardwareMessage.textContent = 'Requesting hardware change...';
      const submit = hardwareForm.querySelector('button[type="submit"]');
      submit.disabled = true;
      try {
        const response = await fetch('/api/system/space-hardware', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({hardware: target, password})
        });
        const result = await response.json();
        if (!response.ok) throw new Error(result.detail || 'Hardware request failed.');
        sessionStorage.setItem(hardwareRunKey, String(result.run_id));
        hardwareMessage.textContent = 'Hardware change requested. Verification continues during restart.';
        if (statusController && !statusController.signal.aborted) refreshHardwareRun(statusController.signal);
      } catch (error) {
        hardwareMessage.textContent = 'Could not confirm the change. ' +
          (error.message || 'Check Hugging Face Space settings.');
      } finally {
        submit.disabled = false;
      }
    });
  }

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
    'paired-review': 'review',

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

    if (hardwarePassword) hardwarePassword.value = '';
    if (hardwareForm) hardwareForm.hidden = true;
    if (hardwareToggle) hardwareToggle.setAttribute('aria-expanded', 'false');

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
      refreshHardwareRun(signal);
      statusTimer = setInterval(() => {
        refreshStatus(signal);
        refreshHardwareRun(signal);
      }, 15000);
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
