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