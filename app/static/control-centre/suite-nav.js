(() => {
  'use strict';

  const body = document.body;
  const page = body.dataset.suitePage || '';

  const button = document.getElementById(
    'suite-release-menu-button'
  );

  const menu = document.getElementById(
    'suite-menu'
  );

  const releaseName = document.getElementById(
    'suite-release-name'
  );

  const workflowOrder = [
    'ingestion',
    'review',
    'release',
    'training',
    'evaluation'
  ];


  // -------------------------------------------------------------------------
  // Map individual pages to their workflow stage
  // -------------------------------------------------------------------------

  const workflowPageMap = {
    ingestion: 'ingestion',
    review: 'review',

    'dataset-releases': 'release',
    release: 'release',

    'model-trainer': 'training',
    training: 'training',

    evaluation: 'evaluation',
    'model-evaluation': 'evaluation'
  };

  const workflowPage = (
    workflowPageMap[page]
    || page
  );


  // -------------------------------------------------------------------------
  // Application menu
  // -------------------------------------------------------------------------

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


  button?.addEventListener(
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
        menu
        && !menu.contains(event.target)
        && event.target !== button
      ) {
        closeMenu();
      }
    }
  );


  document.addEventListener(
    'keydown',
    event => {
      if (event.key === 'Escape') {
        closeMenu();
      }
    }
  );


  // -------------------------------------------------------------------------
  // Current application page
  // -------------------------------------------------------------------------

  document.querySelector(
    `[data-suite-link="${page}"]`
  )?.classList.add(
    'is-current'
  );


  // -------------------------------------------------------------------------
  // Current workflow stage
  // -------------------------------------------------------------------------

  document.querySelector(
    `[data-workflow-step="${workflowPage}"]`
  )?.classList.add(
    'is-current'
  );


  // -------------------------------------------------------------------------
  // Completed workflow stages
  // -------------------------------------------------------------------------

  const currentIndex = workflowOrder.indexOf(
    workflowPage
  );

  if (currentIndex >= 0) {
    document.querySelectorAll(
      '[data-workflow-step]'
    ).forEach(link => {
      const index = workflowOrder.indexOf(
        link.dataset.workflowStep
      );

      if (
        index >= 0
        && index < currentIndex
      ) {
        link.classList.add(
          'is-complete'
        );
      }
    });
  }


  // -------------------------------------------------------------------------
  // Page identity
  // -------------------------------------------------------------------------

  if (
    releaseName
    && body.dataset.releaseName
  ) {
    releaseName.textContent = (
      body.dataset.releaseName
    );
  }
})();

/* Add to existing Control Centre navigation loader after its normal render. */
(function(){
 const container=document.querySelector('#workflow, #project-tools, nav');
 if(!container || document.querySelector('[data-paired-scan-link]')) return;
 const a=document.createElement('a');a.href='paired_scan_ingestion.html';
 a.textContent='Paired Scan Ingestion';a.dataset.pairedScanLink='true';
 a.className='paired-scan-nav-link';container.appendChild(a);
})();
