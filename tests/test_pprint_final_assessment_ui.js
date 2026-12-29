const assert = require('node:assert/strict');
const fs = require('node:fs');
const test = require('node:test');
const vm = require('node:vm');

class Element {
  constructor() {
    this.handlers = {};
    this.options = [];
    this.children = [];
    this.value = '';
    this._textContent = '';
    this.disabled = false;
  }
  get textContent() { return this._textContent + this.children.map(child => child.textContent || '').join(''); }
  set textContent(value) { this._textContent = String(value); this.children = []; }
  addEventListener(name, handler) { this.handlers[name] = handler; }
  replaceChildren(...children) { this.options = children; this.children = children; }
  add(option) { this.options.push(option); }
  append(...children) { this.children.push(...children); }
}

test('final assessment lists final runs and submits the separate evaluation cohort', async () => {
  const elements = new Map();
  const get = id => {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  };
  const finalRun = 'a'.repeat(64), evaluation = 'b'.repeat(64), development = 'c'.repeat(64);
  const requests = [];
  const page = (source_group, challenger_only_true, challenger_only_false, challenger_only_uncertain, pages=1) =>
    Array.from({length: pages}, (_, index) => ({
      source_group, page: `page-${index}`, challenger_only_true: challenger_only_true/pages,
      challenger_only_false: challenger_only_false/pages, challenger_only_uncertain: challenger_only_uncertain/pages
    }));
  const response = {
    eligible_pixels: 380761, run_id: finalRun, challenger_print: 2737, challenger_only: 2737, incumbent_print: 0,
    status: 'PAIRED_TRUTH_SCORED_COMPONENT_AUDIT_PENDING',
    independent_validation: 'NOT_TESTED', threshold_selection_target_precision: .995,
    promotion_authorised: false, missing_evidence: ['Spatial catastrophic-component audit', 'Independent validation'],
    release2_diagnostics: {truth_counts: {'0': 182907, '1': 48226, '2': 149628}},
    challenger: {true_print: 1460, false_annotation: 61, truth_uncertain: 1216},
    incumbent: {true_print: 0, false_annotation: 0, truth_uncertain: 0},
    promotion_gateway: {
      specification: 'observed-print-v1.1', independent_evidence_status: 'NOT_TESTED',
      promotion_authorised: false,
      development: {
        stage: 'development', status: 'FAIL_SAFETY',
        failed_gates: ['D5'], pending_gates: ['D1', 'D9', 'D11', 'D12'],
        metrics: {false_true_ratio: 61/1460, bootstrap_false_true_95_upper: .08,
          false_preservation_rate: 61/2737, wilson_95_upper: .03,
          utility: 1155, bootstrap_utility_95_lower: 900, true_print: 1460,
          catastrophic_components: 0},
        gates: Array.from({length: 12}, (_, index) => ({
          id: `D${index+1}`, name: `Development gate ${index+1}`,
          status: index === 4 ? 'FAIL' : ([0, 8, 10, 11].includes(index) ? 'PENDING' : 'PASS'),
          failed_checks: index === 4 ? ['wilson_upper_le_0_01'] : [],
          missing_checks: [0, 8, 10, 11].includes(index) ? ['evidence_not_supplied'] : [],
          category: 'safety'
        }))
      },
      independent: {
        stage: 'independent', status: 'INSUFFICIENT_EVIDENCE',
        pending_gates: Array.from({length: 12}, (_, index) => `I${index+1}`),
        gates: Array.from({length: 12}, (_, index) => ({
          id: `I${index+1}`, name: `Independent gate ${index+1}`, status: 'PENDING',
          failed_checks: [], missing_checks: ['independent evidence not supplied'], category: 'safety'
        }))
      },
      independent_diagnostic: {
        stage: 'independent', status: 'PROVISIONAL_NOT_AUTHENTICATED',
        metrics: {
          false_true_ratio: .0418, bootstrap_false_true_95_upper: .1789,
          false_preservation_rate: .0223, wilson_95_upper: .0285, utility: 1155,
          bootstrap_utility_95_lower: 900, catastrophic_components: 0,
          true_print: 1460, benefiting_pages: 9, benefiting_groups: 3,
          false_annotation_rejection: .9997, uncertain_rate: .9928, print_coverage: .0072
        },
        failed_gates: ['I5', 'I7'], pending_gates: ['I1', 'I2', 'I8', 'I9', 'I11', 'I12'],
        gates: Array.from({length: 12}, (_, index) => ({
          id: `I${index+1}`, name: `Independent gate ${index+1}`,
          status: [2, 3, 5, 9].includes(index) ? 'PASS' : [4, 6].includes(index) ? 'FAIL' : 'PENDING',
          failed_checks: index === 4 ? ['wilson_upper_le_0_01'] : index === 6 ? ['benefiting_pages_ge_15'] : [],
          missing_checks: [0, 1, 7, 8, 10, 11].includes(index) ? ['evidence_not_supplied'] : [],
          category: 'safety'
        }))
      }
    },
    page_results: [
      ...page('Final CNN - gold standard testing 3', 774, 10, 489, 4),
      ...page('Final CNN - gold standard testing 2', 540, 39, 594, 3),
      ...page('Final CNN - gold standard testing 1', 146, 12, 133, 3)
    ]
  };
  vm.runInNewContext(fs.readFileSync('app/static/pprint-training/pprint_final_assessment.js', 'utf8'), {
    document: {getElementById: get, createElement: () => new Element()},
    Option: class { constructor(text, value) { this.text = text; this.value = value; } },
    fetch: async (url, options) => {
      requests.push({url, options});
      const data = url.endsWith('/final-runs')
        ? {runs: [{run_id: finalRun, development_cohort_id: development, status: 'FINAL_DEVELOPMENT_SCORED'}]}
        : url.endsWith('/final/jobs')
          ? {job_id: 'job'}
          : {state: 'SUCCEEDED', stage: 'COMPLETE', result: response};
      return {ok: true, json: async () => data};
    },
    setTimeout,
  });
  await new Promise(resolve => setTimeout(resolve, 0));
  assert.equal(get('final-assess-run').options[1].value, finalRun);
  get('final-assess-run').value = finalRun;
  get('final-assess-cohort').value = evaluation;
  await get('final-assess-start').handlers.click();
  const submitted = requests.find(request => request.url.endsWith('/final/jobs'));
  assert.deepEqual(JSON.parse(submitted.options.body), {final_run_id: finalRun, evaluation_cohort_id: evaluation});
  assert.match(get('final-assess-summary').textContent, /380,761 eligible pixels/);
  const contextual = get('final-assess-context').textContent;
  assert.match(contextual, /Mixed signal: PRINT recovery found/);
  assert.match(contextual, /1,460/);
  assert.match(contextual, /61/);
  assert.match(contextual, /1,216/);
  assert.match(contextual, /96\.0% binary-label precision/);
  assert.match(contextual, /3\.0%/);
  assert.match(contextual, /3 source groups/);
  assert.match(contextual, /Source-group names include “gold standard”/);
  assert.match(contextual, /Confirm the evaluation cohort's role, provenance, and isolation/);
  assert.match(contextual, /uncertain ground-truth labels, not model UNCERTAIN decisions/i);
  assert.match(contextual, /61 annotation-labelled selections/);
  assert.match(contextual, /Promotion-gate evidence/);
  assert.match(contextual, /D-series gates assess development evidence/);
  assert.match(contextual, /formal approval/i);
  assert.match(contextual, /Development D-series: FAIL SAFETY · 1 failed · 4 pending · 7 passed/);
  assert.match(contextual, /Incumbent status: FROZEN_REFERENCE .* Challenger status: FAIL SAFETY/);
  assert.match(contextual, /D5 · False-preservation rate/);
  assert.match(contextual, /Official I-series results require a separately locked independent cohort/);
  assert.match(contextual, /Independent I-series: INSUFFICIENT EVIDENCE · 0 failed · 12 pending · 0 passed/);
  assert.match(contextual, /Incumbent status: FROZEN_REFERENCE .* Challenger status: INSUFFICIENT EVIDENCE/);
  assert.match(contextual, /I12 · Independent gate 12/);
  assert.match(contextual, /Provisional I-series diagnostics: PROVISIONAL NOT AUTHENTICATED · 2 failed · 6 pending · 4 passed/);
  assert.match(contextual, /Conditional diagnostics only. The cohort is not authenticated as independent/);
  assert.match(contextual, /I5 · Independent gate 5/);
  assert.match(contextual, /I4 · False \/ true ratio0\.042≤ 0\.10/);
  assert.match(contextual, /I5 · Wilson 95% upper2\.8500%≤ 1\.00%/);
  assert.match(contextual, /I7 · Benefiting pages9≥ 15/);
  assert.match(contextual, /I10 · False-annotation rejection99\.9700%≥ 90%/);
  assert.equal(get('final-assess-download').disabled, false);
});
