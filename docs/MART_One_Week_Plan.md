# MART: one-week recovery and measurable-progress plan

**Planning horizon:** 28 December 2026 to 3 January 2027 (five working sessions; shift dates if unavailable).  
**Decision owner:** David Bolton. **Status:** proposed, not authorised for production.  
**North star:** more handwriting removed from the *final page* without losing printed music.

## Starting position

- The V8.2f p_print C.2 Repair-Gate reproduced 143/143 channel comparisons and 309 CPU predictions (one numerical tolerance exception). This verifies the historical input pipeline but does not prove model adequacy.
- Doyen Page 08 had 3,231 errors among 3,324 definite PRINT observations at the *raw* 0.5 threshold (97.20%). Barbie's four pages in the available page-level extract had 566 errors among 1,396 PRINT observations (40.54%). These are not operational print-loss rates; the available extract is not the full C.2 OOF population.
- p_remove requires engineering work; A5_N88 consumes upstream evidence. Which component actually damages the final image has not yet been measured.

## Scope and non-negotiables

- CPU-only diagnostics and inference, read-only on committed S3 evidence. No GPU training this week unless a separately approved repair hypothesis and baseline justify it.
- Do not change frozen V8.9.2, incumbent checkpoints, operating thresholds, C.2 evidence, source labels, or promotion gates.
- Keep Doyen in the *diagnostic benchmark* even if deferred from future training; report it separately, never silently omit it.
- Verify aligned clean/observed images and approved mask by SHA-256 and source-lock/reconciliation identity. Clean image is reference truth, never a runtime model input.
- Distinguish uncertain/registration-difference pixels from genuine annotation and print. If truth is not defensible, report unscorable rather than infer.
- No model gets credit for a result caused by another component; record interactions and conditional availability.

## Daily execution

| Session | Work | Required tangible output | Stop / decision |
|---|---|---|---|
| **Mon 28 Dec: Lock evidence** | Inventory committed paired-scan pages, clean/observed/mask hashes, model/policy IDs, permitted independent/development status. Select a fixed 12-page **development diagnostic** set: 4 Doyen, 4 Barbie, 4 from at least two other source groups if verified evidence permits. Keep independent promotion pages sealed. | `benchmark_manifest.json`, SHA ledger, exclusions and unscorable reasons. | If fewer than 3 groups are verified, use available pages but mark coverage deficient; do not invent pages. |
| **Tue 29 Dec: Establish actual baseline** | CPU replay of the *operational* MART output with frozen inputs. Compare registered clean truth and observed page, measure change regions, and generate annotated crops for review. | `baseline_metrics.csv`, full-page outputs, contact sheet, error exemplars. | If exact incumbent replay or alignment fails, fix integration/provenance only. |
| **Wed 30 Dec: Component ablations** | Run frozen baseline and supported p_print-off, p_remove-off, A5_N88-off configurations; use oracle removal only on development evidence. Recompute downstream decisions when a dependency changes, or mark variant invalid. | `variant_metrics.csv`, `paired_deltas.csv`, component-availability matrix, per-page images. | No invented counterfactuals or treating a disabled component as zero probability. |
| **Thu 31 Dec: Attribute defects** | Review largest print-loss and annotation-residue components; separate p_print, p_remove, A5_N88, upstream mask, and interactions. Cluster by page/source; manually adjudicate ambiguous regions. | `failure_attribution.md`, ranked repair hypotheses, 10 representative before/after crops. | If a causal mechanism is not supported, label it unproven. |
| **Fri 1 Jan (or next working day): Choose one repair** | Apply predefined safety-first decision rubric and assess feasibility of a p_remove challenger or a targeted integration correction. Do not launch training automatically. | `decision_record.md`: **REPAIR_P_REMOVE**, **REPAIR_P_PRINT**, **REPAIR_N88**, **FIX_UPSTREAM**, or **DEFER/INSUFFICIENT_EVIDENCE**. | Require actual end-to-end improvement potential, not just CNN accuracy. |

## Progress scorecard

Report for each variant and page: (1) true print lost (pixels and connected symbols), (2) annotation ink removed, (3) annotation ink remaining, (4) clean-reference error inside intervention authority, (5) changes outside authority, (6) unscorable fraction. Always show numerator, denominator, source, and page. Aggregate by page first, then source; include worst page. A zero-damage claim requires component-level review.

**Provisional engineering gate (not an existing MART promotion criterion):** a proposed repair must improve annotation removal on multiple pages with *no increase in adjudicated catastrophic print damage* and no changes outside the approved authority. Report uncertainty; do not promote on this small development set. Production promotion remains governed by the existing independent evaluation protocol.

## Ownership / cost

- One CPU Space worker or local CPU process; no GPU reservation.
- Evidence owner verifies source-locks and truth boundaries; engineering owner runs read-only variants; reviewer adjudicates high-risk components. Roles are placeholders, not assignments to named staff.
- Limit new investigations to the single highest-ranked failure mechanism. If the benchmark cannot isolate one, explicitly defer that source and progress on the others.

## Friday decision tree

1. If oracle p_remove signal yields large end-to-end improvement while retaining print: prioritise p_remove contract/re-engineering.
2. If p_print-off improves output: audit p_print operational decision integration and calibration, not another blind training run.
3. If N88-off improves output: audit N88 eligibility/cleanup and upstream signal availability.
4. If all variants fail similarly: investigate approved-mask coverage, registration, and A1 reconstruction before touching CNNs.
5. If Doyen alone fails and no repair mechanism is isolated: mark Doyen unsupported/deferred, retain its evidence, and advance non-Doyen work.

## End-of-week definition of progress

A fixed, reproducible benchmark; baseline whole-page images; component-specific paired deltas; a written repair/no-repair decision; and **one** scoped next implementation task. No requirement to train a new CNN just to demonstrate activity.
