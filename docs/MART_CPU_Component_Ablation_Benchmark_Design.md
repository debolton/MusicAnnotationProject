# MART CPU-only end-to-end component ablation benchmark

**Document status:** executable design, **not an implemented/deployed endpoint**. No benchmark run or causal result is claimed here.

## Question and estimand

Which frozen component, when removed or replaced by a defensible diagnostic oracle, most changes the final cleaned sheet-music output? Measure *paired, per-page* changes versus the same committed clean reference. This is a diagnostic intervention, not proof that a retrained CNN will achieve oracle performance.

## Inputs / evidence contract

Per page, resolve and SHA-256 verify:

1. Published paired-scan `source_lock`, page identity, aligned `observed` and `clean` grayscale images, and approved intervention mask.
2. N87 release `source_identity.json`, `manifest.json`, `COMMIT.json` and `reviewed_seed.png` where needed for frozen historical replay. Resolve N87 by source-lock; never substitute processed mask for seed.
3. Frozen V8.9.2 operator, A1, p_print V8.2f provider, current p_remove provider, A5_N88 model/policy and calibrators; record source and model hashes and actual availability.
4. The exact runtime inference contract: ordered channels, thresholds, postprocessing, mask authority and downstream routing. Never use C.2 held-out fold weights as the operational model without an explicit contract.
5. A human-reviewed truth partition with **PRINT**, **ANNOTATION**, **BACKGROUND**, **UNCERTAIN/REGISTRATION**. Derive candidate annotation pixels from registered observed-clean differences only *within* reviewed intervention regions, then adjudicate; differences alone are not annotation labels.

All images must share registered pixel coordinates. Reject dimension mismatch, uncertain registration, missing hashes, missing component checkpoint, or incompatible policy. Record page exclusions. Use development pages only for oracle/repair selection; keep independent pages untouched.

## Benchmark cohort

Target 12 fixed development pages: four Doyen (including Page 08), four Barbie, four from two other independent source groups. Select by prespecified mask density and notation density strata; do not cherry-pick easy pages. If availability differs, report actual roster and limitations. Freeze manifest and SHA hashes before variants.

## CPU configurations

| ID | Intervention | Validity and interpretation |
|---|---|---|
| **B0** | Full current operational MART, all frozen components | Required baseline; replay exact production output. |
| **B1** | Disable p_print *intervention* while keeping original A1 routing | Quantifies incremental operational contribution; not the same as setting P(PRINT)=0. |
| **B2** | Disable p_remove *intervention* using the defined fallback routing | Requires a documented fallback. If p_remove is not actually active in deployed pipeline, report `NOT_APPLICABLE` rather than fabricate an effect. |
| **B3** | Disable A5_N88 and return the exact pre-N88 A1 output | Quantifies incremental N88 effect. Verify no downstream postprocessor still applies N88 decisions. |
| **B4** | Replace p_remove's relevant annotation/removal signal with **truth-derived oracle** within approved authority; recompute downstream inputs | Upper-bound diagnostic only, conditional on clear reviewed truth. No oracle truth may enter runtime deployment. |
| **B5 (optional)** | Oracle p_print protection in approved regions | Separates failure of print protection from removal; diagnostic only. |

For each configuration, recompute all downstream tensors that depend on changed signals. If impossible because a component is absent, label the comparison `UNAVAILABLE` and do not interpret it causally. All variants use the same observed, registered clean, mask, frozen A1 and page roster.

## Measurement definitions

Use grayscale threshold `T_dark=200` only as an **initial diagnostic convention**, subject to fixed pre-registration and sensitivity at 180/200/220. Let `O`=observed, `C`=registered clean, `R`=result, `M`=approved intervention authority, `P`=adjudicated printed-ink pixels, `A`=adjudicated annotation-ink pixels, `U`=uncertain pixels. Exclude `U` from denominators. `P` and `A` must be disjoint. Compare dark-ink survival to reference, not only raw image MAE.

- **Print loss count:** `sum(P & (C<T_dark) & (R>=T_dark))`. **Print loss rate:** count / `sum(P & (C<T_dark))`. Review partial degradation and strokes separately; a binary threshold can miss thinning.
- **Annotation removed:** `sum(A & (O<T_dark) & (R>=T_dark))`; **removal rate** divided by `sum(A & (O<T_dark))`.
- **Annotation remaining:** `sum(A & (O<T_dark) & (R<T_dark))`; same denominator. This is a diagnostic ink-based measure, not semantic proof of handwriting.
- **Reference error:** mean `abs(R-C)` over `M & ~U`, plus percentile 95 and per-page values. Report `abs(O-C)` baseline alongside it.
- **Outside-authority mutation:** `sum((R!=O) & ~M)`; expected zero under the current safety contract.
- **Catastrophic notation damage:** count adjudicated connected printed symbols whose critical geometry is lost; manually review all candidates and list symbol/page/coordinates.
- **Unscorable:** `sum(U & M)/sum(M)` and reasons; do not silently remove difficult pixels.

Where clean and observed share print, annotate print regions from registered clean; do not assume every clean dark pixel is printed music (page noise and registration artefacts exist). Use tolerances for grayscale fidelity separately from exact byte-equality safety checks.

## Attribution and statistics

- For each page and variant, compute `delta = variant_metric - B0_metric`; lower is better for print loss, annotation remaining and reference error, higher is better for annotation removal. Never compare variants on different page sets.
- Show pixel-weighted aggregate **and** equal-page aggregate; source-group breakdown and worst page. Adjacent pixels are correlated; uncertainty must resample pages/source groups, not individual pixels. With four pages per source, report uncertainty as exploratory, not a production confidence claim.
- Report interaction caveats: a p_print-off effect is conditional on current p_remove/N88; single ablations do not add to 100% attribution. If feasible, add paired B1+B3 to expose interactions, but do not expand the week into an exhaustive factorial study.
- Label each finding `OBSERVED`, `ORACLE_UPPER_BOUND`, `UNAVAILABLE`, or `HYPOTHESIS`.

## Acceptance tests before scoring

1. Byte-identical B0 replay against frozen operational output (or documented numeric tolerance for intermediate probabilities, exact final pixels).
2. Verified SHA-256 for each input and model; reproducible run ID from manifest/config hashes.
3. Outside-mask invariance on every variant; fail closed if violated.
4. Oracle values never used outside approved mask, never included in model training or persisted into operational outputs.
5. Controlled synthetic fixture: clean staff line plus annotation, with known print/annotation/uncertain masks, to test all metric denominators and variant plumbing.
6. Non-empty scored denominators and explicit failure reasons; no NaN/zero-division hidden as success.
7. Per-page registration overlay inspected before accepting truth labels.

## Expected output pack

`benchmark_manifest.json`, `run_config.json`, `provenance_sha256.csv`, `variant_availability.csv`, `page_metrics.csv`, `paired_deltas.csv`, `component_damage.csv`, `unscorable.csv`, `decision_record.md`, and a contact-sheet folder with observed/clean/B0/B1/B2/B3/B4 and difference overlays. Outputs go to a **new** read-only diagnostic run directory; never overwrite C.2 or frozen evidence.

## Decision rubric

- **p_remove first:** B4 oracle reduces annotation remaining materially without added print damage, and p_remove's active contract can be replaced by a challenger.
- **p_print first:** B1 outperforms B0 on print preservation and/or annotation removal in multiple pages; verify threshold/routing integration before retraining.
- **N88 first:** B3 improves output, especially catastrophic print loss; inspect eligibility and signal dependencies.
- **Upstream first:** all variants share the same failures or B0 cannot reproduce; inspect mask, registration, A1.
- **Defer Doyen:** it alone fails with no isolated mechanism. Preserve it in reports and unsupported-source registry.

**Safety gate:** no increase in adjudicated catastrophic notation damage; no outside-mask edits. A development-set win is a repair candidate, **not** promotion authorisation. Pre-existing independent promotion criteria remain unchanged.

## Implementation boundary

This document specifies the experiment. To implement it against MART, inspect the currently deployed `correction_pipeline.py`, `a5_n88_operator.py`, p_remove provider and p_print provider to identify exact safe bypass points. The diagnostic runner should invoke frozen code on CPU, never approximate missing model outputs, and must return an explicit `BLOCKED` verdict if a variant cannot be run faithfully.
