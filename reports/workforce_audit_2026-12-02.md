# Workforce-mentality audit of the code and the recent work (2026-12-02)

Checked against `README_WORKFORCE_MENTALITY.md`. Every finding is marked **measured** (I looked at the code, a log
or a number) or **hypothesis** (still needs its test). Ordered by how much damage the gap can do.

Baseline facts first (measured): the full suite passes, 117 tests (`pytest tests`, 2026-12-02). The parallel D-38
session's claim of 117 passing tests is therefore confirmed.

## A. Bedrock before brilliance (foundation and evidence)

| # | Finding | Evidence | Status | What to do |
|---|---|---|---|---|
| A1 | **`eval compare` ignores the joint scores.** Energy and variogram scores are computed for every date (`eval/forecast.py:148-149`, saved to `*_dates.parquet`) but `eval/compare.py` never reads them. Co-movement is therefore judged only from the training-log `xcorr`, which is exactly rung 5 of the workforce file's own 5 Whys ladder, still "to do". | grep: no `energy`/`variogram`/`xcorr` in compare.py | measured | Add a per-date paired comparison of `energy_h*`, `variogram_h*` (and scenario co-movement) with a DM test to compare.py. |
| A2 | **No multiple-testing correction.** About a dozen configurations (p3-det, p4-gen, gen3, gen4, flat, b6, b6-long, hybrid, calm, calmg, ...) were all judged on the same year, F4 val 2019. compare.py prints raw Diebold-Mariano p-values; the only mention of a correction is a sentence in scorecard.py:93. | grep for holm/bonferroni/fdr: none | measured | Count runs per (fold, split) from the registry; apply Holm (or BH) in compare.py; decide on pooled folds, not 2019 alone. |
| A3 | **Runs cannot be reproduced from code.** Every run records `git_commit: "nogit"` (git is not on PATH); nothing is committed. The cloud bundle for the hybrid and the D-39 runs was assembled by a scratch script that took four files from an older bundle. | registry, `runs/p5-hybrid-F4-s0/summary.json` | measured | Install git and commit; until then record a sha256 of the uploaded code tarball in each run's summary. Move the isolation logic out of the scratchpad into `scripts/cloud_vertex.ps1`. |
| A4 | **The data-snapshot hash cannot show that cloud and local runs used the same data.** `util.snapshot_hash` hashes (path, size, mtime), so a cloud run (`f56edb...`) and a local baseline (`6ac666...`) always differ even if the data is identical. Every "identical cells" comparison of a cloud model against a local baseline rests on an unverified assumption. | `util.py` snapshot_hash; registry groups | measured (the gap); same data = hypothesis | Hash content (meta.json bytes plus array shapes and checksums), not mtimes. |
| A5 | **The local registry is missing the cloud runs, and the G2 override is not in it.** `runs/registry.jsonl` has only the smoke entries for p5-hybrid and b6-tft-long; `allow_before_g2` appears 0 times. The workforce file says an override "is always recorded in the run registry, never silent"; today it only sits in each run's config.json. | registry grep | measured | Merge `gs://.../runs/registry.jsonl` into the local one after each fetch; add an `overrides` field to registry entries. |

## B. Root before remedy (5 Whys not yet climbed)

| # | Finding | Evidence | Status | What to do |
|---|---|---|---|---|
| B1 | **The hybrid overfits after step 1000 and has no ladder.** Best val at 1000; the train/val gap went from 0.034 to 0.138 by step 5000; quarterly basket loss rose from 0.75 to 1.10. Capping F5-F7 at 3000 steps is a remedy, not a root cause. Degradation starts around the short-head unfreeze (`freeze_short_steps` 1500). | hybrid cloud log | measured symptom; cause = hypothesis | Ladder: unfreeze, learning rate, long-horizon weights, or too few independent long outcomes. Cheapest test: one run with the short heads frozen throughout. |
| B2 | **The trend head is no better than chance and was frozen by the guard.** trend_ce was 1.143 and 1.308 against the chance level ln 3 = 1.0986; the guard set `trend_frozen`. Freezing is symptom patching. | summary.json flags | measured | Ask why: label imbalance, a ±thr rule that is too tight, or trend information already absorbed by the return heads. Until then the trend head is unused, and swing calls come from scenarios. |
| B3 | **The long-horizon QLIKE advantage looks too good.** The hybrid's QLIKE gap over B0 grows with the horizon: −22% at 1 session, −48% at 20, −52% at 63. On F5 val, B2's QLIKE is 0.44 at 63 sessions but 0.29 at 126. | compare output, B2_L252 F5 log | measured numbers; cause = hypothesis | Possible causes: (a) EWMA has no mean reversion (expected); (b) baselines scale a *daily* Garman-Klass offset linearly by h while the models learn the h-day level directly, i.e. a level bias; (c) the 2020 crash. Test: mean log(realised/forecast) per horizon and model. If it is (b), score a level-corrected baseline as the fair yardstick (as D-35 did). |
| B4 | **The cloud-job crash was handled well but is only half mistake-proofed.** The "Stale file handle" root cause was found and logged, and the upload now skips an unchanged `job_entry.sh`. A changed file is still uploaded with only a printed warning, even while a job is RUNNING. | `scripts/cloud_vertex.ps1` | measured | Refuse to upload a changed `job_entry.sh` while any job is RUNNING or PENDING. |

## C. Map before motion (The How's, homework, maps)

| # | Finding | Evidence | Status | What to do |
|---|---|---|---|---|
| C1 | **No acceptance thresholds were written before the hybrid results came in.** D-37 calls the primary tier "gated" but gives no numeric gate. The F5-F7 results are not back yet, so there is still time to fix the goalposts. | D-37 row | measured | Write the gate now, for example: pooled F4-F7 return CRPS at 20 and 63 sessions better than B2, Holm-adjusted p < 0.05, held-in **and** held-out; 80% coverage between 0.76 and 0.84. |
| C2 | **The "how long" estimate for D-39 was wrong.** Runtime was taken from the flat run (0.23 s/step), but the graph model runs at 2.1 s/step; variant A hit its 6 h cap at step 9900. Variant B's log was never read (go-and-see), and variant A's best checkpoint (step 5000) is not scored. | variant A log | measured | Read variant B's log; score A's best checkpoint; estimate time from the same model family. |
| C3 | **The maps are stale.** README_CODE.md mentions none of the D-37/D-38 modules (horizons.py, long_horizon.py, horizon_heads.py, conformal.py, swing.py, evidence.py, graph/dependence.py). The decisions log has no D-38 row (only `reports/D-38_draft.md`). The workforce mind map lacks long horizons, the hybrid, swing and conformal. Its 5 Whys ladder still shows rung 4 as "test designed", though the flat ablation answered it: the noise branch is measured. | grep | measured | Update README_CODE §5, merge D-38 into 08, update the mind map and the ladder. |
| C4 | **Results were reported on all companies together.** compare.py outputs held-out columns, but my summaries quoted only the pooled numbers. | compare output | measured | Report held-in and held-out side by side in every comparison. |

## What already follows the mentality (keep doing)

- Cost reported before every cloud launch, inside the US$290 cap.
- Fold leakage guarded by tests (per-target purge, the vault, F1-F3 skipped because the F4 init saw data up to 2018).
- The co-movement question was taken down the ladder with ablations (flat, then calm/calmg) instead of re-weighting edges.
- Outlook horizons carry an honest "low confidence" tier, with adaptive conformal widening measured.

## Suggested order

1. Before the F5-F7 results return: C1 (write the gate), A2 (multiple-testing correction), A1 (joint scores in compare), A5 (registry merge and override field).
2. Cheap evidence: B3 (bias per horizon), C2 (variant B log, score variant A), C4.
3. Reproducibility: A3 (git or a code hash), A4 (content hash), B4.
4. Research ladders: B1 (overfitting), B2 (trend head).
5. Docs: C3.

## Outcome of the fixes (2026-12-02, same day)

Tests for each code fix were written first (`tests/test_workforce_gaps.py`, 6 tests, all failing before the fix);
full suite now **123 passed**. Details and numbers: `reports/progress_log.md`, entry 2026-12-02.

| # | Status | What changed / what was learned |
|---|---|---|
| A1 | **fixed** | `eval compare` pairs per-date energy and variogram scores. First real use found a defect nobody could see before: the hybrid's **variogram score is 11 % worse than B0 at h20** (Holm p < 0.0001), i.e. its pairwise dependence is worse than an EWMA-correlation baseline's |
| A2 | **fixed** | Holm-adjusted p per table; `--fold F5,F6,F7` pools folds; each table states the configurations logged on the fold (F4: 12) |
| A3 | **partly** | every run now records `code_hash` (package source, line endings normalised). Installing git is still needed for real version control (owner) |
| A4 | **fixed** | content-based data hash (`content:` prefix), tested to be independent of location and mtime |
| A5 | **fixed** | gate overrides in every registry line; `CLOUD fetch-registry` added and run (cloud registry was stale since 2026-11-29; the mechanism existed, my selective copies skipped it) |
| B1 | **ladder climbed to a designed test** | measured: p4-gen4 does not overfit; the hybrid's decline is in the h63 joint parts (basket +54 %, common share 0.32 -> 0.13). Test run needs ~US$3 GPU (owner) |
| B2 | **rung tested** | the training-class-mix constant beats uniform on 5 of 6 folds, so the yardstick is fair and the learned trend head is genuinely over-confident (also in p4-gen4). Proposal: retire it in favour of path-based trend (owner) |
| B3 | **tested, my hypothesis refuted** | new `lvr` score column. At 20/63 no model has a level bias; at 126/252 B0 and B6-long share the same large under-forecast (2020 crash in the windows). With the level fixed on both, B6-long still beats B0 everywhere, so the learned models' volatility edge is not a level artefact. I first misread this as "the hybrid's year-horizon win is all level" and corrected it the same day |
| B4 | **fixed** | upload-code refuses a changed `job_entry.sh` while any job is live |
| C1 | **fixed** | D-40 gate pre-registered before any F5-F7 number exists |
| C2 | **done** | D-39 read from metrics.jsonl: A peaks at 0.35, B at 0.43 (p4-gen4 0.44, flat 0.49, realised 0.26); A is the candidate. Best checkpoints still to score (GPU) |
| C3 | **fixed** | README_CODE §3 and §5, D-38 merged into the decisions log, D-39 result, workforce mind map and the co-movement ladder |
| C4 | **practice** | every comparison now quoted with held-out numbers alongside |

### Still open, needing the owner
1. **GPU capacity:** p5-hybrid-F6 failed after 24 h in the flex queue (no charge); F5 and F7 are still pending in
   us-central1. Choices: wait, try T4 (`-Gpu T4`, separate quota) or Spot, or another region.
2. **Small GPU scoring job (~US$1):** the D-39 best checkpoints; the hybrid's F4 test years (CPU scoring proved
   infeasible); and a hybrid re-score with the `lvr` column.
3. **Proposed amendment to D-40,** to be written before any F5-F7 number is read: add the variogram score to G4.
   This is informed by F4, which was already seen, so it must be the owner's call and disclosed as such.
4. The B1 test run (~US$3) and the B2 trend-head decision.
5. Installing git (A3).
