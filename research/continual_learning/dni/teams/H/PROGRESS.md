# Team H — mathematical retention guarantees (RQ-E): progress log

Brief:
- `GUARANTEES_TABLE.md`: the RQ-E comparison, 12 mechanisms × 8 columns, every cell cited or UNPROVEN.
- `THEOREMS.md`: 2-3 decision-relevant results with exact assumptions and numerical checks.
- `PROPOSED_REGISTRY_EDITS.md`: corrected RD-1, RD-2 and RD-4.

Constraints: CPU 49 only, one process at a time. Discovery mode, validation data only.

## Status: wave 1 DONE (theory); wave 2 DONE (label-free selection for versioned growth: refuted on all streams)

## Deliverables

| file | content |
|---|---|
| THEOREMS.md | H-T1 (clean Prop. 3: Neyman-Pearson ceiling, 1/(m+1) floor, ≈ 1/b stream certificate, horizon-free α/k, plasticity decay) + checks; H-T2 (library cascade, context shift, tightness, evidence starvation, safe re-binding) + checks; H-T3 (growth + exact statistics trilemma; versioned growth = ZIDF + PA modulo selection; Cauchy-Schwarz bound replacing RD-4(c)) + CLIP CIFAR check; §4 impossibility ledger |
| GUARANTEES_TABLE.md | 12 × 8 table + "which mechanisms meet ZIDF + PA" |
| PROPOSED_REGISTRY_EDITS.md | corrected RD-1 / RD-1.1 / RD-2(b, c) / RD-4(b, c); HYPOTHESES rows H-H1..H-H3 + appends to H-A1, H-B2, H-I2-3; FAILED_IDEAS F-H-1..3; FRONTIER note |
| FAILED.md | H-F1..H-F4 |

## Code (all pinned with taskset -c 49, one thread)

| file | what it does |
|---|---|
| hlab.py | data access (train / val only; CLIP features via `f_train` only), conformal threshold, ROC / TV / NP-power estimator, witnesses |
| tv_check.py | `gauss`, `rotpair`, `mix50`, `cifar` |
| rot_artifact.py, rot_smooth.py | rotation-artifact controls (copies of `scratch/`) |
| cascade_check.py | `synth`, `rebind`, `crl 64`, `crl 128` (imports I2's code read-only) |
| growth_check.py | H-T3 on CLIP Split CIFAR |
| rd_fix_check.py | checks of the corrected RD statements |
| rec.py | the LOG records (run ids in `runs/record_ids.json`) |

`runs/` and `logs/` are gitignored (lab convention), so the key numbers are in LOG.jsonl.

## Run ids (dni/lab/LOG.jsonl, team H)

| run id | what |
|---|---|
| 8ddf0cd0eb70 | Gaussian exact check + rotation TV |
| 3a0a01e55cbb | mix-50 births |
| f931d4b0788b | CIFAR witnesses |
| e4f4c7fe2d81 | H-T2 checks |
| 76a14b0d8817, 6491c3e75650, 1e17c3afa276, 4b6df4f7edca, 179201491879, a8d5db1782dc, fbc6acc5defe | H-T3 arms P, G0, GL, LL, LA, V_sel, V_oracle |
| bc0ed43b224d | RD corrections |

## Not done / next

- H-H2: certified open fraction vs births on an **anti-aliased** rotation stream (genuine overlap).
- H-T2(d), properly: use CRL's own scored hypotheses to relate the gate's ε̂ to commitment (see FAILED H-F3).
- More seeds for the H-T3 check (1 seed only).
- The same check on pixel CIFAR with learned conv blocks + latent archive.

## Wave 2 (CPUs 48-49): can versioned growth close its label-free selection gap?

- Cards: HYPOTHESIS_CARDS_W2.md, written first. Results: RESULTS_W2.md.
- Code:
  - sel_lab.py: versions, selectors, witnesses, replay;
  - sel_clip.py, sel_scratch.py, sel_rot.py: stream drivers;
  - agg_w2.py: tables;
  - rec_w2.py: LOG records.
- Run ids (runs/record_ids_w2.json):

| stream | seed | run id |
|---|---|---|
| CLIP | 0 | 22fe7ffb2057 |
| CLIP | 1 | a36284287a21 |
| CLIP | 2 | d94fc7f5ce8b |
| from scratch | 0 | a0b7e0d255c2 |
| from scratch | 1 | 606fde918468 |
| smooth rotations | 0 | bd32fd80b9d5 |

- `runs/w2_clip_s0_v1.json` is an earlier seed-0 run without the PoE arms. It is superseded by w2_clip_s0.json, which
  gives identical numbers for the shared arms, and is not recorded.
- Outcome: kill criterion met. Joint head used as selector +0.002 (CLIP) / −0.002 (scratch); smooth rotations 0.855 vs
  0.8685 for the global head. Proposition W2-1 explains why.
- Next, if wanted:
  - smooth rotations, seeds 1-2;
  - a better shared nonlinear representation (the ≤ 0.025 CLIP headroom; the large from-scratch headroom). This
    belongs to RQ-B, not RQ-E.
