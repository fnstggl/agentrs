# Team B progress (Family 4: learned cumulative-learning operators)

CPU 49 only. One process at a time; PIDs in `runs/PIDS.txt`. Python `/workspace/venvs/clr/bin/python`.
Commands are run from `dni/teams/B` with `PYTHONPATH=.:../../..` and `taskset -c 49`, with all thread variables = 1.

## Done

1. **Literature: `SYNTHESIS.md`.** It covers:
   - four classes of "learned learning rules" (L1-L4);
   - the eleven questions for 13 papers / lines;
   - the information bound;
   - a combination table;
   - corrections to `kb/papers_D.jsonl`.
2. **Hypothesis cards:** H-LO1 / H-LO2 / H-LO3 in `PROPOSED_REGISTRY_EDITS.md`, written before any run.
3. **Lab code: `blab.py`.** Manual-backprop MLP, operators ft / l2 / ewc / si / er / lco, streams. Its streams are:
   - `perm5`, `perm20`, `rot10`, `mix20` (`dni/lab/streams.mnist_shift`);
   - `clipdil5`: CIFAR-100 superclass domain-incremental on CLIP train-row features;
   - `clipcil10`: split CIFAR-100 class-incremental on CLIP features.

   Tests in `test_blab.py`: the manual gradient equals autograd; LCO(φ₀) on the first task equals Adam.
4. **Baseline tuning on the meta-training family** (`run_tune.py` → `runs/tune_metatrain_perm5_h50.json`): perm5,
   hidden 50, seeds 1000-1005, anytime average accuracy.

   | method | best hyperparameters | anytime |
   |---|---|---|
   | ft | lr 2e-3 | .828 |
   | l2 | lr 2e-3, λ .01 | .834 |
   | ewc | lr 3e-3, λ 1e3 | .851 |
   | si | lr 2e-3, c 10 | .843 |
   | er, equal bytes (607 items) | lr 5e-3 | .863 |
   | er, 100 items | lr 5e-3 | .844 |

   CPU 172 s.
5. **ES meta-training.**
   - **es1** (σ 0.1): meta-validation fell, 0.828 → 0.817. Stopped at iteration 20; logged as F-B-1 in `FAILED.md`.
   - **es2** (`run_meta.py es2 50 8 0.02 0.02 ln(2e-3) 7.5`): σ 0.02 on the MLP, scalar knobs searched in 7.5× units,
     8 antithetic pairs per iteration, 1,379 CPU-s.
     - Meta-validation: 0.828 (φ₀) → **0.839** (iteration 10, the best; it is the φ used at test) → 0.838 at
       iteration 50.
     - The learned rule:
       - η 2.7e-3;
       - gate 2σ(0.75 − 1.08 f4 + …): **more plasticity for unimportant weights, gated plasticity for important
         ones**;
       - pull exp(−5.6 + 1.17 f4).
     - By iteration 50 the gate slope had reached −2.26: the same in-family score with a more extreme gating policy.
6. **In-family reference on the same meta-validation streams** (`metaval_baselines.py` →
   `runs/metaval_baselines_es2.json`; perm5, hidden 50, seeds 9000-9003, anytime):

   | arm | anytime |
   |---|---|
   | ft | .817 |
   | l2 | .819 |
   | si | .830 |
   | er100 | .830 |
   | **ewc** | **.839** |
   | **LCO best** | **.839** |
   | er607, equal bytes | .846 |
   | LCO φ₀ | .828 |

   **In family, the meta-learned operator exactly matches tuned EWC (rediscovery) and stays below equal-bytes
   replay.**

7. **Main meta-test** (`run_test.py es2 main ...`; `runs/test_main.json`, `runs/summary_main.txt`; LOG ids in
   `runs/record_ids_main.json`). Families perm5, rot10, clipdil5, perm20, mix20, clipcil10; seeds 0-2; hidden 100.
   - **H-LO1 refuted (discovery).** LCO − best meta-train-tuned hand rule, final average accuracy:
     - rot10 −0.053;
     - clipdil5 −0.020;
     - mix20 −0.051;
     - perm20 −0.074, which is also −0.030 below fine-tune;
     - perm5 −0.003 (in family).
   - Acquisition transfers (plasticity 0.98-1.00); protection does not.
   - **H-LO2 supported:** equal-bytes replay beats LCO everywhere, by +0.035 to +0.237.
   - **H-LO3:** the importance gate is load-bearing in family.
8. **Oracle re-tuning** of ft / ewc / si / er on each test family: `run_tune.py <fam> 100 500 2 oracle oracle`, then
   `run_test.py ... oracle`. Early result: EWC's oracle hyperparameters on rot10 equal its meta-train-tuned ones.

9. **Oracle meta-test** (`runs/test_oracle.json`, `runs/summary_oracle.txt`; LOG ewc_oracle / er_eqbytes_oracle ×
   6 families).
   - Hand-rule hyperparameters transfer almost perfectly: EWC's meta-train-tuned values are the oracle values on
     perm5, rot10 and mix20.
   - Only the 4× horizon moves them: λ 1e3 → 1e2, +0.044 on perm20.
   - Replay's meta-train-tuned learning rate was badly wrong on class-incremental CIFAR (0.297 → 0.537 re-tuned).
10. **Mechanism diagnostic** (`runs/diag_features.json`, RESULTS §3).
    - rot10's importance-feature distribution is identical to perm's, yet it needs more protection (Remark B1-1
      observed).
    - CLIP's heavy-tailed Fisher (CV 16.5 vs 1.9) pushes f4 to ≈ 0, so almost nothing is protected.
11. **Iteration-50 φ** (`lco_it50`): same conclusions. Underspecification is up to ±0.03 out of family.

12. **Rotation-trained operator** (`es3rot`, `lco_rottrained`; RESULTS §5b).
    - It ties EWC in its own family: rot10 0.576 vs 0.570; meta-validation 0.719 vs 0.723.
    - It loses out of family: perm5 −0.039, mix20 −0.092, perm20 −0.190.
    - **The transfer failure is symmetric.**

## State: DONE (wave 2, B1). Nothing running

All PIDs in `runs/PIDS.txt` have exited.

**Recommended next: H-LO4**, a learned *memory* operator (`PROPOSAL_B1.md` §7):
- meta-train on a mixture of families with log-uniform horizons;
- test leave-one-family-out;
- compare against reservoir, class-balanced and MIR replay at equal bytes.
