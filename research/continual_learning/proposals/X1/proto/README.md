# X1 prototype: Additive Evidence Network (AEN)

CPU only. Python: `/workspace/venvs/clr/bin/python`. All runs used
`taskset -c 48-55,96-103` with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_THREADS=1`.
The lane was heavily shared with other agents, so the wall-clock `sec` fields are inflated (≈5× above CPU time).

| file | content |
|---|---|
| `aen.py` | AEN core: immutable `TilingFamily` (kind `tile` = one-hot cells, `hat` = multilinear hat functions), content-addressed lazy registry, additive sparse evidence (A, b), CG / direct solve, transactional `admit` (modes log / res / zero), snapshot/restore, save/load, LSQR joint-ridge reference |
| `aen_growth.py` | AEN-1: residual-AGOP view discovery, held-out validated admission, reservoirs |
| `baselines.py` | MLP sequential / reservoir replay / joint; RFF + exact ridge; RFF + Adam head; tile features + SGD (LMS) head |
| `streams.py` | Exp1 low-dim stream (d=4, 40 recurring regions, 100 shifts), Exp2 hidden-subspace stream (d=32, k=2) |
| `common.py` | evaluation loop (full R[t,i] on all tasks after every task), metrics |
| `exp1.py`, `exp1_long.py`, `exp2.py`, `exp3.py` | experiments (see PROPOSAL.md §6) |
| `restart_check.py` | fresh-process reload check (called by `exp1.py` via subprocess) |
| `dev_tune_exp1.py`, `dev_tune_exp1_tile_aen.py`, `dev_tune_exp2.py` | hyper-parameter selection on the dev seed 100 only |
| `summarize.py` | aggregates `results/exp*_seed*.json` → `results/SUMMARY.md` |

Protocol: every hyper-parameter was chosen on the dev seed 100 (logs `results/dev_tune_*`). The final seeds 0, 1 and
2 were run once, with no tuning on them. Exp2 reports two RF lengthscales (8, 16) instead of picking one, because
the dev sweep stopped at 8 while the error was still decreasing. Errors are MSE against the noiseless target;
nMSE = MSE / Var(y_train).
R[t, i] = error on task i after training through task t; forgetting_i = R[T, i] − min_{t ≥ i} R[t, i]; BWT = mean_i
(R[i, i] − R[T, i]) (> 0 means later learning improved task i).

Commands (from this directory):
```
E="taskset -c 48-55,96-103 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_THREADS=1"
for s in 0 1 2; do
  $E RF_LS=0.2 RF_LAM=1e-3 TILE_ETA=1.0 RFSGD_LR=1e-2 HAT_WIDTHS=0.5,0.25,0.125 HAT_LAM=0.1 \
     /workspace/venvs/clr/bin/python exp1.py $s AEN0_L,AEN0_hat,TileSGD_L
  $E RF_LS=0.2 RF_LAM=1e-3 RFSGD_LR=1e-2 /workspace/venvs/clr/bin/python exp1.py $s \
     RFExact_D675,RFExact_D1478,RFSGD_D1478,MLP_seq,MLP_replay1k,MLP_replayAll,MLP_joint
  $E /workspace/venvs/clr/bin/python exp1_long.py $s
  $E /workspace/venvs/clr/bin/python exp2.py $s AEN_oracleview,AEN0_randviews,AEN1_log
  $E /workspace/venvs/clr/bin/python exp2.py $s AEN1_res,AEN1_zero
  $E /workspace/venvs/clr/bin/python exp2.py $s RFExact_D1478_ls8,RFExact_D1478_ls16,MLP_seq,MLP_replay2k,MLP_replayAll,MLP_joint
  $E /workspace/venvs/clr/bin/python exp3.py $s
done
/workspace/venvs/clr/bin/python summarize.py
```
