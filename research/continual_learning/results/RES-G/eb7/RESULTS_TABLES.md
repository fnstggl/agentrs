# RES-G-EB7 results (dev seeds 0-2; evaluator clr.evalx; sealed split scored)

Each cell: mean ± 95% t-interval half-width over 3 dev seeds [EMP-ours]. phase-1 forgetting = mean over phase-1 capabilities of max(0, best score since learned − final score). Bytes = max persistent bytes over evaluation rows (everything the learner needs to resume, incl. window, probes, archive).

## history_mode = zero

| arm | phase-1 forgetting (mean) | phase-1 forgetting (worst) | phase-1 final R2 | phase-2 final R2 | shell R2 | max bytes | admissions (labels, seed 0) | persistence bitwise |
|---|---|---|---|---|---|---|---|---|
| approx | 0.253 ± 0.581 | 1.037 ± 1.961 | 0.717 ± 0.612 | 0.031 ± 0.143 | 0.114 ± 0.604 | 43450 ± 0 | 0: — | True |
| approx-ungated | 1.689 ± 0.576 | 1.978 ± 0.036 | -0.719 ± 0.609 | 0.660 ± 0.377 | 0.662 ± 0.186 | 85434 ± 0 | 1: approximate:reservoir(256/2080)+psd-repair | True |
| backfill | 1.031 ± 1.609 | 1.973 ± 0.028 | -0.060 ± 1.649 | 0.752 ± 0.173 | 0.747 ± 0.377 | 335738 ± 0 | 1: exact:case2-backfill | True |
| certzero | 0.017 ± 0.056 | 0.062 ± 0.193 | 0.954 ± 0.096 | 0.757 ± 0.163 | 0.753 ± 0.254 | 75130 ± 0 | 1: exact:case1-certified-zero+window-backfill | True |
| fixed | 0.253 ± 0.581 | 1.037 ± 1.961 | 0.717 ± 0.612 | 0.031 ± 0.143 | 0.114 ± 0.604 | 28026 ± 0 | 0: — | True |
| joint | 1.031 ± 1.609 | 1.973 ± 0.028 | -0.060 ± 1.649 | 0.752 ± 0.173 | 0.747 ± 0.377 | 335738 ± 0 | 1: exact:case2-backfill | True |
| replay | 1.747 ± 0.788 | 1.964 ± 0.041 | -0.801 ± 0.854 | 0.702 ± 0.102 | 0.706 ± 0.318 | 214564 ± 0 | 0: — | True |
| residual | 1.925 ± 0.153 | 1.980 ± 0.032 | -0.954 ± 0.198 | 0.749 ± 0.189 | 0.742 ± 0.373 | 170998 ± 0 | 1: isolated-module | True |
| residual_gated | 0.608 ± 2.615 | 0.659 ± 2.820 | 0.363 ± 2.631 | 0.763 ± 0.156 | 0.757 ± 0.311 | 170998 ± 0 | 1: isolated-module | True |
| zerofill | 1.971 ± 0.046 | 1.980 ± 0.032 | -1.000 ± 0.000 | 0.742 ± 0.197 | 0.735 ± 0.397 | 182138 ± 0 | 1: approximate:zero-filled-UNCERTIFIED | True |

## history_mode = overlap

| arm | phase-1 forgetting (mean) | phase-1 forgetting (worst) | phase-1 final R2 | phase-2 final R2 | shell R2 | max bytes | admissions (labels, seed 0) | persistence bitwise |
|---|---|---|---|---|---|---|---|---|
| approx | 0.708 ± 0.689 | 1.746 ± 0.631 | -0.161 ± 0.759 | 0.190 ± 0.826 | 0.206 ± 0.994 | 57445 ± 60219 | 0: — | True |
| approx-ungated | 1.370 ± 1.984 | 1.630 ± 1.406 | -0.459 ± 2.143 | 0.557 ± 0.354 | 0.562 ± 0.499 | 250639 ± 248220 | 3: approximate:reservoir(256/2400)+psd-repair, approximate:reservoir(256/320)+psd-repair, approximate:reservoir(256/800)+psd-repair | True |
| backfill | 0.551 ± 0.658 | 1.574 ± 1.569 | 0.431 ± 0.671 | 0.798 ± 0.166 | 0.786 ± 0.283 | 971301 ± 965708 | 2: exact:case2-backfill | True |
| certzero | 1.171 ± 0.382 | 1.875 ± 0.138 | -0.436 ± 0.889 | 0.632 ± 0.124 | 0.664 ± 0.274 | 146810 ± 154220 | 1: exact:case1-certified-zero+window-backfill | True |
| fixed | 0.509 ± 0.461 | 1.652 ± 0.380 | -0.096 ± 0.921 | 0.030 ± 0.145 | 0.115 ± 0.603 | 28026 ± 0 | 0: — | True |
| joint | 0.551 ± 0.658 | 1.574 ± 1.569 | 0.431 ± 0.671 | 0.798 ± 0.166 | 0.786 ± 0.283 | 971301 ± 965708 | 2: exact:case2-backfill | True |
| replay | 1.630 ± 0.549 | 1.956 ± 0.037 | -0.732 ± 0.680 | 0.698 ± 0.127 | 0.704 ± 0.302 | 214564 ± 0 | 0: — | True |
| residual | 0.789 ± 1.029 | 1.591 ± 1.074 | 0.188 ± 1.055 | 0.712 ± 0.219 | 0.686 ± 0.416 | 171157 ± 645 | 1: isolated-module | True |
| residual_gated | 0.478 ± 0.754 | 1.425 ± 1.052 | 0.164 ± 1.144 | 0.330 ± 1.868 | 0.242 ± 2.353 | 217261 ± 198064 | 2: isolated-module | True |
| zerofill | 1.248 ± 0.171 | 1.957 ± 0.116 | -0.274 ± 0.173 | 0.739 ± 0.244 | 0.716 ± 0.467 | 319183 ± 589706 | 1: approximate:zero-filled-UNCERTIFIED | True |

## H-G7b: exact backfill vs joint retraining (final outputs aligned by split, capability, item)

| cell | max abs diff | max rel diff | bitwise |
|---|---|---|---|
| zero|s0 | 2.66e-11 | 4.02e-12 | False |
| zero|s1 | 2.31e-11 | 2.53e-12 | False |
| zero|s2 | 1.12e-12 | 1.41e-13 | False |
| overlap|s0 | 1.80e-11 | 2.40e-12 | False |
| overlap|s1 | 6.96e-11 | 7.21e-12 | False |
| overlap|s2 | 2.85e-11 | 2.86e-12 | False |
