# K-D failed / discarded attempts (what each taught). Run ids in dni/lab/LOG.jsonl (team K).

- [K-D-F1] ICM matched v1 pilot (seed 0, 240 CPU-s, 4 blocks, d 64, 2 queries per episode;
  `runs/icm_matched_calib_pilot.json`).
  - Trained-capability val stayed at 0.03-0.04 throughout. Final d1 0.21, d2 0.02.
  - Held-out ≤ 0.01; +TTT hprim 0.10.
  - Training loss fell to about 1.0 while val did not move: with only 28 functions × 96 tapes the model memorises
    tapes, not rules.
- [K-D-F2] ICM matched + conjugation/mirror task augmentation (aug 0.75; `logs/icm_matched_v2aug_KILLED_seed0_partial.log`).
  - Training loss stayed at chance (1.78-1.80) for 1,750 steps (173 CPU-s). Val ≤ 0.032.
  - Killed (own PID 345225) and replaced by v2 without augmentation.
  - Lesson: symbol conjugation turns 28 identifiable functions into an unidentifiable family (720 variants each). In
    context, 8 tapes cannot pin a radius-1 table, so the augmented task is harder, not more diverse in a useful way.
- [K-D-F3] ICM privileged diagnostic (6 blocks, 3,174 non-held-out programs over the true primitives, fresh tapes,
  25 CPU-min; LOG c5f4957d887a).
  - It learned depth-1 in context (d1 0.998) within about 750 steps.
  - From the moment depth-2 programs entered the curriculum, the loss on depth ≥ 2 stayed about 1.46 (chance 1.79)
    for 7,000 steps. d2 0.001, held-out composites ≤ 0.013.
  - Lesson: the failure is not data. Composites of balanced permutive rules give no low-order gradient signal
    (`grad_check.py`: the projected Jacobian through a rule is exactly 0 at uniform neighbours).
- [K-D-F4] cmod smoke test (Mendez-style curriculum soft-modular, EGL module class, 96 CPU-s total;
  `runs/cmod_calib_smoke.json`).
  - d1 0.60, held-out ≈ 0, 0/10 modules aligned ≥ 0.9.
  - Too short to count. Soft structures spread every task over all modules, so no module specialises.
- [K-D-F5] cmod full run (seed 0; 20 CPU-min of training; hard random structure init 3, entropy 0.01;
  `runs/cmod_calib_hard.json`; LOG 5532e1e0e553).
  - Task 1 alone reached train accuracy 0.92. Shared modules were then overwritten by later tasks: final d1 0.198,
    d2 0.004.
  - 0/10 modules aligned (best match about 0.2). Held-out h3 0.002 with EGL-style hard search, 0.004 with psi fit.
  - Lesson: the right module class, the curriculum and the hard test-time search are not enough when structure and
    modules are learned by gradient. The zero-first-order barrier (`grad_check.py`) blocks every module that is not
    last.
