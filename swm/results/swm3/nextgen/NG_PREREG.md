# Next-generation track: pre-registered locked evaluation (written 2026-12-21, before the runs it governs)

**Status.** Exploratory (DEV only).
- VAL_B and VAL_C are not used. Their guards are unchanged.
- No result in this file is confirmatory.

**Locked design.**
- The L1 slow learner, unchanged, plus the fast state of `swm2/ng/fast.py`:
  - Dirichlet posterior around the slow learner's conditioned distribution;
  - feature-kernel retrieval;
  - verified programs only;
  - no near-miss evidence;
  - fixed τ = 0.25, a = 2.0.
- These are the defaults chosen before any search validation. Learned rules are reported separately.
- Code fingerprint: commit `c6be9779`. File hashes (sha256, first 16):

| file | hash |
|---|---|
| `src/swm2/ng/fast.py` | dda951468d8505e8 |
| `src/swm2/ng/prior.py` | 52df41b967b7884e |
| `src/swm2/ws/learner.py` | 4b9dbfc565f9bd92 |
| `src/swm2/ws/program.py` | 7b6e5a62f462a5f6 |
| `experiments/swm3/nextgen/ng_leveld.py` | 818740094fcd931f |

## L1. Level D on EVAL_C (the original WS4 setting, ceiling-aware)

**Setup.**
- Checkpoints: E ∈ {0, 128, 512, 1071} of two experience orders (`L1_main`, `L1_shuf`).
- Practice amounts: K ∈ {0, 4, 8, 16}. Practice comes from the concept's TARGET_STREAM, searched at 20k.
- Queries: the concept's 10 EVAL_C tasks at 5k.

**Arms.**
- `fast`: relevant practice.
- `fast_irrelevant`: another target concept's practice (fixed rotation).
- `fast_perm`: the same practice inputs with permuted outputs (wrong feedback).

**Statistics.**
- **G(E):** the trapezoid area of accuracy over K ∈ [0, 16], divided by 16, minus accuracy at K = 0. This is the
  original WS4 statistic. G(1071) − G(0) is reported as is.
- **T(E, K):** correct(fast) − correct(fast_irrelevant), and correct(fast) − correct(fast_perm).
- **Headroom:** 13 minus correct at K = 0. The 13 are the EVAL_C queries ever correct in any earlier ws run (DEV
  oracle list; analysis only).

**Decision rule.** Improved acquisition is claimed only if all of the following hold:
- T(E, 16) > 0 against both controls in both orders, at E = 1071;
- T(1071, 16) > T(0, 16) in both orders;
- K = 0 is identical to L1. It is by construction, and this is checked.

Otherwise the result is reported as not supported.

**Expectation, stated in advance.** Not supported. The EVAL_C ceiling leaves about 2 tasks of headroom at E1071
(cycle 1b).

## L2. Acquisition of later experience tasks (where headroom exists)

**Setup.**
- Queries: verified experience programs at positions > 512, for each order (127 for main).
- Slow learner: E ∈ {0, 128, 512}.
- Arms: slow only; slow + fast with all earlier memory; slow + fast with recent memory only (positions 512 to the
  query); slow + mismatched retrieval.
- Budgets 1k and 5k.

**Statistics.**
- **V(E):** correct(slow + fast_recent) − correct(slow). This is the value of the same new experience as prior
  experience grows.
- **Learning-to-learn in this sense:** V(512) > V(128) > V(0) in both orders.
- **Relevance effect:** correct(fast) − correct(mismatched) > 0.

**Expectation, stated in advance.** V(E) decreases with E (bits loop, cycle 2a).

## L3. Retention at matched compute

**Setup.**
- Tasks: every task whose selected program was test-correct in the `L1_main` stream at positions ≤ 512.
- Re-solve from E512: slow alone vs slow + fast (all memory before position 513), at each task's needed budget and
  at 5k.
- Measures (reported separately):
  - selected-output test correctness (primary);
  - demonstration consistency;
  - verified-candidate availability.

**Target.** At least 98% of originally correct tasks are still correct. The slow-alone number reproduces the WS5
reference (89% at the needed budget, demonstration-consistency based).

## Reporting

- All arms are reported: per concept, per order and per E, with paired gains and losses.
- No arm is dropped, and no K = 0 depression is allowed.
- Exact two-sided sign tests are reported where n ≥ 10 discordant pairs; otherwise counts only.
- Four concepts remain four concepts: no claim of cross-domain generality from EVAL_C.
