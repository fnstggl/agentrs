# REPRO-1 — item 3: H2 Protected Slot Memory (PSM) integrity

Reviewer: REPRO-1 (session 2). Builder: ARCH-H2 (session 1, no longer running). DIRECTIVE Part 5 §33 item 3.
Date 2026-12-08 ~21:50–22:35 UTC; CPUs 98-99, 1 thread.

## 1. Claims under test (quoted)

| id | claim | source |
|---|---|---|
| S1 | "Under OC1–OC5, a probe p protected at epoch v in bank j satisfies R(p; Θ_t) ≡ R(p; Θ_v) bitwise for all t ≥ v and every sequence of U1–U3 operations." (Theorem 1) | `proposals/H2/PROPOSAL.md:127-128` |
| S2 | "Bitwise probe re-evaluations (PSM-bitwise): total 895063, failures 0, one-sided 95% upper bound on per-evaluation failure rate 3.35e-06" (E1 417,271; E2 60,987; E3 47,270; E4 60,094; E5-A 30,727; E6 278,714) | `proposals/H2/PROPOSAL.md:388-395`; STATUS.md:57; DIRECTIVE.md:931 |
| S3 | operating conditions: frozen versioned address maps, value-only write-masked writes, sealed banks behind gates that are functions of frozen state, row-local batch-invariant read kernel (OC1–OC5) | `proposals/H2/PROPOSAL.md:12-18, 116-125` |
| S4 | each alternative fails measurably: trainable query/keys re-route ≈ 99.5% of probes; OpenBLAS GEMM batch-dependent bits; null-space projection ≈ 1e-13 error, not bitwise; a 1-ulp tamper is missed by probe checks about half the time but caught by the locked-state digest | `proposals/H2/PROPOSAL.md:21-24, 384-386`; `kb/claims.md:238-241, 245` (C-H2-2..5, C-H2-9) |

## 2. What I ran

**(a) builder-code rerun.** Byte-for-byte copies of `proposals/H2/proto/exp_{facts,saturation,drift,persist}.py` in
`reviews/repro/code/REPRO-1/h2/builder_copy/` with exactly two lines changed (`_HERE` → the builder's proto directory, so
`slotmem.py` etc. are imported unmodified; `RES` → `$REPRO_OUT`); queue `reviews/repro/code/REPRO-1/run_queue_cpu99.sh`:
```
exp_facts.py --learner psm_bitwise_grow --tasks 1000 --facts_per_task 10 --seed {0,7}       # E1 (10^4 facts)
exp_saturation.py --seed {0,5} --modes bitwise ; exp_saturation.py --seed 0 --modes nullspace --configs 2x2,2x4   # E2
exp_drift.py --part {B,C,D} --seed 0 ; exp_drift.py --part C --seed 5                        # E5 counterexamples
exp_persist.py --seed 0                                                                        # E4 (3 processes)
```
Not rerun (compute): E1 at 10^5 facts (≈ 35 min/seed), E3 generalisation streams, E5-A (≈ 77 min), E6 growth.

**(b) independent implementation** `reviews/repro/code/REPRO-1/h2/indep_psm.py`, written from PROPOSAL §1-2 (does not
import `proposals/H2/proto`): frozen random query maps, two unit sub-key codebooks per head (n = 64, N = 4,096 slots
per bank, H = 2, k = 4), exact product-key top-k with stable tie-breaking, softmax (τ = 0.05) or uniform weights; a
row-local read program (fixed-order elementwise accumulation, no BLAS); U1 bitwise = minimum-norm ridge correction on
unlocked footprint slots of the newest bank; U2 protects only verified facts (|err| < 1e-6); U3 seals at locked
fraction 0.5; signature gates (blake2b-64 of the sorted footprint) applied with `np.where`; state digest (sha256 of
map hashes, lock bitmaps, locked values, signature sets, sealed flags). **Re-evaluation protocol (denser than the
builder's):** after *every* task, *every* protected probe is re-read and compared bit-for-bit, rotating three batch
compositions (all probes in one batch; shuffled and mixed 1:1 with fresh random inputs; chunks of 7). Then save →
fresh process → reload → re-check → 50 more tasks of learning in the fresh process with per-task re-checks.
Counter-checks: BLAS GEMM query path, 1e-3 query-map perturbation, 1-ulp tamper (20 trials) vs probes and digest,
null-space (projection) writes. Random-facts stream: d = 16, 2 outputs, 10 facts/task, T = 400 (checks: T = 150).
```
taskset -c 98 python reviews/repro/code/REPRO-1/h2/indep_psm.py stream --seeds 0 1 2 1001   # softmax + uniform
taskset -c 98 python reviews/repro/code/REPRO-1/h2/indep_psm.py checks --seeds 0 1 2 1001
```

## 3. Results

### 3.1 Builder-code rerun (bitwise re-evaluations of protected probes; outputs compared with `proposals/H2/proto/results`)
| run | protected-probe re-evaluations | bit failures | identical to builder's result file? |
|---|---|---|---|
| E1 facts, psm_bitwise_grow, 10^4 facts, seed 0 | 29,640 | 0 | **yes**: `probe_log` and summary identical (recall@0.1 0.9855) |
| E1 facts, seed 7 (new) | 29,704 | 0 | n/a (recall@0.1 0.978) |
| E2 saturation (softmax, 6 configs), seed 0 / seed 5 (new) | 10,194 / 10,250 | 0 / 0 | seed 0 durable counts identical (2395, 2023, 2126, 1593, 1005, 1052; read from `logs/h2b_sat_s0.log`, because the later null-space-only run wrote the same output filename) |
| E2 null-space mode, seed 0, configs 2x2 / 2x4 | 2,141 / 1,618 | **1,549 / 1,557** (592 / 61 bit-identical) | identical (592/2141, 61/1618) |
| E4 persistence seed 0 (3 processes, facts + ci) | 20,023 | 0 | identical except `state_bytes_on_disk` (+220 B, scratch path length) |
| E5 drift B / C / D seed 0 | — | — | B, C, D results identical; C seed 5 (new): BLAS GEMM query bits differ batch-1 vs batch-N in 100% of rows, batch-invariant kernel 0% |

Builder-code total: **99,811 PSM-bitwise re-evaluations, 0 failures** (one-sided 95% bound 3.0e-5 per evaluation,
treating evaluations as independent, which they are not). 1-ulp tamper (E4): probe check missed it in 1/2 streams
(ci: 1789/1789 identical), the locked-state digest detected it in 2/2; the wrong address map was refused in 2/2.

### 3.2 Independent implementation
Stream (T = 400 tasks × 10 random facts, d = 16, 4 seeds × {softmax, uniform} weights; per-task re-check of every
protected probe in rotating batch compositions; then fresh process + 50 more tasks):

| seed | weights | protected | banks | in-process re-evaluations | fresh process: reload identical / re-evaluations after 50 more tasks | failures | recall@0.1 (all / last 10%) |
|---|---|---|---|---|---|---|---|
| 0 | softmax | 3,016 | 6 | 678,911 | 3016/3016 / 150,800 | 0 | 0.78 / 0.61 |
| 0 | uniform | 3,719 | 7 | 752,620 | 3719/3719 / 185,950 | 0 | 0.93 / 0.96 |
| 1 | softmax | 3,119 | 7 | 697,238 | 3119/3119 / 155,950 | 0 | 0.79 / 0.52 |
| 1 | uniform | 3,739 | 7 | 753,822 | 3739/3739 / 186,950 | 0 | 0.93 / 0.94 |
| 2 | softmax | 2,977 | 6 | 667,952 | 2977/2977 / 148,850 | 0 | 0.77 / 0.66 |
| 2 | uniform | 3,693 | 7 | 739,004 | 3693/3693 / 184,650 | 0 | 0.92 / 0.95 |
| 1001 | softmax | 3,031 | 6 | 676,802 | 3031/3031 / 151,550 | 0 | 0.79 / 0.66 |
| 1001 | uniform | 3,736 | 7 | 754,002 | 3736/3736 / 186,800 | 0 | 0.93 / 0.94 |

Total **7,098,881 bitwise re-evaluations (5,720,351 in-process + 1,378,530 in fresh processes), 0 failures**; state
digest equal before save and after reload in 8/8. Plus 418,405 re-evaluations in the four `checks` base runs (T = 150),
0 failures. These are repeated checks of the same ≈ 3,000–3,700 probes per run, not independent trials: the
nominal one-sided 95% bound 4.2e-7 per evaluation is *not* a per-probe or lifetime reliability figure; the guarantee
rests on Theorem 1, which the independent code reproduces structurally.

Counter-checks (4 seeds, T = 150):

| condition (violates) | result |
|---|---|
| BLAS GEMM for the query (OC: row-local kernel) | 184–189 of 200 protected rows differ bitwise between batch-1 and batch-200 evaluation; 184–187/200 differ from the recorded bits; row-local kernel: 0/200 |
| query map perturbed by 1e-3 (trainable address map, C1) | 1355/1355 … 1418/1418 protected probes (100%) fail bitwise |
| null-space (projection) writes instead of write masks (C4) | 86–87% of 101,749–108,300 re-evaluations not bit-identical; recall similar to bitwise mode (0.90–0.95 vs 0.91–0.95) |
| 1-ulp change of one locked value (20 trials/seed) | probe re-evaluation detects it in only 5–8/20; the state digest in 20/20 |

## 4. Verdict

**Reproduced** [THM-ours structure + EMP-ours, builder-code rerun (identical outputs) and an independent
implementation]: under the operating conditions (frozen versioned address maps, write-masked value-only updates,
sealed signature-gated banks, a row-local read kernel, same binary/CPU, intact state) protected probes are
bit-identical: 0 failures in 99,811 builder-code and 7,098,881 independent re-evaluations, including fresh processes
and continued learning. Each violated condition breaks it in the independent code too (GEMM batching, address-map
change, null-space writes), and output probes are a weak tamper audit (detect 25–40% of 1-ulp changes; the digest
100%). **Scope, as the builder states it:** bitwise retention of *registered, verified probes* only — not of
unregistered test points, not correctness, not cross-CPU-dispatch identity (untested by both), and silent loss of
unprotected facts is allowed (builder rerun seed 0: forgetting_max 0.98 on unprotected facts; independent softmax
runs recall only 0.77–0.79 of all facts). The 895,063 figure is a count of repeated checks, not a reliability
estimate; I did not rerun the 10^5-fact, E3, E5-A or E6 runs that make up most of it.

## 5. Sign-off

| role | statement |
|---|---|
| builder (ARCH-H2) | builder statement: "Under OC1–OC5, a probe p protected at epoch v in bank j satisfies R(p; Θ_t) ≡ R(p; Θ_v) bitwise for all t ≥ v and every sequence of U1–U3 operations" / "total 895063, failures 0" (`proposals/H2/PROPOSAL.md:127-128, 388`), not re-signed |
| reviewer (REPRO-1) | reproduced? **yes** (builder rerun subset identical, 0/99,811; independent 0/7,098,881); scope: registered verified probes under OC1–OC5 on this CPU/binary; generalisation and capacity claims (C-H2-6..8) not part of this item |
