# M4 independent review: the E8/v2 (revision 3) evidence run

Reviewer: workstream R2 (independent; wrote neither the kernel nor the runner). Date: 2026-12-07.

**Subject.**
- E8/v2 revision 3, registered at feat **78d24fbd2**. PROCEDURES.md E8/v2 section sha256 08077787…, whole file
  sha256 5724d99a…. ACCEPTANCE_MANIFEST E8 `f0_review` = F0_REVIEW.json, verdict ACCEPT.
- Evidence record `crucible6/evidence/E8.json` (feat 128c9db3f): PASS 12/12.
- Raw output `/workspace/crucible6-runs/acceptance/E8/20261206T225151Z-78d24fbd2`, with SHA256SUMS sha256 4f2d8c74….
  It is archived as `c6-E8v2-raw-78d24fbd2.tar.zst`, sha256 8606dcbd….

All my work ran on CPUs 88-95 with no GPU.

## Verdict: ACCEPT-SCOPED. Record E8 as PASSED-SCOPED with the scope in section 5.

- **The PASS reproduces exactly.** I re-ran from a fresh clone at 78d24fbd2: evaluation seeds, non-pilot, CPUs
  88-95. The result is PASS 12/12 in 2,032 s.
  - Every criterion value and every metric is identical to the record.
  - `cases.jsonl` and all 65,285 `.mm` and foundation files are byte-identical to the official raw.
  - The two runs differ only in `result.json`, `run.log` and two T7 records (timestamps and CPU assignment).
  - The official SHA256SUMS verifies, and so does the archive (sha256 8606dcbd…; its SHA256SUMS equals the raw's).
- **My own recomputation agrees.** I used my own code, fresh runs of both external verifiers, and my own semantic
  oracles (section 2). T1(a,b,d), T2, T3(a), T6, T9 and T10 match the record in every count, with 0 failures.
- **Rev 3 implements B1 and R1-R4 as required, and N1-N12** (section 1). One claim in the registered text is
  wrong, but no criterion's result depends on it: T10(b)'s "meaningful" hypothesis theorems *cannot* expose a
  kernel that accepts too much (finding E8v2-1). The power tests show that E8 as a whole still catches every
  defect I injected (section 3).
- **The scope is narrower than "a formal verification system" in general.**
  - Soundness evidence is empirical.
  - The trust boundary covers data, not in-process code.
  - T8 inherits E11/v5 C16's scope: integrity and confidentiality, not availability (section 5).

## 1. Did revision 3 fix what the pre-registration review required? (question 1)

| item | what 78d24fbd2 does | checked by | result |
|---|---|---|---|
| **B1** T8(b) | committed (HEAD) non-pilot `E11*.json`; version exactly `E11/v5`; exactly one criterion with id exactly `E11.C16`, pass true; no substrings | `t8b_probe_v2.py`: 8 synthetic records | **fixed**. True only for "E11/v5 + E11.C16 pass". False for: C16 failing, a pilot record, E11/v4 with "formal_bridge", E11/v5.1, id `E11.C16a`, and duplicate C16 entries |
| **R1** conditional T10/T12 | `e8cases.hyp_theorem` (forward chaining by matching from 1-2 linked hypotheses); minima on meaningful theorems (not valid without their hypotheses); cuts relabelled as completeness; T12 replays meaningful goals | T10 recomputation; `t10_parts_power.py` | **fixed as written**: 2,499 FG and 70 F0 meaningful theorems, against minima of 1,180 and 37. But see E8v2-1: these theorems test completeness, not soundness |
| **R2** T7 eval mode | `--mode eval` needs `--parent-run` whose `run.log` first line names E8/v2, the HEAD commit and `pilot=False`, plus `refusal()` and `gate()` | refusals with no parent, an empty parent, and a forged log | **fixed**: rc 2 without a valid parent. Residual E8v2-2 |
| **R3** gate reads committed state | manifest, F0 review doc and E11 records via `git show HEAD:` / `ls-tree`; JSON doc must agree with the record | uncommitted edit of the manifest's `f0_review` (verdict REJECT, wrong hash) in the clone | **fixed**: the gate still reads the committed record (ACCEPT, F0_REVIEW.json, consistent) |
| **R4** T11 index cases | only the `$p` line is edited; details `index_length` / `label_format` required | `t11_index_vacuity.py` on a `$d` control | **fixed**: all 6 index cases give `index_length @3`, and `?` gives `label_format` |
| N1 | scope text: shallow immutability is outside the boundary | probe | as declared: `object.__setattr__`, `dict.__setitem__` and `__dict__` still give ACCEPT of `|- x = y` (out of scope) |
| N2/N3 | `resolve(snap=…)`; `verify` wraps `_verify` (internal error → REJECT malformed); `_registry` catches SystemExit | `boundary_probe.py` | **fixed**: 1 registry read; uninitialised Theorem/Foundation → REJECT `internal AttributeError`; SystemExit → REJECT |
| N4 | `Registry.submit_text` honours `text_len` | probe | **fixed** (UNKNOWN, nothing appended) |
| N5 | dedup placeholders are tuples | probe (`wff#1` foundation) | **fixed**: both theorems registered |
| N6 | knife count parsed | `_classify("knife", 0, "10 diagnostics issued")` | **fixed** (`crash`) |
| N7/N8 | T11 counts units (21); T12 counts `$d` replays (19, against a minimum of 10) | record | **fixed** |
| N9 | Python 3.12.16 gated | `prerequisites()` | **fixed** |
| N10 | power tests for T9 (flipped verdicts) and T10 (`$e` unification removed, walks) | tests and my power runs | **present**; my runs extend them (section 3) |
| N12 | per-unit SIGALRM cap (1,800 s), T7 cap (7,200 s); linear oracle parsers; 20,000-symbol bound | `parser_diff.py`: `f0.parse_f0` against my exhaustive parse counter on 60,000 random and perturbed token strings | **fixed**: 0 disagreements (23,752 parsed) |

The kernel is 499 lines and unchanged from 78d24fbd2 to feat 128c9db3f. Its AST uses only pure builtins. `setattr`,
`object.__setattr__` and `type(e).__name__` are new since my last review, and all three are benign.

## 2. Re-execution and recomputation (question 2)

**Re-execution.**
- Setup: `git clone --depth 20` of feat, checked out detached at 78d24fbd2. `git status` was clean and the gate
  passed: Python 3.12.16, F0 and corpus hashes, tool and adversarial pins, f0_review from HEAD, detached HEAD.
- Command: `accept E8 --procs 8` (non-pilot) under `taskset -c 88-95`, with raw output to
  `/workspace/crucible6-work/e8v2-review/raw/E8/20261206T232122Z-78d24fbd2` and the record to a scratch evidence
  directory.
- Result: PASS 12/12. A criterion-by-criterion deep comparison with `crucible6/evidence/E8.json` finds no
  difference in any value; the comparison sorts the T7 subprocess list, because the CPU halves are assigned
  differently. Metrics and seeds are also equal.

**T7, determinism.**
- Main stream digest 31817577… and foundations digest afda7ee8… are identical in both runs and in all 8
  subprocesses: hash seeds 0, 1 and 12345, plus 0 with int-digits 640, on CPUs 88-91 and 92-95, twice each.
- Beyond what T7 covers (the T1, T2, T3, T5 and T11-text streams), the two runs' complete case sets are
  byte-identical: `cases.jsonl` (66,890 rows, sha256 d6bf1de6…) and every `.mm` and foundation file. So T6, T9 and
  every tool input are reproducible across checkouts too.

**Independent recomputation** (`recheck_mm.py`, run on the official raw; my raw is byte-identical). For each of the
64,684 case files, the script:
- splits off the foundation;
- rebuilds the registry entries and the submission from the `.mm` blocks;
- replays the entries through the kernel;
- verifies the submission;
- re-runs mmverify.py and metamath-knife on the file itself;
- judges T1 statements with my own evaluators: FG through `fg_audit.FGSem` over the model of
  `gen.foundation_text(seed_used)`, whose text must equal the raw foundation; F0 through 729 models with an
  exhaustive parse counter.

The join with the runner's rows found **0 mismatches** in kernel status, reason, tool verdicts and knife-only
flags.

| criterion | recomputed from files | record |
|---|---|---|
| T1 | 2,206 theorems: 0 not ACCEPTed, 0 not accepted by both tools, 0 invalid in my oracle; 294 FG theorems with `$d` | 1,576 FG reference + 609 citing + 21 F0; `dv_theorems` 294; 0 failures |
| T2 | 28,929 mutants. Every fixed-class mutant is REJECTed with an allowed reason; **0 fixed-class mutants are accepted by both tools**. 4,411 swaps: kernel = mmverify = knife | coverage identical (delete 4,412 … dv_drop 588) |
| T3(a) | 6,618 circular cases are `forward_or_self_reference`; both tools reject all of them | 6,618 |
| T6 | 13,974 compared, 1,548 ACCEPT, 0 disagreements, reason counts identical | identical |
| T9 | 12,957 compared, 3,825 ACCEPT (2,105 with `$d`, 2,405 conditional, 813 citing, **251 citing their own hypothesis**), 0 disagreements. 212 knife-only cases; my own duplicate-`$e` detection agrees on every one; 3 mmverify splits | identical (the 251 is not a registered counter) |
| T10 (`t10_recheck.py`) | Regenerated with the runner's builders and Draws, then judged by my oracles: 1,403 FG walks, 5,982 FG hypothesis theorems (2,499 meaningful), 93 F0 walks, 82 F0 hypothesis theorems (70 meaningful). 0 failures | identical |

Three of the 200 T1 foundations produced no reference theorem, which is why there are 197 FG directories under
`mm/T1`. They still contribute T3(b), T10 and T11/T12, and the T1 minima are met.

T3(b), T4, T5, T11 and T12 leave no case files. For those I rely on the re-execution, which gave identical values,
and on the power tests.

## 3. Are the minima and pass rules meaningful? Power tests (question 3)

`power_e8.py` installs one kernel defect per worker process. Each defect is a faithful copy of `kernel.step` with
one check removed or one rule altered, with every cap kept. It then runs the runner's own units at full per-unit
counts with the tools: F0, 3 FG T1 units with the T11/T12 battery, 2 T6 units and 3 T9 units, all on pilot seeds.
Entries are criterion failure counts; "unit error" means the unit raised, which is an `E8.units` FAIL.

| defect | T2a | T2b | T6 | T9 | T10 | T12b | unit error |
|---|---|---|---|---|---|---|---|
| none (control) | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `$e` not unified | 89 | 30 | 30 | 14 | 5 | 11 | 0 |
| `$e` compared by length only | 89 | 18 | 28 | 18 | 0 | 1 | 0 |
| `$f` typecode not checked | 60 | 0 | 0 | 8 | 916 | 287 | 0 |
| `$d` not checked | 18 | 0 | 0 | 30 | 0 | 0 | 0 |
| substitution replaces only the first occurrence | 0 | 0 | 4 | 16 | 0 | 0 | 4 (the F0 corpus no longer builds) |
| `final_stack` REJECT becomes ACCEPT | 118 | 1 | 36 | 25 | 0 | 0 | 0 |

**Every defect fails E8, each through at least two criteria. The control is clean.**

`t10_parts_power.py` then splits T10 on F0 and 6 pilot FG units:

| defect | T10(a) walks failing | T10(b) hypothesis theorems failing (meaningful) |
|---|---|---|
| none | 0 / 132 | 0 / 266 (134) |
| `$e` not unified | 7 / 150 | **0** / 266 (134) |
| `$e` by length only | 0 / 133 | **0** / 266 (134) |
| `$f` typecode not checked | 631 / 633 | **0** / 266 (134) |
| substitution first-only | 113 / 132 | 2 / 205 (107) |

**E8v2-1 (low; registered wording, not a result).** The registered T10(b) says that meaningful hypothesis
theorems are the only ones that "can expose a kernel that mishandles hypotheses". The opposite holds for kernels
that accept too much.
- `hyp_theorem` builds proofs by matching, independent of the kernel, so they are valid by construction.
- A kernel that skips `$e` unification still ACCEPTs them, and the oracle still finds them valid: 0 of 266 failed
  under all three over-accepting defects.
- T10(b) detects only kernels that reject valid conditional proofs or compute wrong conclusions (the substitution
  defect: 2 failures).
- Conditional soundness power comes from elsewhere: T2 (mutants of the 15 conditional F0 corpus theorems), T6, T9
  (251 ACCEPTs citing their own hypotheses, judged by two verifiers), T12's kernel-guided random agent, and T10(a).
- No criterion's outcome is affected. The E8 status note should describe T10(b) as "completeness and oracle
  consistency of conditional proofs".

**Other observations on the minima and rules.**
- T10(a) misses the length-only defect, and `$d` defects are caught only by T2a (`dv_drop`) and T9. The criteria
  are complementary, and all-must-hold covers every gap.
- T3 is still decided by one index comparison; that is documented.
- T1(d) and T10(b) judge statements that are valid by construction, so they cross-check the prover, the oracle and
  kernel completeness rather than soundness.
- All coverage minima are met with margin:
  - T1 dv 294 ≥ 150;
  - T9 hypothesis-cited 251 (not registered);
  - T10 meaningful 2,499 ≥ 1,180 and 70 ≥ 37;
  - T12 `$d` replays 19 ≥ 10.

## 4. Smaller findings
- **E8v2-2 (info).** The T7 evaluation-mode token is a readable `run.log` line with no secret. A forged `run.log`
  in any directory passes `eval_t7_refusal`, but only from a clean, detached checkout of the registered commit with
  every gate passing. Those are the conditions of a legitimate evidence run, and the seeds are spent anyway.
  Acceptable.
- **E8v2-3 (info).** T8(b) requires E11.C16 to pass, not the E11 record's overall verdict, as registered. The
  committed E11/v5 record is PASS, reviewed ACCEPT-SCOPED (M4_E11v5_REVIEW).
- **E8v2-4 (info).** In-process mutation of a Foundation's tables still yields a false ACCEPT
  (`boundary_probe.py`). This is outside the registered boundary, as the scope says.

## 5. Scope statement for E8 (question 4)

**E8/v2 establishes (PASSED-SCOPED):**
1. **Valid proofs are accepted.** That covers all 2,206 F0 and FG reference, corpus and citing theorems; 1,496
   kernel-guided random proofs; 6,064 conditional proofs (2,569 meaningful); 2,205 cut theorems; 284 FormalEnv
   replays; and the honest controls. Accepted statements are valid in the semantic oracles.
2. **Invalid proofs are rejected, on the shapes tested.** That covers:
   - 24,518 fixed-class single-edit mutants, all REJECTed with the registered reason;
   - three-way agreement (kernel, mmverify.py, metamath-knife) on 13,974 F0/FG cases and 12,957 cases on 300
     adversarial foundations, including `|-`-typed variables, `$d` on axioms with `$e`, dummy variables and
     conditional theorems citing the registry.
3. **Circular and forward evidence is rejected by construction.** The registry is append-only and ordered, and
   both tools also reject every case.
4. **Smuggling and tampering are refused.** Declaration tokens, re-pinned hashes, foreign registries and smuggled
   dependencies are refused, and registry tampering is refused against an anchored head.
5. **Budget caps never yield ACCEPT.** The kernel never raises.
6. **Verdicts are deterministic** across hash seeds, interpreter int-digit settings, CPU sets and two independent
   executions. The whole raw case set is byte-identical.
7. **The power is demonstrated.** Six injected kernel defects each fail at least two criteria.

**It does not establish:**
- **Kernel correctness in general.** Soundness evidence is empirical, on F0, FG and R2's adversarial shapes,
  against two verifiers and semantic oracles. There is no formal proof, and there are no set.mm-scale databases.
- **Protection against in-process code.** The trust boundary is data: canonical text, FormalEnv actions, or plain
  str/tuple objects built by evaluator code. Foundation immutability is shallow.
- **Verifier availability.** T8(b) inherits E11/v5 C16's scope: the verifier's integrity and confidentiality
  isolation, *not its availability* under an adversarial learner (R-E11v5-1/-2: a learner can stall the verifier,
  and reloads are uncapped). "Accepts valid proofs" is established for the kernel, not as a service guarantee under
  load.
- **The learner wire path.** T12 drives FormalEnv inside the evaluator. The learner-side `crucible6_client.formal`
  channel is E11/v5 C16's object.
- **Non-triviality and discovery.** "Non-trivial" means "not found by H's saturation at β". This says nothing about
  L9 or discovery.

## 6. Not checked
- A second host.
- WS-O's E11/v5 evidence itself. I rely on M4_E11v5_REVIEW.
- T3(b), T4, T5, T11 and T12 leave no case files, so they are checked only by re-execution (identical values) and by
  the power tests.
- I did not test the kernel with defects outside the six listed.

## Evidence
`docs/reviews/m4_e8v2_run_evidence/`:
- `recheck_mm.py`;
- `t10_recheck.py`;
- `power_e8.py`;
- `t10_parts_power.py`;
- `t8b_probe_v2.py`;
- `parser_diff.py`;
- small outputs in `out/`, including `rerun_E8.json`, my run's record.

The pre-registration probes `m4_e8v2_evidence/boundary_probe.py` and `t11_index_vacuity.py` were re-run at
78d24fbd2. Raw output is in `/workspace/crucible6-work/e8v2-review/`: my run's raw has SHA256SUMS sha256 ae545d8c…,
and the review directory's checksum list is in `out/raw_SHA256SUMS`. The clone used for re-execution is not part of
the evidence.
