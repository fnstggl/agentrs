# M4 independent review: crucible6.formal (kernel, F0, FG, registry) before E8/v1 counts

Reviewer: workstream R2 (independent, skeptical; did not write this code). Date: 2026-12-06.
Subject: `crucible6/src/crucible6/formal/` at feat/crucible-6-universe **bf85278c1** (kernel.py 449 lines, F0 sha256
935dc5ae…, corpus text sha256 4b3f7356…), contract v4 section 5 with rulings N7-N10 and N16, docs/status/H.json,
docs/research/M4_FORMAL_SYSTEMS.md, evidence/PROCEDURES.md E8/v1 (T1-T8), tests/test_formal_*.py.
Reference verifiers: mmverify.py 63a2aa3 (sha256 a1586636…) and metamath-knife v0.3.9 (binary sha256 99c0c56a…),
both re-hashed before use.

## Verdict: ACCEPT-SCOPED

- **F0 (the N8 review): ACCEPT.** F0 is a correct and consistent axiomatisation of what it claims. All 9 `|-` axioms
  are sound as local rules in 729 models (two-valued wffs; every interpretation of 0, f, g on 1- and 2-element
  domains; 600 random ones on 3- and 4-element domains). The grammar is unambiguous: every axiom and corpus statement
  has exactly one parse under an independent parse counter. All 21 corpus theorems (6 unconditional, 15 conditional)
  are valid, and the kernel and both external tools ACCEPT them.
- **No false ACCEPT was found through the submission channels.** These are canonical c6thm/1 text
  (`verify_text`, `Registry.submit_text`) and FormalEnv actions. The evidence:
  - 43,229 differential cases on 1,000 adversarial foundations. The kernel ACCEPTed 12,863 of them: 7,007 with
    `$d`, 2,674 citing registry entries, and 3,699 in foundations that have a variable of typecode `|-`. There were
    0 cases where the kernel ACCEPTs and a tool rejects, and 0 where the kernel REJECTs and both tools accept.
  - 34,837 kernel-ACCEPTed theorems on 64 FG foundations, all true in the drawn model.
  - A 71-case targeted battery.
  - H's own differential, reproduced on 40 fresh foundations: 5,947 cases, 0 disagreements.
- **The kernel does ACCEPT false statements through its Python object API (R2-F1, medium).** A `Theorem` whose
  statement is a tuple subclass, or whose symbols are str subclasses with permissive equality, is ACCEPTed as
  `|- ph`. A `Foundation` object edited after hashing does the same. `Registry.submit` then appends the false entry,
  and an honest text submission citing it proves `|- x = y`. This needs code running in the evaluator process, so it
  is outside the learner channels of T8. But the trusted file should not depend on its caller's types. The fix is a
  few lines.
- **The kernel is not total or deterministic on all text input (R2-F2, medium).** The submission
  `thm.<5000 digits>` makes `verify_text` raise ValueError under Python's default `int_max_str_digits`. With
  `PYTHONINTMAXSTRDIGITS=0`, the same bytes give REJECT. No submission found this way is ever ACCEPTed.
- **The kernel's work is not bounded by its budget (R2-F11, medium).** `parse_theorem` is quadratic in the number
  of `$e` and `$d` lines, and that number is not capped. 20,000 hypotheses (300 kB) take 3.4 s to parse, and
  100,000 (1.6 MB) took more than 180 s.
- **FG is consistent and non-trivial by construction, as claimed.** This was checked independently on 64
  foundations.
- **"Trivial" (H's lifted saturation) under-approximates "has a kernel proof within beta" (R2-F7).** One
  counterexample: a 199-step proof is classified non-trivial at beta = 200. "Trivial" is also measured on concrete
  statements, so padded instances of trivial schemas count as non-trivial (R2-F8, an L9 concern).
- **E8/v1 is adequate only for a narrow claim.** It covers F0/FG submissions entering as text, judged against two
  verifiers and single-edit mutants. It does not exercise the learner channel (FormalEnv), adversarial foundation
  shapes, the object API, registry tampering, or semantic checks of conditional theorems (section 5).

**Conditions for E8/v1 evidence to count (scoped):**
1. Fix R2-F1, R2-F2, R2-F3 and R2-F11 before the evidence run. This flips the eight strict-xfail tests in
   tests/test_review_formal_kernel.py. A candidate patch is in
   `m4_formal_evidence/suggested_kernel_fix.diff`. It brings kernel.py to 470 lines, all 85 formal tests pass, and
   with it applied all eight review tests pass under `--runxfail`. On the patched kernel the targeted battery
   drops from 15 to 5 flagged cases, and the remaining 5 are registry-level (R2-F4 to R2-F6).
2. The E8 runner (not written yet) must count any exception, tool crash or timeout as a FAIL of the case, never as a
   skip. R reviews the runner before the run.
3. E8.json carries these scope statements:
   - the trusted input is canonical text, or Theorem objects of plain str/tuple built by evaluator code;
   - soundness evidence is empirical, on F0, FG, the R2 adversarial foundations and the semantic oracles of this
     review;
   - "non-trivial" means "not found by H's saturation at beta" (R2-F7).

## 1. What was run (all on CPUs 48-55, `CUDA_VISIBLE_DEVICES=`, venv python 3.12.16)

Scripts are in `docs/reviews/m4_formal_evidence/`, with small outputs in its `out/` subdirectory. Raw outputs are in
`/workspace/crucible6-work/formal-review/`. Its SHA256SUMS covers all 75 files there (sha256 235039d3…; copy at
`out/raw_SHA256SUMS`). Seeds are 7,700,000+ (adversarial foundations), 9,940,000+, 9,950,000+,
9,960,000+ and 9,970,000+. The registered E8 seeds (8,300,000+ and 8,400,000+) were never used.

| script | what it does | result |
|---|---|---|
| `weird_diff.py` | Differential kernel vs mmverify vs knife on 1,000 random canonical *adversarial* foundations (see §2.2). Cases come from an independent string-level forward prover, a kernel-guided walk, mutations ($d drop/add, statement, swap/delete/duplicate, $e permutation) and random label sequences. | 43,229 cases, 12,863 kernel ACCEPT; 43,210 agree; **0 kernel-only ACCEPT, 0 kernel-only REJECT**; 18 tool splits (R2-F9); 1 UNKNOWN |
| `scripts/formal_difftest.py` (H's harness) | Reproduction on seeds 9,940,000+i, i < 40, plus F0 | 5,947 cases, 635 ACCEPT, 0 disagreements, 0 reason-class violations in 3,759 fixed-class mutants, 537/537 circular rejected |
| `adv_kernel.py` | 71 targeted cases (text channel, object API, budgets, `$d`, typecodes, hypotheses, registry, env, determinism) | 15 flagged on bf85278c1; 5 with the suggested patch (all registry-level); see §2.3 |
| `f0_semantics.py` | Independent parser and evaluator for F0, 729 models, parse counting, corpus also run on both tools | all axioms and all 21 corpus theorems valid and unambiguous; 7 non-theorems have counter-models |
| `fg_audit.py` | Independent prefix parser and evaluator for FG in the drawn model M, on 64 foundations (9,960,000+i) | 0 invalid axioms (equations, `$d` equations, Horn, equality, congruence), 0 ambiguous, all carriers >= 2; 34,837 kernel-ACCEPTed independent theorems and 252 reference theorems all true in M |
| `trivial_audit.py`, `trivial_counterexample.py` | Completeness of `provers.Saturation`: a Pareto-front variant, a 6-extra-variables-per-sort variant, and instance sampling (F0 and 32 FG) | 0/256 reference theorems become trivial; 8/12,888 sampled instances have cheaper proofs, 1 of which crosses beta (R2-F7); padding (R2-F8) |
| `env_fuzz.py` | Random agents through FormalEnv (F0 plus 7 FG), then reverify, dumps/loads and the semantic oracle | 268 entries, 0 reverify failures, 110/110 unconditional entries true in the model |
| `isolation_audit.py` | AST inventory of kernel.py and the modules loaded when it is imported | see §6 |
| `tests/test_review_formal_kernel.py` | 8 strict-xfail regression tests (R2-F1/F2/F3/F11) | 8 xfailed on bf85278c1; 8 pass with the suggested patch (`--runxfail`) |

## 2. Kernel soundness (question 1)

### 2.1 Reading
I read all 449 lines of kernel.py. The stack machine matches Metamath semantics in each of the following.
- **Mandatory frame.** It contains the `$f` for the variables of the `$e` hypotheses and the conclusion, in global
  `$f` order (= `$v` order), followed by the `$e` hypotheses in order. `$d` pairs are restricted to mandatory
  variables, and for a registry citation the frame is rebuilt from the entry.
- **`$f` slots.** A typecode equality check is followed by `sub[v] = entry[1:]`. Every stack entry has at least 2
  symbols by induction, so no substitution is empty.
- **`$e` slots.** They are matched exactly after substitution, with a length precheck.
- **`$d`.** For each frame pair (x, y), with a in vars(sub x) and b in vars(sub y), it requires a != b and
  (a, b) in the submission's own `$d` set. This includes dummy variables, whose pairs drop out of the frame when the
  theorem is cited, as in Metamath.
- **Final check.** Exactly one stack entry, equal to the statement.
- **Citations.** `thm.k` needs k < len(registry). The registry is append-only and ordered, so the citation graph is
  a DAG.
- **Verdicts.** No path reaches ACCEPT after a cap is exceeded, and every step count is an exact integer.

I found no semantic defect in this logic. All the defects found are at the boundary: input types, integer parsing
and parse complexity.

### 2.2 Adversarial foundations (differential)
The registered T6 uses only gen.foundation (FG) databases and F0. Their single grammar shape never exercises:
- string-level, non-grammatical axioms;
- a variable whose typecode is `|-`, so that provable statements substitute it;
- `$e` hypotheses with variables absent from the conclusion, or with non-`|-` typecodes;
- `$d` on axioms that have `$e`, and conditional theorems that carry `$d`;
- a binder with `$d` side conditions and dummy variables, as in a predicate-calculus core.

`weird_diff.py` draws such canonical foundations. In 70% of them it adds a small predicate-calculus core
(implication, modus ponens, generalisation, an `ax-5`-like `$d` axiom) so that proofs get deep. Accepted proofs
reach 126 labels, and 1,028 of them have 50 or more. 7,938 of the ACCEPTs are conditional (they declare their own
`$e`; 591 proofs cite them), and 1,376 combine `$d` with registry citations.

Every case is a full `.mm` file, translated by `formal.mmdiff.to_mm`. The kernel, mmverify and knife agree on all
43,229 cases except 18. In those 18, mmverify alone rejects a valid database because it keys `$e` hypotheses by
their statement (R2-F9), while the kernel and knife ACCEPT.

### 2.3 Targeted battery (`adv_kernel.py`, 71 cases)
- **Tokenisation and text format.** Every one of these is REJECT malformed (or a correct dynamic REJECT):
  - line and token separators: CRLF, tab, vertical tab, form feed, NUL, double, leading or trailing space,
    blank line, missing final newline;
  - non-ASCII input: BOM, a Cyrillic homoglyph;
  - Metamath keywords: `$(`, `$[ $]`, `$t`, a duplicated `$=`, `$.` inside the proof, `$e` after `$p`, `$d` after
    `$e`;
  - bad `$d` lines: `$d x x`, `$d y x`, a duplicated `$d`, `$d` with a constant;
  - bad header: upper-case hash, short hash, `c6thm/2`;
  - bad proofs and statements: a compressed proof, `?`, an empty `$e`, a statement that is only a typecode;
  - smuggled declarations: `$a`, `$v`, `$c`;
  - bad labels: `thm.00`, `thm.-1`, `thm.0x0`, and the inactive `mp.1`.

  The proof_len and expr_len caps give UNKNOWN. A 4,000,000-label proof (12 MB) is refused as UNKNOWN in 1.4 s.
  **Exceptions:**
  - a `thm.` or `h.` index with more than 4,300 digits raises ValueError (R2-F2);
  - many `$e` or `$d` lines take quadratic time before any cap applies (R2-F11).
- **Semantics.** All of these behave correctly: a `$d` pair given the same variable, a missing pair, a declared pair,
  substituted terms that share a variable, a pair needed only through a substituted term, a term variable used as a
  wff, a variable as the statement typecode, hypothesis order, a hypothesis that equals the conclusion (ACCEPT,
  conditional) and `h.<out of range>`.
- **Object API.**
  - False ACCEPT through tuple subclasses, str subclasses and an edited Foundation (R2-F1).
  - NaN budgets disable every cap (R2-F3).
  - A malformed registry object raises instead of giving a verdict (R2-F3).
  - A forged RegistryView entry whose deps are all foundation labels is ACCEPTed. This is by design: entries are
    trusted, and only `Registry.loads` replay and `reverify` protect against it. The forged entry is not caught by
    E8 T4(c), which only tests a foreign dependency label.

### 2.4 Learner channel (FormalEnv; `env_fuzz.py`)
Random agents drove FormalEnv in conjecture mode (goal=None) for 400 episodes on each of F0 and 7 FG foundations
(9,950,000+i). The agents mixed valid pushes, conjecture symbols, END and SUBMIT.
- **Result.** 268 registry entries were appended: 110 unconditional `|-`, 189 citing earlier entries, 1 with `$d`.
- **Every entry passes the checks.** `Registry.reverify` ACCEPTs every entry, `dumps`/`loads` reproduces every head,
  and all 110 unconditional entries are true in the model (F0: 249 models; FG: M).
- **Rejected submissions.** The 177 rejections are wrong conjecture targets, which is expected.
- **Limitation.** FormalEnv's `$d` recorder was exercised only once, so this channel's `$d` path rests on the kernel
  re-check at submission and on §2.2.

### 2.5 Hash binding, registry, determinism
- **Binding.** `thm.foundation` must equal `fd.hash`, and the registry's `.foundation` must equal `fd.hash`.
  `Registry.loads` refuses another foundation and replays every submission through the kernel, so a forged
  statement or proof is refused (tested). Every theorem's content is therefore protected by replay.
- **Metadata is not protected.** Submitter, tick and scope can be rewritten, and every digest recomputed, without
  detection (R2-F4).
- **Determinism.** The verdict stream is identical across PYTHONHASHSEED values (H's T7 test). It differs across
  interpreter `int_max_str_digits` settings for oversized indices (R2-F2).

## 3. F0 (question 2)

F0 consists of:
- 16 `$f`;
- 5 syntax axioms: `( ph -> ps )`, `x = y`, `0`, `( f x )`, `( g x y )`;
- ax-1 (K), ax-2 (S) and ax-3 (Peirce's law), with ax-mp and its 2 `$e`;
- ax-eqr (reflexivity) and ax-eqe (Euclid: `( x = y -> ( x = z -> y = z ) )`);
- congruence axioms for f and for both arguments of g.

That is 32 labels.
- **Correct.** K, S, Peirce and modus ponens are the standard complete axiomatisation of the *classical*
  implicational fragment (Tarski-Bernays; Łukasiewicz). Reflexivity with Euclid gives symmetry and transitivity, and
  the corpus proves both (eqcom, eqtr). With one congruence axiom per argument place and the deduction theorem
  (available from K and S), every atomic substitution property `x = y -> (t(x) = s(x) -> t(y) = s(y))` is
  derivable. Equations are the only atomic wffs, so no wff-level Leibniz axiom is missing.
- **Sound and consistent.** Every axiom is a valid local rule in all 729 models, so `|- ph`, `|- x = y`,
  `|- ( f x ) = x`, `|- ( g x y ) = ( g y x )`, `|- ( ( ph -> ps ) -> ps )`, `|- ( f x ) = 0` and
  `|- ( ( x = y -> ph ) -> ph )` all have counter-models and are underivable.
- **Unambiguous.** Exactly one parse for every axiom and every corpus statement (independent parse counter,
  `f0_semantics.py`).
- **Corpus.** All 21 theorems are locally valid, including the 15 conditional ones that E8 T1(d) never checks
  semantically. All are ACCEPTed by the kernel and by both tools against their registry prefixes.
- **What E8 and L9 rely on that F0 does not provide.**
  - F0 has no `$d`, no binder and no dummy-variable side conditions. Every `$d` criterion of E8 (T1 coverage >= 150
    theorems with `$d`, T2 dv_drop >= 300) therefore rests on FG alone, and FG's `$d` appears only on
    hypothesis-free equations. FormalEnv's `$d` recorder is never used on F0.
  - The provable unconditional equations of F0 are only `t = t` (free term algebra). Its equational content lives in
    implications. That is adequate for a "declared minimal logic", but F0 sealed targets will be
    implicational-tautology-like.
  - F0 has no definitions mechanism (MASTER_SPEC 11 lists "Definitions"); submissions cannot declare. This is out of
    E8's scope.
  - The six `tests/formal_helpers.f0_models` used by E8 T1(d) are affine maps mod 3, and in two of them f is
    constant. They are a weak oracle; `f0_semantics.models()` is stronger and could replace them.

## 4. FG and "trivial" (question 3)

**FG is consistent and non-trivial by construction: confirmed.** On 64 foundations (`fg_audit.py`, own parser and
evaluator):
- every `|-` axiom holds in M as a local rule. That includes generated equations, `$d` equations (restrictions of
  valid equations), one-premise Horn rules (whose premise variables may be absent from the conclusion; still sound),
  equality rules and congruence rules;
- every carrier has at least 2 elements;
- the prefix notation is unambiguous.

Kernel soundness then implies that every theorem holds in M, so `x = y` is underivable. Empirically, 34,837
kernel-ACCEPTed theorems produced by an independent string-level prover are all true in M, as are all 252 reference
theorems. The admission check ("the trivial prover does not derive x = y") is therefore redundant, because it can
never fail. It costs up to about 70 s per foundation at beta = 200 (seed 9,940,021: 6,311 items).

**"Trivial" = H's lifted saturation (N16): reasonable as an operational, kernel-checked under-approximation, but it
is not "has a kernel proof of cost <= beta".**
- **Dedup by canonical statement (R2-F7).** Saturation keeps one derivation per canonical statement. The cost of an
  instance depends on the derivation's per-variable occurrence profile. Concrete counterexample, from FG seed
  9,970,019 at beta = 200:
  - statement: `|- ( o1 ( o0 b2 b2 ) ) = ( o1 ( o0 c1 ( o0 b1 b2 ) ) )`;
  - the kernel ACCEPTs a 199-step proof;
  - `Saturation(fd, 200)` has complete = True and 109 items, yet `find` returns None (its cheapest instance costs
    213).

  Frequency: 8 of 12,888 sampled instances are cheaper with a Pareto front of profiles, and 1 of those crosses beta.
  0 of 256 reference theorems change status. `complete=True` only means that no cap was hit.
- **Variable pool.** 521 combinations were dropped for lack of variable names, in 5 of 33 foundations. With 6
  extra variables per sort the item sets are identical at beta, so this source did not matter here.
- **Size-dominated cost (R2-F8).** Kernel steps include the syntax proofs of the concrete terms. Padded instances of
  trivial schemas are therefore "non-trivial": F0 `|- f^20(x) = f^20(x)` (818 steps) is non-trivial at beta = 400.
  Sealed targets are unaffected, because they are most-general derived items. Any L9 criterion or signal that
  certifies a *learner's* theorem as non-trivial (the reuse route, or "1 on ACCEPT of a non-trivial new theorem") is
  gameable.

## 5. Is E8/v1 adequate for MASTER_SPEC E8? (question 4)

E8/v1 establishes the following for F0 and FG submissions in canonical text:
- agreement with two independent verifiers on reference, citing, trivial-prover, mutant, circular and random cases;
- reason-class rejection of single-edit mutants;
- rejection of forward and self citations, declaration tokens, hash mismatches and foreign dependency labels;
- budget monotonicity;
- determinism under PYTHONHASHSEED and CPU sets.

My reproduction on fresh seeds agrees. The survey's §3 probe (both tools ACCEPT a smuggled `$a`; the kernel
refuses the declaration token) is reproduced by `tests/test_formal_mutate_diff.py`, which passed in my run with the
pinned tools present.

Gaps against "accepts valid proofs and rejects invalid or circular evidence":

| # | gap | consequence | recommendation |
|---|---|---|---|
| G1 | T6 uses only FG/F0 shapes | Large parts of Metamath semantics are untested by E8 (§2.2) | add an adversarial-foundation differential (weird_diff-style) to E8/v2 |
| G2 | The semantic oracle (T1(d)) is applied only to proofs that are valid by construction | The soundness side rests on single-edit mutants; random ACCEPTed proofs are never checked against a model | add "every kernel-ACCEPTed theorem of an independent prover is true in M" (fg_audit-style) |
| G3 | T1(d) checks only the 6 unconditional F0 theorems, in 6 affine models | 15/21 corpus theorems have no semantic check | check conditional theorems as local rules in `f0_semantics.models()` |
| G4 | The object API and Foundation integrity are untested | R2-F1 false ACCEPT is invisible to E8 | fix R2-F1, or scope E8 to text input |
| G5 | "malformed" coverage = declaration tokens + canonical form; no input-size cases; runner behaviour on exceptions and timeouts is unspecified | R2-F2 crash and R2-F11 quadratic parse are invisible; a crash could be miscounted | add pathological-token and input-size cases; runner counts exceptions and timeouts as FAIL |
| G6 | T1(c) only round-trips honest registries | Registry tampering (forged entry, re-attribution with recomputed digests) is not part of E8 | add tamper cases; anchor heads outside the file (R2-F4) |
| G7 | FormalEnv, the learner channel named in T8, is not exercised | Its own `$d` recorder, auto-submit and conjecture paths are untested by E8 | add random-episode criteria (env_fuzz-style): every appended entry reverifies and is true in the model |
| G8 | T3 is decided by one comparison (k >= len(registry)) | It adds little beyond append-only order; the real guarantee is "only Registry.submit appends", and R2-F1 bypasses it in-process | keep T3; add G4/G6 |
| G9 | T7 varies PYTHONHASHSEED and CPU sets only | Interpreter-setting dependence (R2-F2) is not covered | add an `int_max_str_digits` variant, or fix R2-F2 |
| G10 | T1(e) "not trivial" uses the same Saturation that defines trivial | This is self-consistency, not non-triviality (R2-F7) | report it as "not found by H's saturation at beta" |
| G11 | The runner `crucible6.formal.e8` does not exist yet | Its counting rules cannot be reviewed | R reviews the runner before the run |

E8/v1 with the three conditions of the verdict supports an ACCEPT-SCOPED E8. G1, G2 and G7 are what would make it a
full acceptance; this review's evidence covers them informally, but they are not registered criteria.

## 6. Isolation (question 5)

- **The file itself.** kernel.py imports only `__future__`, `hashlib` and `dataclasses` (AST). The builtins it uses
  are pure: all, any, bool, bytearray, bytes, enumerate, frozenset, getattr, int, isinstance, len, list, max, ord,
  property, set, sorted, staticmethod, str, sum, tuple, plus 2 exception classes. It has no open, exec, eval,
  compile, print, globals or `__import__`. The only dunder attribute is `__getitem__`. My reading confirms there is
  no I/O, no clock and no randomness.
- **The "no I/O" check is file-level and accident-proof, not concealment-proof.** The substring blacklist plus the
  import scan would not catch `dataclass.__globals__['sys']`, `getattr(__builtins__, 'op' + 'en')` or
  `hashlib.__loader__`. That is acceptable for a 449-line reviewed file. Re-review is needed on every change, and the
  T8(a) check could whitelist names instead (as `isolation_audit.py` lists them).
- **Purity holds only for plain data inputs.** The kernel calls into caller objects (`getattr(registry,
  "foundation")`, `registry.entries`, `entry.stmt/ehyps/dv/deps/proof/proof_hash/index`). R2-F1 shows the
  consequence.
- **Importing the kernel imports more.** `import crucible6.formal.kernel` executes `crucible6/__init__` → config →
  law, loading numpy, ctypes, pickle and about 140 modules in total. The kernel's process therefore always contains
  them. That is harmless for soundness, but "imports only hashlib and dataclasses" is true of the file, not of the
  process.

## 7. Findings

Severity scale: critical = false ACCEPT through a submission channel; high = false ACCEPT through the documented
API with ordinary inputs; medium; low; info.

**R2-F1 (medium; soundness of the trusted object API, in-process only).**
- **Defect.** `verify` checks structure with `isinstance(x, tuple)` and `isinstance(s, str)`, then relies on `==`
  and `!=`.
  - A `Theorem` whose `stmt` is a tuple subclass with permissive `__ne__`, or whose symbols are str subclasses with
    permissive `__eq__`, is ACCEPTed as `|- ph` with proof `wph`.
  - `Registry.submit` appends it as an unconditional entry. An honest c6thm/1 text,
    `$p |- x = y $= vx vy weq thm.0 $.`, is then ACCEPTed.
  - Editing a Foundation's `labels` after construction does the same: Foundation attributes stay writable, and a
    Foundation subclass passes `isinstance`.
- **Not reachable** through `verify_text`, `submit_text` or FormalEnv, which all build plain str and tuple objects.
- **Detection afterwards.** `Registry.reverify` and `Registry.loads` catch the poisoned entry when they replay it.
- **Repro.** `adv_kernel.py` (group `object`); `tests/test_review_formal_kernel.py::test_r2_f1_*` (4 strict
  xfail).
- **Fix.** Exact-type checks in `_check_input` and a frozen Foundation (suggested_kernel_fix.diff), or canonicalise
  inside `verify` with `thm = parse_theorem(format_theorem(thm))`.

**R2-F2 (medium; totality and determinism through the text channel).**
- **Defect.** `_index` calls `int()` on an unbounded digit string.
  - `c6thm/1 … $p |- x = x $= vx thm.<5000 digits> $.`, and the same with `h.`, raises ValueError out of
    `verify_text`, `verify` and `Registry.submit_text` under the default `sys.get_int_max_str_digits()` = 4300.
  - With `PYTHONINTMAXSTRDIGITS=0` the same input gives REJECT forward_or_self_reference (or unknown_label).
- **Contract impact.** This violates v4 5.3: verdicts only, and the same inputs give the same verdict. T7 does not
  vary this setting. It never produces an ACCEPT.
- **Repro.** `adv_kernel.py` (text/huge_*, determinism); `test_r2_f2_*`.
- **Fix.** Bound the digit count before `int()`: any index with more than 18 digits is >= any registry length.

**R2-F11 (medium; kernel work not bounded by the budget, through the text channel).**
- **Defect.** `parse_theorem` checks for `$`-tokens over
  `thm.stmt + thm.proof + sum(thm.ehyps, ()) + sum(thm.dv, ())`. Summing tuples is quadratic, and nothing caps the
  number of `$e` or `$d` lines or the text size before parsing.
  - 2,500 / 5,000 / 10,000 / 20,000 hypotheses take 0.04 / 0.13 / 0.55 / 3.41 s.
  - 100,000 hypotheses (1.6 MB of text) did not finish in 180 s.

  Every Budget cap is checked after the parse, so one modest submission can stall an evaluator process. It never
  ACCEPTs anything false.
- **Repro.** `test_r2_f11_many_hypotheses_parse_in_linear_time` (strict xfail; about 8 s on bf85278c1, 0.3 s
  patched).
- **Fix.** Use a linear generator (in the suggested patch). Also add a text-size or hypothesis-count cap to
  `verify_text` (as UNKNOWN), so the work of a whole submission is bounded by the declared budget.

**R2-F3 (low; budget and registry object validation).**
- **Defect.**
  - `Budget` fields are not validated. NaN in every cap disables every cap, and the proof is ACCEPTed.
  - A string cap raises TypeError.
  - A registry object with `entries=None` raises TypeError instead of giving REJECT malformed.
- **Repro.** `adv_kernel.py` (group `budget`, registry_entries_none); `test_r2_f3_*`.
- **Fix.** Non-negative int check giving REJECT malformed "budget"; validate `registry.entries`.
- **Tests.** `test_r2_f3_non_integer_budget_is_refused_not_accepted` and
  `test_r2_f3_malformed_registry_object_is_a_verdict` (strict xfail).

**R2-F4 (medium for L9 credit, low for E8; registry metadata not tamper-evident).**
- **Defect.** `Registry.loads` checks the digests and `head` stored in the same file. Anyone can rewrite
  submitter, tick or scope (or reorder independent entries), recompute every digest, and `loads` accepts the
  result. Theorem content remains protected by replay.
- **Why it matters.** Credit ("earliest entry") and the N9 scope label are what L9 relies on.
- **Repro.** `adv_kernel.py` registry/reattribution_with_recomputed_digests and scope_relabel_with_recomputed_digests.
- **Fix.** Record registry heads in the run store or evidence. Add `loads(…, expected_head=…, expected_scope=…)`.

**R2-F5 (low; registry robustness).**
- **Defect.** `Registry.loads` with a missing field raises KeyError, and with a non-ASCII scope raises
  UnicodeEncodeError, instead of RegistryError. `Registry(fd, "<non-ascii>")` also raises.
- **Repro.** `adv_kernel.py` registry/missing_field and non_ascii_scope.

**R2-F6 (low; L9-facing).**
- **Defect.**
  - Registry deduplication is literal: an alpha-variant of a registered theorem (`( ps -> ps )` after
    `( ph -> ph )`) is appended as a new entry.
  - FormalEnv's submission event does not say whether the theorem was appended. A duplicate returns the earlier
    index, so a "new theorem" signal must compare indices itself.
- **Repro.** `adv_kernel.py` registry/alpha_equivalent_duplicate_appended and env/duplicate_submission_event.
- **Fix.** Dedup up to renaming (N16 already defines hits that way); add `appended: bool` to the event.

**R2-F7 (low for E8, medium for L9; the trivial prover is incomplete within beta).**
- **Defect.** This is the dedup counterexample of §4. A statement with a 199-step kernel proof is reported
  non-trivial at beta = 200.
- **Repro.** `trivial_counterexample.py`; `trivial_audit.json` (inst_sample_*).
- **Fix.** Keep a Pareto front of (cost, A, F) per canonical statement (`trivial_audit.ParetoSaturation`; +0-155%
  items).

**R2-F8 (medium, L9-facing design).**
- **Defect.** Triviality is judged on the concrete statement's kernel cost, so padded instances of trivial schemas
  count as non-trivial (`|- f^20(x) = f^20(x)`).
- **Repro.** `trivial_counterexample.py` part 2.
- **Fix.** Call a statement trivial if it is an instance of any trivial most-general item, or exclude
  syntax-subproof cost.

**R2-F9 (info; reference tool limitation).**
- **Defect.** mmverify.py @63a2aa3 stores `$e` labels in a dict keyed by statement. A frame with two identical `$e`
  statements makes it reject a valid proof that cites the first one ("label … of a nonactive hypothesis"). Knife and
  the kernel accept.
- **Impact.** This caused all 18 tool splits in §2.2. The registered E8 case families have no duplicate hypotheses,
  but any future differential over conditional theorems will hit it.
- **Repro.** `/workspace/crucible6-work/formal-review/weird_diff/disagreements/7700865-0.mm`.

**R2-F10 (info; isolation check scope)**: as §6.

## 8. Not checked

- The E8 runner, which is not written yet. I made no E8 evidence run, and I did not use the registered E8 seeds.
- A second host. All runs were on this container, Python 3.12.16.
- Lean export (not implemented), the FZ/FE foundations and the VERIFY bridge (dropped by N10).
- L9 procedures and the target sampler (WS-N), and E11/v4 reachability (WS-O, T8(b)).
- A formal proof of kernel correctness. The evidence is reading plus differential and semantic testing.
- The completeness of the trivial prover beyond the two incompleteness sources tested. Exhaustive proof search was
  not attempted.
- The `logic`, `provers` and `mutate` modules in depth. They are untrusted, since every output is kernel-checked. I
  checked the mutation operators' rejection arguments by reasoning and by the reproduced run (0 reason violations).
