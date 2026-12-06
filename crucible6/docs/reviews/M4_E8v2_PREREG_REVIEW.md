# M4 pre-registration review: E8/v2, its runner, and the C6-FORM-1/2 kernel fixes

Reviewer: workstream R2 (independent; wrote neither the kernel nor the runner). Date: 2026-12-06.

**Subject.**
- origin/c6/h **338956850**. Its kernel.py (497 lines), registry.py and env.py are byte-identical to bd41487b1,
  where this review started.
- Proposal: docs/status/H.json `E8_v2_proposal`, sha256 **f4f25e2a…**. It supersedes the draft 4276b92d….
- Runner and case builders: `crucible6/evalx/proc_e8.py` and `crucible6/formal/e8cases.py`.
- `crucible6/formal/adversarial.py`: my `weird_diff.py` behind a 6-line header. I confirm that its body is my file
  byte for byte (sha256 64f4c51d…).

**Merge state.** feat at d6eb52eda contains c6/h only up to **bd41487b1**. That version loads weird_diff.py by
path, and its F0 gate is the old file scan, which any file under docs/reviews containing the F0 hash satisfies,
including F0_REVIEW.json. The vendored generator and the manifest-based gate (a7bcc0cfa, 1753ba008, 338956850) are
not on feat yet. Merge 338956850 or later before registering.

All work ran on CPUs 48-55 with no GPU. It used only F0, my review ranges (7,700,000+), and the development/pilot
ranges (9,991,000+, 9,999,000). It never used the evaluation seeds (8,310,000+, 8,410,000+, 8,440,000+, 8,480,000).

## Verdict: ACCEPT-SCOPED. Register E8/v2 after one blocking fix and four required changes.

The kernel fixes close R2-F1, F2, F3 and F11 for every input that enters as data: text, FormalEnv actions, or
plain-typed objects. I could not make the fixed kernel ACCEPT anything false through those channels.
- **Differential re-run** at 338956850 on 1,000 adversarial foundations: 43,241 cases and 12,867 kernel ACCEPTs.
  - 0 cases where only the kernel accepts, and 0 where only the kernel rejects.
  - 18 tool splits, all R2-F9 as before.
- **My first review's 71-case battery** now flags 2 cases instead of 15. Both are `Registry.loads` calls without
  `expected`, which by design detect tampering only when the caller passes the anchor.
- **11 new boundary probes** give only the residuals listed under "Not required" below.
- **The E8/v2 design closes most of G1-G11** (section 3):
  - G1, G3, G4, G5, G6, G9, G10 and G11 are closed.
  - G7 is closed except for its conditional semantics.
  - G2's conditional half is still open: none of T10's "conditional" theorems uses its hypotheses (R1).
- **Runner.** The pass rules are computed as written, failures are not hidden, and seeds are separated as stated,
  with the exceptions below.

**Blocking before registration**

**B1. T8(b) can never pass with the record WS-O is building, and it can pass vacuously.**
- `e11_formal_record()` accepts only versions starting with `E11/v4`. The proposal text says the same. WS-O is
  adding the criterion as **E11/v5** C16. A synthetic E11/v5 record whose formal-isolation criterion passes gives
  T8(b) = **False**.
- Separately, any criterion whose id or description contains "formal" counts. An E11/v4 record whose only such
  criterion is "VERIFY is charged and fails: formal_bridge refused" gives T8(b) = **True**.
- Evidence: `m4_e8v2_evidence/t8b_probe.py`.
- Fix: register the exact version and criterion id (e.g. "E11/v5, criterion E11.C16 passes"). Match on id only,
  never on substrings.

**Required changes (to the text and/or code before registration)**

**R1. T10's conditional half cannot fail on soundness.** `e8cases.hypothesize` cuts a derivable intermediate step
out of an *unconditional* theorem. The statement is therefore valid in the oracle without any hypothesis, and the
local-rule check "hyps ⇒ stmt" passes whatever the kernel does with hypotheses.
- Measured on 16 pilot FG foundations (9,991,000-9,991,015): **all 183 hypothesized theorems have a statement that
  is valid without its hypothesis.**
- The walk part could test conditional soundness, through walk proofs that cite a random hypothesis and whose
  statement is not valid alone. Nothing counts or requires such proofs, and in fact there are none.
  - **None of 116 FG walk theorems (74 of them with random hypotheses) and none of 75 F0 walk theorems (52 with
    hypotheses) cites a hypothesis.**
  - `walk_theorem` never ends on a single `|-` entry that depends on an `h.i` push, so the hypotheses are always
    unused. T10's conditional coverage is therefore entirely vacuous.
- Conditional soundness is tested only by T1(d) (the 15 conditional F0 corpus theorems) and by T9's differential.
  In my re-run, 607 T9-style ACCEPTs in 1,000 adversarial foundations cite their own hypotheses. Neither test has a
  registered minimum for "the proof cites a hypothesis".
- H.json `E8_v2_runner.interpretations` says that T10/T12 "conditional" coverage counts walk theorems whose proof
  uses a hypothesis. The code counts hypothesized cuts instead.
- Fix, either of:
  - (a) Make T10 produce theorems that depend on their hypotheses. For example, `walk_theorem` pushes `h.i` with
    priority and accepts a final entry only if the proof cites a hypothesis when `ehyps` is non-empty. Count
    `meaningful_conditional` (the proof cites `h.i` and the statement is not valid alone) and register a minimum
    at about half the pilot count.
  - (b) Withdraw the conditional claim for T10 (G2-conditional stays open) and register a T9 minimum on ACCEPTs
    whose proof cites its own hypothesis. `_diff_case` would need to count this; my generator's rows already
    record `hyps_used`.

  In both cases, describe the cuts as what they are: a completeness check of `h.i` handling.
- The same applies to T12's `env_conditional_entries` (166 in the pilot): they come from scripted replays of cut
  goals, so their semantic check is vacuous. Add replays of walk theorems that use contingent hypotheses.
- Evidence: `m4_e8v2_evidence/t10_audit.py`.

**R2. The T7 entry point computes evaluation-seed units with no gate.**
`python -m crucible6.evalx.proc_e8 --t7 --mode eval --scale full` runs every T1 unit on 8,310,000+ and generates
the T6/T9 foundations. It needs no clean tree, no registration, no detached HEAD and no record. This is the
only path to the evaluation seeds that bypasses `accept`. Fix: allow `--mode eval` only when the parent runner
passes a token that ties it to its own non-pilot run, for example the raw directory, which must exist and contain
that run's `run.log`, plus the same `refusal()` and `gate()` checks.

**R3. The new F0 review gate reads a file outside the dirty check.**
`f0_review_record()` reads `crucible6/docs/ACCEPTANCE_MANIFEST.json` and the `doc` from the working tree. The
manifest is not among `git_state()`'s dirty paths (src, scripts, PROCEDURES.md). An uncommitted local edit
therefore satisfies the gate, and the evidence record (which records the commit) would not show it. Fix: read both
from `HEAD` (`git show HEAD:<path>`), or add the manifest and the doc to the dirty paths.

**R4. Some T11 text cases are vacuous for a control theorem that has `$d` or `$e` lines.**
`text_battery` builds the `index_*` and `question` texts with `good.replace(" $.\n", …)`. That edits every
`$d`/`$e` line too, so the text is refused as `syntax` before any index is parsed. T11 compares only
(status, reason), so the case passes without exercising `index_length`.
- Shown on a `$d` theorem: all 7 cases give `malformed/syntax`.
- The F0 control (`id`) and FG controls without `$d` still exercise the path, so this is a power loss, not a
  hole.
- Evidence: `m4_e8v2_evidence/t11_index_vacuity.py`.
- Fix: edit only the `$p` line, and require detail `index_length` (and `label_format` for `?`).

**Not required (recommended; none of these is a false ACCEPT through a data channel)**
- **N1. Foundation immutability is shallow.** `object.__setattr__(fd, "labels", …)`,
  `dict.__setitem__(fd.labels, …)` or `fd.__dict__[…] = …` change the tables without changing `text` or `hash`.
  The per-call re-hash does not notice, and verify ACCEPTs `|- x = y`. H.json acknowledges this ("in-process code
  using object.__setattr__ … can still subvert"). But T11's "Foundation whose text was altered" case suggests more
  than that, and the registered scope statement does not say it.
  - Add to scope statement 1: "and that does not mutate kernel objects".
  - Or let verify use tables derived from `fd.text`, for example a kernel-private cache keyed by the text bytes.
    Then only the re-hashed bytes matter.
- **N2. "Registries are read once" is false.** verify reads `registry.entries` twice: once in `_registry` and again
  in `resolve`. The probe counts 2 reads. There is no soundness impact, because entries are trusted, but
  `resolve` should take the snapshot.
- **N3. "verify never raises" has exceptions.** It raises AttributeError for an uninitialised
  `Theorem.__new__(Theorem)` or `Foundation.__new__(Foundation)`. A registry property that raises SystemExit also
  propagates, because only `Exception` is caught.
- **N4. `Registry.submit_text` ignores `Budget.text_len`.** It calls `parse_theorem` directly. A text over the cap
  is UNKNOWN through `verify_text` but ACCEPTed and appended through `submit_text`, which `Registry.loads` also uses.
  The parse is linear now, so this is a resource bound, not a soundness issue.
- **N5. `alpha_key` placeholders can collide with real symbols.** It renames variables to `"<typecode>#<n>"`
  strings. In a foundation with a constant spelled `wff#1`, `|- ph wff#1` and `|- ph ph` get the same key, and the
  second, distinct theorem is silently not registered (probe). F0 and FG have no such symbols. Use tuple
  placeholders.
- **N6. The knife classifier is a substring match.** `mmdiff._classify` treats knife output as accept when the exit
  code is 0 and the text contains "0 diagnostics issued". "10 diagnostics issued" also matches. knife v0.3.9 exits 1
  on any diagnostic (checked: 1 or 10 warnings give rc 1), so this is latent. Parse the count instead.
- **N7. T11 does not check how many units it ran on.** It passes on case counts > 0. Require exactly F0 plus 20 FG
  units.
- **N8. T12 does not count replays with `$d`.** Those replays are what exercise FormalEnv's `$d` recorder. Count
  them and register a minimum.
- **N9. The Python version is not checked.** "Python 3.12.16" is pinned in the text (T9 uses `random.Random`), but
  the gate does not check it. Add it to `gate()`.
- **N10. Power tests are missing for T9 and T10.** `test_checker_power` covers T2a, T3a, T5a and T11 only. Add
  injected defects for T9 (a flipped verdict) and T10. `t10_audit.py` injects "$e not unified" and "$f typecode
  not checked", each as a faithful copy of `kernel.step` with only that check removed:
  - with the `$e` unification check removed, T10 flags 1 of 76 F0 walk theorems;
  - with the `$f` typecode check removed, 398 of 400 walk theorems exceed 300 symbols. On those, the oracle's parser
    (`logic.Grammar.parse`, superlinear) needs from 3 s to over 60 s per statement (`oracle_hang.py`). The defect
    is caught (every checked statement is flagged), but the unit can run for hours (N12).
- **N11. Note for EL.** FormalEnv goals given as numpy strings are now REJECT malformed/structure. This is correct
  and fail-safe, but EL's goal samplers must pass plain str.
- **N12. The runner has no per-unit time limit, and the semantic oracle's parser is superlinear.**
  `proc_e8.run` waits on each unit with `f.get()` and no timeout. Under the injected typecode defect, the F0 T10
  unit runs for hours on 3,000-4,000-symbol ill-typed statements. Fix: give each unit a wall-clock cap (e.g.
  `f.get(timeout=…)`; a timeout is a FAIL). Bound the oracle: a statement longer than a registered length is a
  FAIL, or use a linear-time parser for F0 and FG.

## 1. Do the fixes close R2-F1/F2/F3/F11 (and F4-F6) without new holes? (question 1)

| finding | fix (kernel/registry at 338956850) | status |
|---|---|---|
| R2-F1 type confusion | exact `type(...) is` for Theorem, Budget and Foundation; every statement, hypothesis, dv pair, proof and cited entry must be a plain tuple of plain str; Foundation `__setattr__`/`__delattr__` raise and its tables are `_RO`; text re-hashed per call | **closed** for data: tuple/str/Theorem/Foundation subclasses, list proofs, altered text, hostile and generator registries all give REJECT malformed. Residual N1 (deliberate `object.__setattr__`) is outside the data boundary |
| R2-F2 unbounded `int()` | index ≤ 18 digits, else REJECT malformed `index_length`; no `int()` of long strings | **closed**: 19, 5,000 and 100,000 digits give REJECT under the default and `PYTHONINTMAXSTRDIGITS=0/640` (T7 variant) |
| R2-F3 budgets and registry objects | `Budget.ok()`: non-negative exact ints; `_registry`/`_entry` catch `Exception` | **closed** for NaN, bool, str, None, negative, entries=None, hostile properties and generators. Residuals: N2 and N3 |
| R2-F11 quadratic parse | linear `$`-token scan; caps `hyps` (2^16) and `text_len` (2^24) | **closed** in `verify_text`: 30,000 `$e` lines take ≤ 3 s CPU, enforced in T11. Residual: N4 |
| R2-F4/F5 registry | `anchor()` plus `loads(expected=…)`; `loads` raises only RegistryError | **closed** when callers pass `expected` (E8 does). L9 code must always pass it |
| R2-F6 dedup and appended flag | `alpha_key` dedup; `appended` in env events | **closed**, with residual N5 |

The 8 strict-xfail tests of my first review now pass as ordinary tests (H.json records it; reproduced). The kernel
stays within 500 lines, and the T8(a) AST scan passes, now with a name and attribute blacklist.

## 2. Differential re-run on the fixed kernel

`weird_diff.py` (unchanged; the vendored copy has the same body) ran against 338956850 on the same 1,000
adversarial foundations (seeds 7,700,000+, my review range) as in the first review.

| | first review (bf85278c1) | 338956850 |
|---|---|---|
| cases | 43,229 | 43,241 (renaming-aware dedup changes some registries) |
| kernel ACCEPT | 12,863 | 12,867 |
| ACCEPT with `$d` / citing / own hypotheses cited | 7,007 / 2,674 / 591 | 7,010 / 2,652 / 607 |
| kernel-only ACCEPT / kernel-only REJECT | 0 / 0 | 0 / 0 |
| tool splits (mmverify duplicate-`$e`, R2-F9) | 18 | 18 (same two foundations) |

Other checks at 338956850:
- `adv_kernel.py` from the first review: 2 of 71 flagged, both `loads` without `expected`.
- `boundary_probe.py`: 11 probes, which give N1-N6.
- `f0_semantics.py`: all pass.
- `tests/test_review_formal_kernel.py`, `test_formal_kernel.py`, `test_formal_registry.py` and
  `test_evalx_e8.py` (without the end-to-end run): 93 passed.

## 3. Does E8/v2 close G1-G11? (question 2)

| gap | E8/v2 | assessment |
|---|---|---|
| G1 adversarial shapes | T9: my generator (vendored, pinned), 300 foundations, three-way with a knife-only fallback for duplicate-`$e` frames (R2-F9) | **closed**. Minima are about half of the pilot (12,966 compared, 3,850 ACCEPT, 2,084 with `$d`, 2,440 conditional, 783 citing) |
| G2 semantic oracle on arbitrary ACCEPTs | T10 walks with a semantic oracle | **closed for unconditional; open for conditional**: no T10 theorem depends on its hypotheses (R1) |
| G3 conditional F0 corpus | T1(d) on all 21 corpus theorems as local rules in 167 models | **closed** (my 729-model check agrees at 338956850) |
| G4 object API | T11(a) battery | **closed**; scope wording N1 |
| G5 malformed and size cases; runner exceptions | T11(b); the counting rule (exceptions, crashes and timeouts are FAIL) | **closed**, apart from the R4 power loss |
| G6 registry tamper | T12(a) against the anchor (re-attribution, tick, truncation, scope, extra entry, edits, non-JSON) | **closed** |
| G7 learner channel | T12(b): random agent, scripted replays, reverify, anchor, oracle, syntax parse | **closed for completeness and reverification; conditional semantics vacuous** (R1); `$d` recorder uncounted (N8) |
| G8 T3 | unchanged | acceptable |
| G9 T7 interpreter setting | `PYTHONINTMAXSTRDIGITS=640` run | **closed** |
| G10 T1(e) | dropped; reported | **closed** |
| G11 runner review | this review | **closed** |

**Pass rules and minima.**
- Every criterion's pass expression matches the text:
  - T1 and T6/T9 also require that no unit failed;
  - an `E8.units` criterion is appended whenever any unit raised;
  - coverage is enforced except at quick scale, which can never write evidence.
- The minima are about half of the 9df88f780 full-count pilot. That is reasonable as a guard against a silently
  shrunken case source. Two minima count the wrong thing: T10 `fg_conditional`/`f0_conditional` and T12
  `env_conditional_entries` (R1).
- T3 is still decided by a single index comparison, as in v1. That is acceptable and documented.

## 4. Runner correctness (question 3)

- **Criteria computed wrongly or vacuously:**
  - B1: T8(b);
  - R1: the T10 and T12 conditional parts;
  - R4: T11 index cases.
  I found no other wrong computation:
  - T5(b) reproduces the registered hash formula;
  - T2(b) treats a crash as a failure and requires both tools and the kernel to agree;
  - T6/T9 exclude UNKNOWN and empty proofs only with the stated rules;
  - T7's main digest and its subprocess digests come from identical streams, because T12 and the tool steps add
    nothing to the stream.
- **Exception handling:**
  - Every `except` in proc_e8 and e8cases either records a failure (`u.bad`, unit errors → `E8.units`) or is
    fail-safe: an unreadable E11 record makes T8(b) fail, and a missing tool raises KeyError, which is a unit error.
  - `hypothesize` returning None hides a kernel rejection of a step, but T1(a) checks the same theorem.
  - `walk_theorem` returning None is counted and bounded by the minima.
  - Nothing converts an exception into a pass.
- **Seed separation:**
  - Evaluation and pilot ranges are disjoint from each other, from E8/v1 and from my review ranges (test
    `test_constants_and_seed_disjointness`).
  - `accept E8 --pilot`, `--scale pilot` and `--quick` all use the pilot seeds. The evaluation seeds need a non-pilot
    run, which needs a clean tree, the registered E8/v2 text in PROCEDURES.md, detached HEAD and the gates.
  - The exception is R2.
- **Gates:**
  - Tool sha256 values: OK.
  - The adversarial file is pinned twice (file and body), and its body is my file.
  - `kernel.py` ≤ 500 lines; F0 and corpus hashes; detached HEAD: OK.
  - The F0 review gate is now strict in content but reads uncommitted files (R3).
  - Python is not gated (N9).

## 5. Is M4_FORMAL_REVIEW the right `f0_review` reference? (coordinator's question)

**Yes. F0 does not need a re-review.** That review's F0 verdict is ACCEPT. It rests on properties of the database
and the corpus, not of the kernel:
- the axioms are sound as local rules in 729 models;
- the grammar is unambiguous;
- the 21 corpus theorems are valid, and both external verifiers accept them.

F0.mm (935dc5ae…) and the corpus text (4b3f7356…) are unchanged. The one kernel-dependent part, "the kernel ACCEPTs
the corpus", I re-ran at 338956850 with `f0_semantics.py`: all 21 are ACCEPTed by the kernel and both tools, valid
in all 729 models, and unambiguous (`out/f0_semantics_338956850.json`). E8/v2 T1(a,b,d) re-checks it in the run.

What to record in ACCEPTANCE_MANIFEST E8 `f0_review`:
- `verdict: "ACCEPT"` for F0. Do not record "ACCEPT-SCOPED", which was the verdict on the kernel and E8/v1, not on
  F0.
- `doc`: `crucible6/docs/reviews/F0_REVIEW.json`, a machine-readable record added in this commit (subject F0, the
  full F0 and corpus sha256, verdict ACCEPT, pointing to M4_FORMAL_REVIEW.md §3). Alternatively `doc` can be
  M4_FORMAL_REVIEW.md with the section noted.

The kernel changes themselves are reviewed here (section 1), not in M4_FORMAL_REVIEW.

## 6. Not checked
- I ran no E8 evidence run and used no evaluation seed. In particular I did not run the full-count pilot again; H's
  9df88f780 pilot numbers are taken from H.json.
- WS-O's E11/v5 C16 itself (T8(b)).
- L9 triviality (C6-FORM-3), which is left to WS-N and H.
- A second host.

## Evidence
`docs/reviews/m4_e8v2_evidence/`:
- `boundary_probe.py` (11 probes);
- `t10_audit.py` (with the faithful injected defects);
- `oracle_hang.py`;
- `t8b_probe.py`;
- `t11_index_vacuity.py`;
- small outputs in `out/`.

The differential re-run uses `docs/reviews/m4_formal_evidence/weird_diff.py` unchanged. Raw outputs are in
`/workspace/crucible6-work/formal-review-e8v2/`, with SHA256SUMS (sha256 e870a544…; copy at `out/raw_SHA256SUMS`).
