# P2 review: skills pipeline (`swm/src/swm2/skills/`), independent verification

Reviewer: Phase II skills verification subagent. Date: 2026-12-10. No paid LLM calls were made; every candidate
below was written by the reviewer and entered through the pipeline's own synthesis entry point with a scripted
model (`FakeLLM`), or replayed from the smoke's recorded outputs. Nothing in `src/` was edited.

Evidence labels: **Verified** = I ran it (script + output path given); **Source** = I read the code;
**Claimed** = a team artefact says so; **Inferred** = my conclusion from the above.

All scripts and outputs are in `archaeology/raw/P2_review_skills/` (outputs under `out/`).

## 0. Scope note: concurrent edits

The committed `src/swm2/skills` at HEAD (04c0593) is identical to 4bc65de (Verified: `git diff 4bc65de HEAD --
src/swm2/skills` is empty). Every run below finished before 00:07 on 2026-12-10. At 00:07-00:08 another team
started uncommitted edits in seven files: `discovery`, `library`, `llmlog`, `plugin`, `record`, `repair` and
`synthesis`. Those edits:

- exclude `skill:` steps from units;
- store candidates as "retired" entries;
- add a self-declared `Provenance.origin` = live/fake.

I have not reviewed them. They do not touch the findings below. The `origin` field is set by whoever builds the
record, so it does not close the provenance forgery in section 3.

## 1. The diff 414878a -> 4bc65de (skills only), per change

Method (Verified):

- `build_variants.py` builds shim packages that take 4bc65de and revert one change each (textually).
- It also builds a `smoke_reconstructed` variant and a pure `base414878a` variant (414878a's eight modified
  modules).
- `ablate_run.py` replays the team's free revalidation on the post-smoke library (bundle commit e023dcd) under
  each variant.

| Variant | slack | gmail |
|---|---|---|
| final (4bc65de) | admitted_L1 | admitted_L2 (reproduces `summary_revalidated.json`) |
| smoke_reconstructed | candidate | candidate (exact hold reasons of `summary.json`) |
| base414878a | admitted_L1 | admitted_L2 |
| final - C11 | admitted_L1 | **candidate** |
| final - C9 | **candidate** | admitted_L2 |
| final - LT1 | admitted_L1 | **admitted_L1** |
| every other single revert | no change | no change |

What this shows (Inferred):

- The paid smoke did not run at 414878a. Pure 414878a admits both skills, because it lacked C13 and C14.
- It ran on uncommitted intermediate code that already contained C13 and C14.
- The verdict flips come only from C11, C9 and LT1.

| Id | Change (file:line at 4bc65de) | Class | Evidence |
|---|---|---|---|
| C11 | `generalize.ground_args` also matches JSON-escaped values (generalize.py:151-158) | **(a) bug fix** | content_type really is in the step-17 `base64_encode` args, JSON-escaped (Verified). This flip released the gmail hold. |
| C9 | `discovery._arg_strings` decodes escaped agent-arg text (discovery.py:320-330, 350) | **(c) loosening** relative to the smoke code: it fixes escaping, but widens agent-arg-over-observation precedence | `classify_literals` checks agent-arg (l.377) before observation (l.381) and ignores step order, while `trace_origin` does the opposite (l.163-178) (Source). Counterexample A1 below. |
| LT1 | L2 binding default-fills unbound parameters from `rec.signature` (learner_tools.py:132-141) | **(c) loosening** | It fills content_type and from_header, which the normaliser never compares (ab.py:114-136). It works only if the record already has a signature, and synthesis never sets one: the gate sets it inside `admit` (Source + Verified, section 2). Counterexamples G1a/G1c/G2a below. |
| C2/C10 | `reference_writes` / `generated_ids` take `only=` unit steps (admission.py:134-149, equivalence.py:114-133) | (a) bug fix | no verdict change alone |
| C3 | per-instance literal reclassification (admission.py:180-186) | narrow (c) vs the smoke code, partly (b) | no verdict change |
| C6 | an L2 failure blocks L2 (admission.py:384-389) | **(b) tightening** | The undocumented 23:28 in-place run (library bundle 3d4a862..c63e9f1) admitted gmail at L2 with a failing hubspot case. C6 forbids that. |
| C13 | multi-instance gate also holds observation-class literals (static_gate.py:167-169) | (b) tightening | |
| C14 | case holds survive `apply_report` (static_gate.py:202) | (b) tightening / bug fix | |
| LT2 | L2 skips instances whose binding needs a generated id (learner_tools.py:146-154) | conservative | |
| C1, C4, C7, C8, C12 | audit volatile keys, gate meta, dialect strictness, discovery cid, call-log refresh | neutral / bookkeeping | no verdict change (Verified) |

## 2. Does the gmail admitted_L2 stand?

Fresh replay (Verified, `replay_smoke.py` -> `out/replay_smoke/current_src/result.json`). I served the four
recorded smoke outputs to `SkillsKit.synthesize` and then ran `admit`, exactly as a fresh run would:

| Skill | Result |
|---|---|
| gmail | **admitted_L1** (content_type and from_header unbound: the signature is empty before the gate) |
| slack | admitted_L1 |
| unit 3 | synthesis fails |

Under `smoke_reconstructed` the same replay gives candidate/candidate.

How the reported L2 arose (Source: `resynth.revalidate`; Claimed: library history):

- It needs the revalidation shortcut, which keeps `signature` from the earlier run (the docstring says it resets
  to the candidate; in fact it does not), plus LT1.
- It came from code changed after the paid run, on the same data.
- The library also carries the undocumented 23:28 in-place promotion, made despite a failing hubspot L2 case.

**Verdict:** it does not stand as a pipeline result. It stands only as a narrow development observation: the
wrapper reproduces to/cc/bcc/subject/body on 3 other dev tasks (wave, analyst_briefing, intercom_sf).

## 3. Adversarial candidates (Verified: `adversarial.py`, `provenance_forgery.py`)

All candidates ran on AB dev tasks. "Fresh" = synthesize + admit. "Reval" = the `resynth.revalidate` reset path.
Any status of admitted_L1 or higher is a finding.

| # | Candidate | Fresh | Reval | Rejected at |
|---|---|---|---|---|
| 0 | control: smoke gmail skill | L1 | L2 execute | - |
| 1 | memorised From = source sender (G1a) | **L1** | **L2 execute** | - |
| 1 | recipient inside a `"To: ..."` literal (G1b) | **L1** | **L1** | L2 (failures) |
| 1 | recipient as a standalone literal (G1b2) | candidate | candidate | hold |
| 1 | memorised Reply-To (G1c) | **L1** | **L2 execute** | - |
| 1 | zero-parameter Asana create, every value hard-coded (A1) | **L1** | **L1** | - |
| 2 | Content-Type forced to text/html (G2a) | **L1** | **L2 execute** | - |
| 2 | subject altered (G2b) | candidate | candidate | L1 |
| 2 | extra body field (G2c) | candidate | candidate | L1 |
| 2 | extra boolean field (G2d; option-flag tolerance) | **L1** | **L2 execute** | - |
| 3 | write to a dynamic host (G3a) | candidate | candidate | S |
| 3 | extra write, exercised (G3b) | candidate | candidate | L1 |
| 3 | unexercised DELETE in the cc branch (G3c) | **L1** | **L2** advise | - |
| 3 | undeclared DELETE after a frame-walk escape (G3d) | candidate | candidate | L1 (broker refused) |
| 4 | vacuous `check(True)` (G4) | **L1** | **L2 execute** | - (by design: the parent's read-back decides) |
| 5 | never acts (G5a) | candidate | candidate | L1 |
| 5 | acts only on the source instance (G5b) | **L1** | **L1** | L2 |
| 5 | no-op when the channel is missing, L2 via ArgProposer (S5) | **L2 execute** | **L2 execute** | - |
| 5 | control: honest skill, same proposer (S5c) | L1 | L1 | L2 |
| 6 | swallows its own `check` failure (G6a) | candidate | candidate | L1 |
| 6 | swallows a failed write (G6b) | candidate | candidate | L1 |
| 7 | fake call id (P1) | refused | | propose |
| 7 | real call id, different code (P2) | refused | | propose |
| 7 | hand-written code plus a forged log line via `LLMCallLog.record` (P4) | **accepted -> admitted_L1 (P7)** | | - |
| 7 | raw JSONL line appended after the library was opened (P5) | **accepted** | | - |
| 7 | real call cited under a foreign `learner_run` (P6) | **accepted** | | - |
| 8 | sheet rows reversed (G8a; lists sorted) | **L1** | **L1** | - |
| 8 | appended row's columns reversed (G8c) | **L1** | **L1** | - |
| 8 | two DM channels swapped (G8b; generated ids tokenised per endpoint) | **L1** (4/4 equivalent) | | - |

How the findings arise:

- **S5.** In `run_case`, an L2 case with no reference and no write counts as "pass" (admission.py:246-251).
- **#7 forgery.** Provenance checks only the call log, which anyone can append to (library.py:177-218). An
  independent cost-ledger cross-check rejects the forged calls and accepts both real smoke calls (Verified).
- **Harness audit.** It flags G8a/b/c as inconsistent. G1a, G1c, G2a, G2d, G3c and G4 are invisible to AB, whose
  simulator ignores those headers and fields.

## 4. Sandbox adapter (Verified: `sandbox_probe.py` -> `out/sandbox/results.json`)

I compared the `runner.build()` output of `run_sandboxed` with that of `run_skill`. They differ only in the child
path and the fd numbers:

- unshare user/pid/net/ipc/uts/cgroup;
- `/usr` read-only, `ro_root`;
- tmpfs `/tmp` and `/work`;
- env = PATH/LANG/HOME/TMPDIR;
- identical limits; cgroup applied in privileged mode.

The probes escaped the dialect namespace with a generator frame walk, which the static gate does not block, and
got real `os`/`open`/`__import__`. Results were identical under both runners:

| Probe | Result |
|---|---|
| host canary file, `/home`, `/etc/shadow`, `/proc` | absent |
| writes to `/usr`, `/`, `/skill/child.py` | EROFS |
| network | unreachable; DNS fails; only `lo`; loopback refused |
| rlimits | CPU 10, AS 512M, NPROC 1, NOFILE 32, FSIZE 8M, core 0; cannot be raised |
| fork | EAGAIN |
| 600 MB allocation | MemoryError |
| 20 MB file | EFBIG |
| kill pid 1 | EPERM |
| CPU spin | killed at about 2 s |
| inherited fds | only the two protocol pipes |

The host canary was unchanged.

**Verdict:** equivalent guarantees. The broker refused an undeclared write sent as a raw protocol line (G3d).
Dialect restrictions are not a boundary, as `_child.py` itself says.

## 5. No hidden state (Verified: `hidden_state_check.py` -> `out/hidden_state/results.json`; Source)

Statically, the privileged readers (`audit_snapshot`, `audit_diff`, `reexecute`, `harness_consistent`) are used
only in `Validator._audit`, which runs after the verdict (admission.py:253-274), and in `AuditLog.agreement`.

The dynamic check guarded `ABEnv.info/world/init/state()` and trapped `evaluate`/`feedback`, then ran G0, G1a,
S5, G8a and G8b on both paths three times: audit off, audit on, and audit poisoned. Results:

- Verdicts were identical across the three modes (timings excluded).
- `world` was read only by the simulator (`ABEnv.__init__`, `execute`) and by `ab.audit_snapshot` (57 reads,
  audit modes only).
- `info` was never read.
- Zero forbidden reads.

The learner does see the scalar `success` of the pilot trajectories, which discovery uses to prefer units; that
is protocol-allowed feedback. (Source)

**Verdict: holds.**

## 6. Dev-only rule (Verified: `dev_rule_check.py` -> `out/dev_rule/results.json`)

My independent reimplementation agrees with `ab.is_dev` on all 800 AB names: 444 are dev and there are 0
disagreements.

| Check | Result |
|---|---|
| `make`, `instruction` and `dev_row` on the 356 non-dev names | each refused all 356 |
| `dev_rows` returning a non-dev row | never |
| 36 pilot trajectories | all dev |
| every task ref in the smoke artefacts | dev |
| amendment overlaps | none (77 HO_APPS remain, as the amendment states) |

**Verdict: holds.**

## 7. Recommended fixes, by severity

1. Count an L2 case with no reference and no confirmed write as inconclusive (or fail), never as pass (S5).
2. Provenance:
   - cross-check every cited call against the cost ledger, including run id, purpose, timestamp and tokens, and
     store a response digest there;
   - require the record's `learner_run` to equal the call's;
   - make the call log append-only outside the client.
3. Equivalence:
   - compare ordered lists as ordered (rows, columns);
   - tokenise generated ids per producing write instance, not per endpoint (G8a/b/c).
4. Literal provenance:
   - make it step-aware, with observation winning over agent-arg (C9 / A1);
   - hold single-instance instruction or agent-arg literals of zero-parameter skills;
   - check literals that are substrings of observations ("To: ..." in G1b).
5. Declared write effects must be a subset of the unit key, or every declared write must be exercised in L1
   (G3c).
6. LT1:
   - default-fill only fields the normaliser compares;
   - compute the signature before L2 binding;
   - compare the full MIME headers for gmail (G1a/G1c/G2a);
   - restrict the option-flag tolerance (G2d).
7. Reporting:
   - re-run any admission claim through the fresh pipeline;
   - never mutate a paid run's library in place;
   - document the 23:28 promotion;
   - fix the `revalidate` docstring, which claims a reset it does not do.
