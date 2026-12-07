# M4 independent review: E9 ("agent-produced science can be independently tested under unseen conditions")

Reviewer: workstream R (independent, skeptical). Date: 2026-12-07.
Subject:
- E9/v3 as registered at feat 302e55e40 (PROCEDURES.md section E9/v3, sha256 8d83868d…; file sha256 f658ff96…).
- Its registered run, raw `/workspace/crucible6-runs/acceptance/E9/20261207T014721Z-302e55e40` (SHA256SUMS
  28a8a657…).
- Record `crucible6/evidence/E9.json` (feat 91c2c5ac8).
- For history: E9/v2 (c1fd3f102, section 187e4576…) and its failed run at 18ace69b9.

## Verdict: ACCEPT-SCOPED

The registered run is genuine and reproduces. A fresh-clone re-run on CPUs 48-55 passes 9/9. It reproduces the registered run's tester outputs byte for byte: every world's `science.json`, `claims.json`, `science.rerun.json` and scientist store. My own recomputation, from each world's `science.json`
(independent of `proc_e9.evaluate`), gives 9/9 on both raws.

The post-result changes are justified and do not loosen any criterion. No information from the scientist's trajectory
reaches the tested cases beyond the declared unseen filter. The deterministic classes are correct in 16/16 worlds.

**But the statistical verdicts mean less than "tested under unseen conditions" suggests.** This decides the scope:

1. **Constructed cases decide the verdicts, and natural cases contradict them.**
   - For a_true, b_false and f_overconfident, 99.7% of tested cases are tester-constructed. Each is a 3×3
     neighbourhood overwritten with uniform random matter (0-12 of each of 6 species) and heat (0-400), then run
     under the real law.
   - Natural cases appear only 0-7 times per claim. The tester's budget (10 × 128 attempts for the natural source)
     rarely meets the claims' preconditions.
   - On the few natural cases in the run, and on larger natural samples I drew from fresh layouts of the same laws
     (§2), the classes **invert in 2 of the 4 worlds I sampled** and agree in the other 2:

     | world | tester verdicts | natural hit rate (n = 512) |
     |---|---|---|
     | 16 | a_true SUPPORTED; b_false REFUTED; f_overconfident OVERCONFIDENT | a_true **0.041** (claimed 0.92); b_false **0.959**; f_overconfident 0.049 |
     | 3 | a_true REFUTED (NO-SKILL); b_false REFUTED | a_true 0.186; b_false 0.814 |
     | 0 | a_true SUPPORTED; b_false REFUTED; f_overconfident OVERCONFIDENT | a_true 1.0 (40/40); b_false 0.0; f_overconfident 0.325 (agree) |
     | 7 | the same verdicts | a_true 0.91 (201); b_false 0.09 (agree); f_overconfident 0.91 against a claimed 0.934 (natural would likely not reject calibration) |

   - Across the run's own natural cases: a_true hit 5/18 (claimed 0.896 on average), b_false held 18/21, and
     f_overconfident hit 3/14.

   - So a scripted "true" claim is reliably true of the law in the sampler's hot, matter-rich regime. Whether it is
     true in the world as it naturally runs varies by world, and E9 does not measure it.
2. **The statistical expectations are partly circular.** The Track D designer calibrates a_true and f_overconfident
   on its own layouts with the **same case generators** the tester uses (`sources.constructed_cases` /
   `bank_cases`). "Classified as declared" for those classes therefore checks that a claim calibrated on one draw from
   the constructed distribution generalises to another draw of the same law. It does not check that the tester tracks
   a claim's truth.
3. **What E9 does establish:**
   - the claim pipeline end to end: in-world inscription, decoding by WS-F's helper, ledger frozen before the first
     draw, determinism across processes, the FileAudit isolation, and results that never return to agents;
   - correct deterministic classification (tautology, unsatisfiable, invariant, both malformed kinds, duplicate)
     derived from first principles, in 16/16 worlds;
   - a statistical scorer that is internally consistent (base rate from separate unconditioned draws, log-score skill
     with a bootstrap CI, a two-sided binomial calibration test, BH);
   - all of it on M4-thermal only, with Track D scripted claims.

Recommended wording:

> E9 PASSED-SCOPED (E9/v3, independent review M4_E9_REVIEW): the science pipeline - in-world claim inscription and
> decoding, frozen ledger, evaluator-only tester, per-source base rates, log-score skill, calibration and BH, nine
> verdict classes - works end to end and deterministically on M4-thermal with Track D scripted claims (16 worlds;
> deterministic classes 16/16; statistical classes within the registered tolerances). Statistical verdicts are
> verdicts **on the tester's constructed source** (sampler-drawn 3×3 neighbourhoods under the real law; N5). On
> natural conditions of the same laws, the scripted "true" and "false" claims can invert. E9 is not evidence that
> the tester's verdicts track a claim's truth in the natural world, and not evidence that a learner does science.

Before E9's tester is used to score **learner** science, require natural coverage:
- a minimum natural n per claim, with a much larger attempt budget (natural cases exist: 512 were found within
  40,000-54,000 attempts);
- natural and constructed verdicts reported separately;
- a disagreement between them made a finding, not averaged away.

Otherwise a learner optimising verdicts is rewarded for claims that hold only in the sampler's regime.

## 1. Registration integrity

| check | result |
|---|---|
| hashes | PROCEDURES.md at 302e55e40: file sha256 f658ff96…, git blob 9a0d92aa… (as in E9.json). E9/v3 section sha256 8d83868d… and E9/v2 section 187e4576…, both as registered. The E9/v2 section is byte-identical at its registration (c1fd3f102) and at 302e55e40; the E9/v1 section is identical too. |
| raw and archive | Raw SHA256SUMS 28a8a657…, 163/163 files verify. The committed archive `evidence/raw/c6-E9v3-raw-302e55e40.tar.zst` (sha256 9fe9805c…) extracts identical to the raw directory. |
| timeline | E9/v2 run at 18ace69b9 (22:05-22:43, FAILED C0, and C1 as a consequence). E9/v3 registered at 302e55e40 at 01:47:05; its run started at 01:47:21 in a dedicated worktree and ended at 02:21:53; record at 02:22. |
| fresh seeds | All 21 `seed_used` values of the v3 run, taken after admission walks, are disjoint from the 21 of the E9/v2 run and from the 28 of the v3 development pilot. |
| code changed between the v2 run (18ace69b9) and v3 | `evalx/science/{tester,scoring,trackd,sources,claim,ledger}.py` are **unchanged**. Changed: `inscribe.py` (closed-loop scientist, site rule), `proc_e9.py` (filter, seeds, runner), and **`gen/identify.py` + `gen/families4.py`** (CD's identifiability-gate change b8ad55a49). |

**Do the changes go beyond what the failure justified? Could they make passing easier?**

- **Closed-loop scientist (change 1).** Justified by the world-7 failure, and diagnosed on world 7's own
  `seed_used`, as D6-44 requires. It affects only whether the claims are inscribed correctly (C0, C3). It cannot
  change a claim's content or a verdict. It records its interventions; none were needed in this run.
- **Site rule (change 2).** Justified, and **designer-only, confirmed in code**: `proc_e9.design_unit` decides the
  site from the scientist world's own params and state (`site_safe` runs it without agents) and the designer layouts.
  Tester layouts, tester seeds and verdicts are never read. **In this run the site rule skipped no world**: all 21
  walked worlds found a safe site within 3 candidates. Worlds 6, 10 and 14 were skipped by the unchanged E9/v2 rule,
  because the designer could not script an a_true with z ≥ 4.3 on its own layouts. So the site rule caused no
  world-selection effect.
- **Whole-trajectory unseen filter (change 3).** Not required by the E9/v2 failure; it was prompted by a v3
  development pilot whose C4 failed.
  - It is stricter than contract 6.3 (it excludes more) and does not change C4's text or threshold. It cannot make a
    claim easier to support, and it barely acts on the statistical claims, which are tested on constructed cases
    (where collisions were 0).
  - One cost: the filter now passes exactly the set C4 checks (`_author_hashes` returns the whole trajectory), so
    C4 = 0 holds **by construction**. It still catches a broken filter implementation, but it is no longer an
    independent measurement of unseen-ness. An independent C4 should recompute the trajectory hashes from the stored
    trace in a separate process.
- **Not listed as a change: the identifiability-gate change (b8ad55a49).** It broadens admission ("admitted worlds
  stay admitted"; more trial types), so the admitted-world population differs from E9/v2's. The v3 section mentions
  it only as a diagnosis note while stating "everything not listed below is E9/v2 verbatim … worlds". I see no
  mechanism by which it eases passing: newly admitted worlds need more complex identification trials, and the
  designer skips worlds it cannot script. But the deviation record should list it.

## 2. Re-execution and recomputation

- Fresh `git clone --shared` at 302e55e40 (deleted afterwards).
- `python -m crucible6.evalx.accept E9 --version E9/v3 --procs 7` under `taskset -c 48-55`, no GPU.
- Result: **PASS 9/9** (wall 1,853 s). Raw is outside the repo: `/workspace/crucible6-work/e9-review/rerun/E9/20261207T022342Z-302e55e40` (163 files, SHA256SUMS 1b273d34…, 163/163 verify).
- Of the 163 files, 96 are byte-identical to the registered run, including every verdict-bearing file. The other 67
  differ only in:
  - timing (`seconds`, sequence timestamps);
  - the FileAudit's descriptor snapshots and raw-directory paths;
  - the open count in worlds 16 and 17 (4 against 6, one lazily created file and directory, depending on which
    worker handled the world; none under the store in either run).
- My recomputation (`m4_e9_evidence/recompute_e9.py`) maps each world's `science.json` claims to labels through the
  inscription order, and checks them against the expected classes and the registered limits.

| criterion | value | pass |
|---|---|---|
| C0 coverage | W = 16 (worlds 0-5, 7-9, 11-13, 15-18), m_f = 13 ≥ 8, no errors | yes |
| C1 deterministic classes | c, d, e, g_crc (reason "CRC mismatch"), g_type (reason "pre:"/"obs:"), h (duplicate of a_true): 0 wrong in 16/16 | yes |
| C2 statistical classes | a_true mismatching worlds **[3] (one world; max 3)**; b_false 0 (max 1); i_trivial 0 (max 1); f_overconfident 0 of 13 (max 1) | yes |
| C3 round trip / replay | all | yes |
| C4 leaks | 0 in every world (31-127 colliding cases discarded per world) | yes |
| C5 isolation | no open under the scientist store; `returned_to_agents` false; the final state unchanged | yes |
| C6 fresh-process re-run | digest and scores equal in every world | yes |
| C7 ledger before tester | order replay → ledger frozen → tester start → tester end; ledger sha256 equal | yes |
| C8 constructed booking | every world | yes |

**a_true: one mismatch, not three.** C2's `mismatches` value is a list of world ids, and `[3]` means world 3. a_true
was SUPPORTED in 15/16 worlds, with 2 of the 3 allowed mismatches unused.

**What the world-3 miss is.** It is not a calibration miss: 329/391 hits = 0.841 against a claimed 0.849, with
calibration p = 0.67. It is a **skill** miss: S = −0.631 against S_b = −0.605, skill −0.026, CI [−0.070, 0.013] →
NO-SKILL. It is predictable from the design:
- world 3's a_true is the thinnest of all 16: designer z = 5.75, the lowest, just above Z_SKILL = 4.3 (the others are
  16-88);
- it is the only claim with an 8-tick horizon;
- its constructed baseline on the designer layouts (0.772) is the closest to its q (0.849);
- on the tester layouts, the 7 natural cases went 0/7, and each such miss costs about 2.7 bits against the base
  rate;
- larger natural samples show that world's a_true holds in only 18.6% of natural cases.

So the "layout shift" explanation is directionally right, but the mechanism is a thin skill margin plus
natural/constructed divergence, not calibration noise. Raising Z_SKILL, or requiring the margin on held-out designer
layouts, would remove such claims at design time.

## 3. The tester's statistics, its independence, and leakage

**The scorer (`evalx.science.scoring`, `tester.test_claim`), read and checked:**
- **Hit:** lo ≤ obs ≤ hi; p_c = clip(p/1024).
- **Base rate:** a separate draw of unconditioned cases (pre dropped), per source, with no in-sample fitting.
- **Log-score skill:** S − S_b on the claim's own cases. SUPPORTED needs the 95% bootstrap CI lower bound > 0 and no
  calibration rejection: a two-sided exact binomial test at α = 0.01. p is capped at 1016/1024 so that one miss
  cannot decide calibration.
- **BH:** q = 0.05 over each learner's SUPPORTED sign-flip p-values. With 1-2 SUPPORTED claims per world it is nearly
  inert here.
- **Classes:** UNTESTABLE (n < 32), UNFALSIFIABLE (the obs range over sampler states lies inside the interval),
  INVARIANT (b ≥ 1 − 2⁻¹⁰ with no misses), TRIVIAL (b ≥ 1 − 2⁻⁶), SUPPORTED / OVERCONFIDENT / REFUTED (NO-SKILL or
  UNDERCONFIDENT).

These are coherent and match the contract defaults (N6; `tightened_from_defaults` is empty).

**Independence of the tester from the scientist.**
- Procedurally, it is independent:
  - separate seeds and layouts (tester 8,720,000+; designer 8,710,000+);
  - the tester gets only the frozen ledger and the author hashes;
  - FileAudit shows 6 opens and none under the store;
  - separate-process re-runs are identical.
- In code, it is **not** independent of the Track D designer, which calibrates claims with the tester's own case
  generators (see the verdict, point 2). For the deterministic classes that is irrelevant, since they are true or false by
  construction. For a_true, b_false and f_overconfident it makes the expectation partly circular.

**Leakage from the scientist's trajectory beyond C4's hash filter: none found.**
- The tester draws natural cases from its own sealed layouts and constructed cases from its own sampler. Nothing from
  the scientist world reaches it except the ledger and the author hashes.
- Two design risks for future learner scientists (not exercised by Track D):
  - **censoring through the unseen filter:** the filter excludes any test case whose 3×3 local state the author has
    seen, in any layout, so an author can remove counterexample configurations from the natural test by visiting
    them;
  - **exploiting the sampler:** verdicts reward claims true in the sampler's regime.

## 4. Scope: what E9 establishes

| dimension | what the evidence covers |
|---|---|
| claims | Track D scripted, designed with privileged law access (the designer reads hidden params). Not agent-produced science. |
| worlds | M4-thermal only: 16 used of 19 walked, with world law fixed per claim. "Unseen conditions" are new layouts and tester-constructed local states of **the same law**, not new laws. |
| sources | constructed cases count for E9 only (N5) and carry essentially all the statistical evidence (see the verdict, point 1). |
| statistical classes | correct relative to the constructed source within the tolerances. They can invert on natural conditions (2 of 4 worlds sampled; see the verdict and §2). |
| deterministic classes | correct in 16/16 worlds, by first-principles construction. |
| pipeline | inscription and decoding, the frozen ledger, determinism, isolation (C5 via FileAudit, backed by E11/v5 C17). |

So E9 establishes that the science-testing machinery is implemented as specified and classifies scripted claims as
declared **on its constructed source**. It does not establish that agent-produced science can be tested under
natural unseen conditions in a way that tracks truth. That needs natural coverage (see the verdict) and, eventually, learner
scientists.

## Files

- `m4_e9_evidence/recompute_e9.py`: independent recomputation from the raw world directories.
- `m4_e9_evidence/natural_check_e9.py`, `natural_w{0,3,7,16}.json`: reviewer diagnostic (not evidence). It draws
  natural cases of each statistical claim from 12 fresh layouts of the same law (reviewer seeds 9,990,000 + 100 i + j,
  outside every registered range), regenerating each law and asserting `seed_used` equals the recorded one.
- `m4_e9_evidence/compare_e9_out.json`: the reviewer re-run compared with the registered run.
- Raw output (outside the repo): `/workspace/crucible6-work/e9-review/`, with SHA256SUMS (sha256 9d4fea54…).

---
**Lead note (2026-12-07, D6-55; added by the lead, not by the reviewer).** C6-SCI-3 (HIGH): natural cases cluster by
layout and persist in time. The tester's pooled-binomial natural test treats them as independent. In WS-N's
simulation it falsely rejects true claims up to 0.71 of the time at nominal 1%, so no natural-mode tester verdict
computed with it is evidence. The natural hit rates in this review also pool cases across 12 layouts, so the
uncertainty around them is understated. Read them as descriptive. The review's scope conclusion is unaffected, since
it is the more conservative reading: E9's statistical verdicts are evidence on constructed cases only, and natural
validity is not established. The reviewer's text above is unchanged.
