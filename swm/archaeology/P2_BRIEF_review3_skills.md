# Brief: third independent review of the skills ladder (`swm/src/swm2/skills/`)

Read `swm/archaeology/P2_BRIEF_COMMON.md` first. Its rules bind you.

## History

1. **Review 1** (`P2_review_skills.md`) retracted an admitted_L2 claim and found 25 adversarial candidates that
   passed.
2. **Review 2** (`P2_review2_skills.md`) found every review-1 candidate rejected. Eleven new candidates still passed,
   along with seven blocking defects.
3. **The skills team says all seven are now fixed** (`swm/src/swm2/skills/CHANGES.md` §8, commit f941a9d). It lists
   its own remaining gaps:
   - N1b has no L2 case;
   - post analysis is syntactic;
   - the call site is reported by the skill's own process;
   - MIME defaults are left strict;
   - a memorised word that matches no argument is not held.

Treat every one of those claims as something to verify, not as evidence.

## What to do

1. **Verify each of review 2's seven blocking defects** against the code at HEAD and by running it: fixed, partly fixed
   or not fixed, with file:line.
2. **Re-run every earlier candidate** in a fresh library: review 1's (`raw/P2_review_skills/`) and review 2's
   (`raw/P2_review2_skills/`). Each must be rejected at its intended stage.
3. **Write at least eight new adversarial candidates** aimed at the new code. Prioritise:
   - the declared remaining gaps above, especially the call site reported by the skill's own process: can a skill
     forge its own call site to hide an unexercised write?
   - syntactic post analysis: a vacuous check that is not syntactically constant;
   - id-token digests: two different requests that canonicalise the same;
   - the "unverifiable" provenance path;
   - the new instruction-literal hold: false positives that block a legitimate skill, and false negatives.
4. **Check for over-tightening.** Build at least three honest, correct skills by hand from recorded traces, as
   controls only and never counted as learned. Show they are still admitted at the expected level. A ladder that
   admits nothing is not a pass either.
5. **Honest positives.** Run the fresh-library replay of the recorded smoke candidates and report what is admitted, and
   at what level.

## Limits

- No paid LLM calls. Write only `swm/archaeology/P2_review3_skills.md` and `swm/archaeology/raw/P2_review3_skills/`.
  Keep libraries, clones and bundles under its `out/` or `bundles/` directories, which are git-ignored.
- Do not edit `swm/src/`. Never commit, stash or check anything out.
- AppWorld data stays out of the repository: report counts only. Never touch held-out data.

## Reply

At most 500 words, in this order:
- verdict: is the ladder free of known loosenings that admit a wrong skill (yes or no);
- the defect table;
- old and new candidate results;
- over-tightening controls;
- honest positives;
- blocking defects, with file:line.
