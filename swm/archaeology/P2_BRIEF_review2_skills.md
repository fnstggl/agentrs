# Brief: second independent review of the fixed skills ladder (`swm/src/swm2/skills/`)

Read `swm/archaeology/P2_BRIEF_COMMON.md` first. Its rules bind you.

## Why

The first review (`swm/archaeology/P2_review_skills.md`) retracted the claim that a gmail skill had reached admitted_L2. The
ladder had also admitted a no-op skill, memorized literals, reversed lists, an unexercised DELETE and a forged
provenance. The skills-integration team has since implemented fixes 1–7 (§7 of that report) and the AppWorld protocol
gaps. Its own account of the changes is `swm/src/swm2/skills/CHANGES.md`. Do not trust that account: verify every change
against the code and by running it.

The paid skills re-synthesis (item A, `swm/archaeology/raw/P2_skills_impl/PREREG_item_A.md`) stays blocked until this
review says the ladder has no known loosening.

## What to do

1. **Diff review.** Diff `swm/src/swm2/skills/` from the commit the first review analysed (4bc65de) to HEAD. Classify every
   behavioural change as one of: bug fix, tightening, loosening, neutral. Pay particular attention to any loosening that
   was not called a loosening. For each, cite file:line.
2. **Fix verification.** For each of fixes 1–7, state whether it is implemented, partly implemented or missing. Give
   evidence from code and from a test you ran.
3. **Adversarial regression.** Re-run all of the first review's adversarial candidates through the *current* ladder from
   a fresh library, never one mutated in place. Its scripts are `swm/archaeology/raw/P2_review_skills/adversarial.py` and
   `provenance_forgery.py`. Every one of them must now be rejected at the stage the fix intends. Then write **at least
   six new** adversarial candidates aimed at the new code, for example:
   - equivalence tricks on ordered lists;
   - id tokenisation across write instances;
   - substring literals;
   - default-fill edge cases;
   - provenance with a matching ledger row but a wrong response digest;
   - an AppWorld login token or account alias.
   Report each outcome.
4. **Honest positives.** Run the ladder from a fresh library on the recorded smoke candidates (no new LLM calls). Report
   which of them it admits and at what level. It is fine if the answer is "none". Do not change ladder code to get a
   positive.
5. **AppWorld.** Check the step-aware literal-origin regression test against the recorded fixture traces. AppWorld data
   is read at run time from `/home/user/swm_ext`; never copy any of it into the repository, including your outputs.
   Report only counts and verdicts.

## Limits

- No paid LLM calls. Everything here is free replay.
- Write only under `swm/archaeology/raw/P2_review2_skills/` and `swm/archaeology/P2_review2_skills.md`. Do not edit
  `swm/src/`. If you find a defect, describe the fix; the owning team implements it.
- Ignore libraries, bundles and nested `.git` directories under `out/` (they are already git-ignored by the
  `out/` and `bundles/` patterns; keep yours under those names).

## Reply

At most 500 words, in this order:
- a verdict: is the ladder free of known loosenings (yes or no);
- a table of fixes 1–7 with their status;
- the adversarial results (old and new);
- the honest positives;
- any blocking defects, with file:line.

## Added at launch

- Code under review: HEAD b327813, diffed against 4bc65de.
- `CHANGES.md` itself flags one change as a loosening (L-1: an L2 argument field missing on the other instance takes its
  declared default), plus three smaller flagged changes. Rule on each one: is it a principled equivalence, or a loosening
  that lets a wrong skill through? Build at least one adversarial candidate that L-1 would wrongly admit, if one exists.
- The skills team's fresh-library replay says `send_gmail_message` reaches admitted_L2 only because of L-1. Check this
  independently. Its script is `swm/archaeology/raw/P2_skills_int/honest_positives.py`.
