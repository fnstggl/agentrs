# Crucible 6.0 — independent review of the E6/v2 evidence (workstream N)

Reviewer: workstream R. Date: 2026-12-06. Under review: the registered E6/v2 procedure (ACCEPTANCE_MANIFEST
`8e3d0f7c0`; PROCEDURES.md section E6/v2 at `c6/n cfa3cd40b`, sha256 `529963af...e39af7`; procedure code
`c6/n 68bd8b5b2`), run at clean `a64920174`, which includes CD's law integration `17b1a1a75`. Evidence record:
`c6/n a47abb6d1 crucible6/evidence/E6.json`. Raw output: `/workspace/crucible6-runs/acceptance/E6/20261206T072112Z-a64920174/`.
CPUs 96-103. The fresh clone was deleted afterwards. Scripts and outputs: `docs/reviews/m2_e6v2_evidence/`.

## Verdict: **confirm, with scope limits.** E6 PASSES under E6/v2, with the meaning the lead registered.

E6/v2 shows that the generator produces hidden-law structures outside the training distribution **by size**: larger
and deeper compositions of the same 12-operator, typed law language over the same field reads. It does **not**
show new kinds of law at training sizes: novelty within the default limits is 0 (D1), and the default skeleton
support is exhausted by REF (§3). The novelty is not a fingerprint artefact. Both artefact arms are 0
(same budget 0/500, chemistry-only 0/200), and the skeleton is a coarse, canonical form (§3). The larger
conditions are mostly dynamically live. The causal attribution of record should be **D5**, not C7, and only part
of the D5 effect is graded modulation rather than a reaction switched off (§4).

**Other scope:**
* Generated worlds only.
* Nontriviality was measured in 300-tick runs with random-action agents, where excitation appears in 24% of
  OOD-LAW runs and bonds in 15%.
* Not a learner result (L2/L4).

---------------------------------------------------------------------------------------------------------------------

## 1. Integrity and process
* `sha256sum -c SHA256SUMS`: all 4 files OK. The sha256 of `SHA256SUMS` (`bc1b66ec...`) equals the record's.
* `PROCEDURES.md` at the run commit hashes to the pinned `529963af...`, with the same git blob as the record.
  `dirty` is false.
* Timeline:
  * text committed at 06:50 and registered at 06:51;
  * implementation committed at 06:55, so the code itself was not hash-pinned at registration — the text was;
  * CD's integration merged at 07:18, as the registration required;
  * one run, from 07:21 to 08:10 (2,973 s on 8 processes).
* Record `criteria` equal `result.json`; `failures.jsonl` is empty.

## 2. Criteria recomputed from the raw output (my own Wilson and bootstrap, `recompute.py` → `recompute_raw.json`)

| criterion | registered threshold | recomputed | record |
|---|---|---|---|
| C1 counts, valid non-empty `rx_cond` | 1000/500/200/200 | 1000/500/200/200, 0 SAME duplicates, all rows valid and non-empty | same |
| C2 OOD-LAW world_unseen | Wilson lower bound ≥ 0.50 | 195/200, [0.943, 0.989] | same |
| C3 SAME | Wilson upper bound ≤ 0.05 | 0/500, upper bound 0.0076 | same |
| C4 OOD-CHEM | Wilson upper bound ≤ 0.05 | 0/200, upper bound 0.0188 | same |
| C5 OOD-LAW − SAME | CI lower bound ≥ 0.40 | 0.975, CI [0.95, 0.995] | same |
| C6 non-constant among unseen-skeleton conditions | Wilson lower bound ≥ 0.50 | 439/669, [0.619, 0.691] (113 always true, 117 always false) | same |
| C7 firing changed vs all-true | Wilson lower bound ≥ 0.50 | 156/200, [0.718, 0.832] | same |

## 3. Re-execution from a fresh clone at `a64920174`
I drew a random 10% sample (`random.SystemRandom`, recorded in `rerun_sample_out.json`) of {'REF': 100, 'SAME': 50, 'OOD-LAW': 20, 'OOD-CHEM': 20} = 190
worlds. Each was regenerated and admitted, fingerprinted at every level, and run through the nontriviality runs:
the with-conditions, all-true and isolated (D5) branches, 300 ticks each. The OOD sets were given the RAW REF
vocabulary. Result: **190/190 rows are identical** to the raw `worlds.jsonl`, compared JSON for
JSON with no field excluded (the rows hold no wall-clock fields).

## 4. Adversarial checks

**Is the skeleton canonical, or is novelty a representation artefact (the R-E6-1 failure mode)?**
* **The artefact arms are clean.** The same-budget arm is 0/500 and the chemistry-only arm (different K and
  composition sizes, which inflated the v1 fingerprints) is 0/200. The skeleton does not see K, species, roles,
  constants or shift amounts.
* **The form is coarse, so it can only under-count novelty.** Children of every node are sorted, including SUB, LT
  and ITE, and operators are merged into arity classes. It cannot inflate novelty through operand order or operator
  identity. Same-operator associative chains are flattened.
* **Novelty is exactly "beyond the default size":**
  * 0 of the 669 unseen conditions lie within the default limits;
  * 669 of the 670 conditions beyond the limits are unseen (the one exception flattens back into a seen skeleton);
  * the 195 worlds with an unseen skeleton are exactly the 195 worlds with a condition beyond the limits.
  
  C2 therefore measures how often the OOD budget draws a condition larger than size 8 or depth 4. Given the budget,
  that is close to tautological. It is consistent with the registered interpretation and is not an artefact.
* **The large skeletons are near-unique** (509 distinct among 669), as expected combinatorially. They are not
  trivially reducible: the generator rejects constant and pass-through nodes, double negation and irrelevant
  subexpressions on a probe bank. On realistic fields, 230/669 (34%) are nevertheless constant (C6).

**Does REF cover the default support (37 skeletons)? Yes, completely.**
* I enumerated every BOOL-rooted tree of the typed grammar with size ≤ 8 and depth ≤ 4 under the same
  canonicalisation (`enumerate_support.py`). That gives **38** skeletons. REF contains 37 of them, all inside that
  set. The only one missing is `N(N(C(x,x)))`, double negation, which the generator rejects by rule.
* The REF vocabulary saturated at world 318 (condition 1,866 of 5,764). Two skeletons were seen only once
  (Good-Turing unseen mass about 0.0003).

**Do C6 and C7 measure genuine dynamical relevance? Should D5 be the attribution of record?**
* **C6 is weak but registered.** "Non-constant" means both truth values occur somewhere on the non-rock cells
  across 12 samples. That is necessary for a condition to matter, but not sufficient.
* **C7 over-attributes.** It compares conditions on against all conditions emptied, so a reaction's firing can
  change because other conditions, including seen-skeleton ones, were removed and the trajectory diverged.
  **30 of C7's 156 worlds are not confirmed** when only the unseen-skeleton conditions are emptied (D5). No world
  is counted by D5 but not by C7.
* **D5 is the right attribution: 126/195** worlds, Wilson 95% [0.577, 0.710]; over all 200 worlds, 126/200 with
  [0.561, 0.694]. Both clear the 0.50 threshold, so the verdict does not depend on the choice. **Record D5 as the
  attribution of record**, as a stated reading, since it is not a registered criterion.
* **What the changes are.** Across the 669 unseen-skeleton reactions under D5:
  * 354 are unchanged;
  * **174 are switched off completely** (0 firings with the condition, where they fire without it);
  * 117 are reduced but not switched off;
  * 24 increase.
  
  In **53 of the 126** D5 worlds, every change is a complete switch-off. In those runs the new law acts like
  deleting the reaction; whether it would gate differently under other conditions is not measured. Graded
  state-dependent modulation is shown in 73/195 worlds. That number is not a registered criterion and would not
  clear 0.50 by itself.

**Why did OOD-CHEM need 2.08 tries per world?** It is chemistry, not the law conditions:
* 72 of its rejections were "no reactions": the NA5 M5 K10 composition budget rarely produces atom-conserving
  pairs, as already seen for E6/v1.
* 115 were first rejected as "nondegenerate", as fewer reactions fire spontaneously; R = 2 in 39/200 worlds.

For comparison, REF needed 1.49 tries, SAME 1.45 and OOD-LAW 1.49. The rejection mix in OOD-LAW resembles REF's.

## 5. Recommendations
* State E6 as "PASSED (E6/v2): structural novelty by composition size within a fixed operator grammar".
* Keep D1 = 0 visible beside the verdict.
* Adopt D5 as the attribution of record, and report the switch-off versus graded split.
* For E6/v3, if new kinds of law at training sizes are the goal, this needs new primitives (operators, field
  families or rule forms) that the training budget cannot express.
* Measure nontriviality on fields that exercise excitation and bonds, for example with Track D construction or
  longer, agent-rich runs.

## 6. What I could not check
* Semantic equivalence of large conditions to small ones in general. The degeneracy filters and C6 cover only
  part of it.
* The batched backend's condition gate (an E10/v2 matter).
* Any learner's ability to infer these laws.
