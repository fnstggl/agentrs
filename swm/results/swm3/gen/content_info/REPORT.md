# content_info: how much information about a NEW family's solution can experience carry, and at which granularity?

Swarm researcher `content_info` (lens: DreamCoder / library learning / structure mapping). Offline, free: no model
calls, sandbox only; 2026-12-17. Unit of inference: the family (24 D24 families; 22 have a correct program in the logs).
All intervals are family-clustered bootstrap 95% (4,000 resamples). Task content (programs, grids, ids) stayed in the
container scratchpad; the JSON files beside this report are count-only (families as ordinals).

**One-line answer.** At every granularity I could measure (whole solution, colour-re-fitted solution, AST sub-tree
idioms, identifiers), a library of correct programs from other families, even 21 other ARC-AGI-2 evaluation families
(the same distribution), carries no information about a new family's correct program beyond what the generator's own
WRONG programs carry. The excess is at most 1.5 points of description length (upper 95% bound 2.8) at 20 families.
Information about a family's solution does exist in that family's OWN proposals, and the partial credit the learner
can see points to it. So content can be exploited only within a family. Cross-family experience can enter only as
process statistics.

## 1. Theory (formal)

Notation: `h*_f` is a correct program of family `f`, `D_f` its examples, `theta` the generator, `L` a library made from
experience. Content transfer at granularity `g` requires `I_g(h*_f ; L | D_f, theta) > 0`. Proxy used here:

    E_g(L) = C_g(h*_f | B) - C_g(h*_f | L)        (B: a byte-matched library of theta's own wrong proposals on other
                                                    families = what theta already emits: style, boilerplate, primitives)

where `C_g` is the zlib preset-dictionary code length (normalised by `C(h*_f)`), or minus the share of `h*_f`'s
name-abstracted AST sub-trees found in the library.

* A1 (the proxy can see content when it is there). Calibration: ONE other correct program of the SAME family compresses
  `h*_f` by 32.9% [29.0, 36.9]. One correct program of another family compresses it by 15.3% [13.7, 16.9]; one stream
  program by 11.0%. The share of sub-trees with at least 20 nodes is 8.8% vs 0.2%. So same-family content shows up as
  +17.6 points and as about 40 times the large-sub-tree sharing.
* A2 (B controls style). B has the same model mixture, the same boilerplate and the same primitive vocabulary as the
  libraries, but none of its programs is correct.
* O1. E(STREAM, k=20) = +1.5 points [+0.1, +2.8]; E(EVAL: correct programs of the other held-out families, leave one
  family out) = +0.1 [-1.3, +1.3]. Large-sub-tree sharing (at least 20 nodes) is LOWER for both than for B.
* O2. Whole-solution transfer is zero, even within the evaluation distribution and with colour re-fitting (section 2a).
* O3. The primitives the correct programs need are in the stream library (95% of their idioms). theta already writes
  them unaided: 91% of correct programs share a sub-tree of at least 10 nodes with a stored helper, yet helpers were
  called 0 times, and B contains the same idioms.
* **Conclusion.** For ARC-AGI-2-like families, cross-family experience of 25 families or fewer adds no usable content
  information to theta at any measured granularity. Each extra doubling of the library adds at most +0.7 points of
  description length (upper bound of the slope), so even DreamCoder-style abstraction over such a stream has nothing to
  compress that theta lacks.
* O4 (where content DOES exist). Wrong proposals of the SAME family carry +5.1 points [+1.9, +8.2] more information
  about `h*_f` than wrong proposals of other families (large-sub-tree share 2.6% vs 0.2%). The visible partial credit
  ranks them by that content: Spearman 0.44 [0.32, 0.55]; 0.16 [0.05, 0.28] controlling for length.
* **Corollary.** Generalisation that uses CONTENT must be within-family: search over the family's own partial
  hypotheses. Cross-family experience can only enter as PROCESS knowledge, for example how to allocate and seed that
  search (agrees with THEORY.md C2). Content-level cross-family transfer needs family overlap `q > 0` between
  experience and test. Here `q = 0/1,106` family pairs (95% upper bound 0.27%; 0.18% if the coordinator's stream x
  stream pairs are pooled), so 50% coverage of new families would need at least 255 (380) families even at the upper
  bound, and no finite number at the point estimate.

## 2. Measurements

Data: 5,315 of 5,386 calltable rows were joined with their programs (run + step + order, verified by length); 123
correct rows in 22 of 24 families (Haiku 10 families, Opus 19). Clean (no stream knowledge in the prompt) arms are
A, A_esc and R_gen.

### (a) Cross-explanation within the evaluation distribution (`cross.py`, `cross_summary.json`)
* 43 distinct correct programs from 22 families (at most 2 per family) were run on every other family's pairs plus its
  test pair (989 program x target pairs, 506 family pairs), each in three forms: as is; with grid-colour permutations
  (rank alignment and bijections of the top-4 colours, at most 12); with substitution of colour literals (at most 12).
  The same search was given to 24 control programs (random inconsistent arm-A proposals) and 25 stream programs.
* **Full explanations: 0 of 989 (0 of 552 wrong controls, 0 of 600 stream).** Pairs with at least half the changed
  cells right: 0. Pairs reproducing any single example: 2 (both are one family's program on one other family, 2 of 6
  pairs).
* Mean share of changed cells explained after re-fitting (shape-changing pairs judged against the best constant grid):
  correct 0.91%, wrong controls 0.64%, stream 0.76%. Correct minus wrong controls: **+0.27 points [-0.10, +0.75]**;
  correct minus stream: +0.16 [-0.12, +0.46]. The best source per target explains 8.6% [4.0, 13.9] of changed cells
  (more sources inflate this maximum).
* Bound: 0 full explanations in 1,106 family pairs (held-out x held-out here, plus stream x held-out), so `q` is at most
  0.27% per pair (rule of three).

### (b) Information at the primitive / idiom level (`compress.py scaling`, `scaling.json`, `extrapolate.json`)
Normalised zlib preset-dictionary gain, with libraries matched in BYTES (k units of 1,030 bytes), 8 random draws per
size, 29 targets in 22 families:

| library (k = 20, ~20.6 KB) | gain | AST share >= 10 nodes | >= 20 nodes |
|---|---|---|---|
| STREAM (25 verified stream programs) | 31.2% [28.4, 34.2] | 13.2% [10.6, 15.7] | 1.6% [0.6, 2.8] |
| EVAL (correct programs of the other held-out families, leave one out) | 29.8% [27.3, 32.4] | 12.6% | 2.0% |
| BASE (theta's own inconsistent proposals on other families) | 29.8% [26.7, 33.1] | 12.1% | 3.2% |
| STDLIB (generic Python of the same size) | 7.8% [7.1, 8.6] | 0.2% | 0.0% |
| STREAM, identifiers renamed (vocabulary removed) | 13.6% | 11.6% | 1.2% |
| STREAM, alpha-normalised library and target (structure only) | 30.4% | 13.1% | 1.6% |

* The k-curve (k = 1, 2, 4, 8, 12, 16, 20; gain 12.9 -> 16.8 -> 21.3 -> 25.9 -> 28.7 -> 29.9 -> 31.2%) rises and
  saturates. The B curve rises the same way. About 75% of the gain is "ARC-Python written by this model"
  (STREAM - STDLIB = 23 points). That share equals what theta's wrong outputs give.
* Excess over B: STREAM - B is -0.6 points at k = 1 and +1.5 [+0.1, +2.8] at k = 20; slope +0.51 points per doubling
  [0.32, 0.70]. EVAL - B is +0.1 [-1.3, +1.3]; slope 0.25 [-0.01, 0.51]. Renamed: STREAM_R - B_R = 0.0 [-0.4, +0.4].
  Structure only: +0.3 [-0.8, +1.4]. AST share of at least 10 nodes, STREAM - B: +1.1 [-1.2, +3.3], no k-trend
  (slope -0.07 per doubling).
* Stored helpers (7.8 KB) vs byte-matched B: +1.3 points [-0.2, +2.6]; AST share of at least 10 nodes +1.7
  [+0.1, +3.3] (`helpers_lib.json`).
* Extrapolation (log-linear, family bootstrap): matching ONE same-family sibling (17.6 points) needs 32 more doublings
  at the point slope (23 at the upper slope), i.e. 10^8 to 10^10 families. **Read this as "not at this granularity",
  not as a number.**

### (c) A granularity where experience carries information theta lacks? (`outcome.json`, `select_prior.json`, `idioms.json`, `within.json`, `crossslot.json`)
* Correct vs consistent-but-wrong Haiku programs in clean arms (6 families with both): compression excess over B
  -0.3 points [-1.4, +0.8]. AST share of at least 10 nodes: +5.4 [+1.7, +8.8]. This is one of about 10 measures on 6
  families: exploratory, probably noise.
* The library as a SELECTION prior (AUC within family; each distinct test output counted once):
  * Haiku, 6 families: normalised excess 0.44 [0.11, 0.78]; AST excess 0.83 [0.50, 1.00]; plain Occam 0.60.
  * Opus, 6 families: EVAL excess 0.83 [0.50, 1.00].
  * Pooled, 15 families: 0.74 [0.53, 0.93], CONFOUNDED by model style (most correct programs are Opus's, most
    consistent-wrong ones Haiku's).
  * Nothing survives a per-model reading.
* Idioms (22 regex detectors):
  * The stream library contains 95% [93, 97] of the idioms each correct program uses.
  * Fresh Haiku already uses the needed idioms in 27% of its proposals on that family, against 5% for unneeded ones.
    It uses them 6.0 points [0.0, 12.4] more on that family than on others, i.e. theta reads the need from D.
  * Correct programs' idioms are slightly LESS stream-typical than those of consistent-but-wrong ones: -2.3 points
    [-4.1, -1.1].
* **Within the family (the positive finding).**
  * Same-family wrong proposals carry +5.1 points [+1.9, +8.2] information about `h*_f` relative to other families'
    wrong proposals; P* is always taken from ANOTHER instance, so there is no lineage between them.
  * Visible partial credit ranks proposals by content (rho 0.44; 0.16 after controlling for length).
  * In 72% [66, 77] of repair calls, the instance's best-partial-credit program is NOT the program being repaired. It
    carries +3.1 points [+1.9, +4.5] more information about `h*_f`.
  * Repairs that came out correct had parents with +4.4 points [+1.2, +7.6] more content (10 families, 64 correct
    repairs).
  * Repairs of the instance-best partial program are correct 2.2% of the time (36 / 1,636) vs 1.5% (33 / 2,185) for
    repairs of other programs: family-level +1.7 points [+0.3, +3.9], 8 families higher, 1 lower, 15 tied. This is
    observational.

### (d) Experience size / diversity needed, and the architecture that would exploit it
* Family-level reuse: with `q` at most 0.27% (0.18% pooled), half of new ARC-AGI-2-like families are covered only with
  at least ~255-380 experienced families, and only if the corpus is drawn from a distribution that overlaps the test.
  ARC-AGI-2 evaluation is built for novelty, and the point estimate of `q` is 0.
* Sub-program level: the excess grows by at most 0.7 points per doubling, so no realistic stream reaches it.
* The architecture that WOULD exploit content if overlap existed is corpus-level abstraction plus a recognition model
  (DreamCoder wake-sleep): compress a corpus of hundreds or thousands of family solutions into reusable abstractions,
  and train a recognition model `D -> P(abstraction)`. Its value is bounded by `E_g(L)` measured against theta's own
  outputs (B), not against an empty prior. With an LLM generator, the pretraining corpus already plays the role of
  this library. The test to run before building one is the one here: `E(L) > 0` against B, at the target corpus size.

## 3. Hypotheses (mechanisms; each a subclass of EnsembleCarcLearner, active only when no stored member is live)

| # | mechanism | free offline test | verdict |
|---|---|---|---|
| H1 | Library learning: abstractions / helpers from experience shown or defined for the proposer (DreamCoder sleep phase) | E(L) against B: stream +1.5 [+0.1, +2.8], helpers +1.3 [-0.2, +2.6], EVAL +0.1 [-1.3, +1.3]; flat k-curve | **Rejected** at this scale (predicts the observed 0 helper calls) |
| H2 | Analogy / structure mapping: run stored solutions with re-fitted colour parameters as candidate members | 0 of 989 full; correct - wrong control +0.27 points [-0.10, +0.75] of changed cells | **Rejected** |
| H3 | Library likelihood as a selection prior: rank consistent candidates by C(p given L) - C(p given B) | AUC per model 0.44 [0.11, 0.78] (Haiku) to 0.83 [0.50, 1.00] (Opus, 6 families); pooled result model-confounded; selection is not the bottleneck (any-correct ~ solved) | **Not supported** |
| H4 | **Family-local recombination ("best-partial seeding")**: when a slot is repaired or restarted and its own program is not the instance's best visible-partial-credit program, one designated slot instead repairs the BEST partial program (cell diffs as now). Experience enters at the process level: the partial-credit threshold and the number of recombining slots are fitted on stream traces | best differs from own in 72% of repairs; best carries +3.1 [+1.9, +4.5] points more solution content; correct repairs' parents +4.4 [+1.2, +7.6]; repairs of the best program are correct +1.7 points [+0.3, +3.9] more often (8/1/15) | **Promising, weak, observational** |

## 4. The most promising candidate: H4 (family-local recombination)

* Expected effect: repairs are 73% of arm-A Haiku calls. Moving 72% of them from 1.5% to 2.2% correct gives about
  +0.35 points per call (2.8% -> ~3.15%, about +13% relative), i.e. +2-4 points solved. This is an upper estimate: the
  observational gain may come from the repaired conversation's own reasoning history, which a recombined slot does
  not carry. Risk: fewer distinct readings (about 5 per instance now). Hence only ONE slot recombines, and only above a
  partial-credit threshold.
* Minimal paid validation: arms A (fresh) vs A+H4, Haiku only, D24 x 2 replicates = 96 instances x 0.045 = **4.3 USD**.
  * Primary: per-call P(correct), and P(correct) of recombined repairs vs own repairs inside the A+H4 arm (about 1,000
    repair calls).
  * Guard: distinct test outputs per instance.
  * Honest power: 24 families resolve only about 1.5 points per call, so this run can FALSIFY H4 but cannot confirm
    +0.35. Confirmation needs about 4-6 times the families (V24 plus fresh seeds, about 20-25 USD).
* Falsified if: recombined-repair P(correct) <= own-repair P(correct) (point estimate, about 1,000 repairs); or
  per-call P(correct) of A+H4 < A; or distinct readings per instance fall by more than 20% with no gain in
  P(correct).
* Recurring branch: untouched. The mechanism acts only inside `_wave` when no stored member is live, and with an
  empty store it is request-for-request the baseline except for the seeded slot.

## 5. What would make me wrong

* The proxies are surface-level. Two programs that implement the same idea in different code share no compressible
  text and no sub-trees, so semantic overlap (the same concept, implemented differently) is invisible here. Partial
  guards: alpha-normalisation, idiom detectors, the same-family calibration (which the proxy does detect), and the
  coordinator's semantic GML schemas (also 0).
* B is a proxy for theta. It measures what theta EMITS, not what it could emit if prompted with a library. An
  experiment in which the stream library helps Opus (+8.3 points [-4.2, +22.9], RESULTS.md section 5) would contradict
  me if confirmed.
* Selection: correct programs exist only for the 22 solvable families, 19 of them through Opus. Style mismatch between
  Opus targets and the mostly-Haiku B would favour the libraries, not B, yet the excess is still about 0.
* The k range is 25 families or fewer. A threshold effect (the library suddenly holds a close relative) cannot be seen
  in a log-linear fit; only the family-pair bound speaks to it. On benchmarks with real family overlap (ARC-AGI-1, the
  recurring stream itself, worlds with shared mechanics) content transfer could matter.
* The H4 evidence is observational and small: 10 families for the repair-outcome result, 8/1/15 for the
  best-vs-not result. It could be a "good conversation" effect rather than a "good program" effect.

## 6. Files
Code: `swm/experiments/swm3/gen/content_info/`:
* `extract.py`: joins the calltable with program text (to the scratchpad only).
* `cross.py`, `cross_summary.py`: part (a).
* `compress.py`: (b) scaling, (c) outcome split, calibration.
* `select_prior.py`, `idioms.py`, `within.py`, `crossslot.py` (H4 tests: main, `cvc`, `rbn`), `helpers_lib.py`,
  `extrapolate.py`.

Results (count-only): `swm/results/swm3/gen/content_info/*.json`. Task-content intermediates (`progs.jsonl`,
`cross.jsonl`, `d24.pkl`) are only in the session scratchpad `/tmp/claude-0/s/454347990715/scratchpad/ci/`.
Everything here is exploratory: no measurement was pre-registered.
