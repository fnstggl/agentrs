# Next-generation track: summary (2026-12-21, DEV only)

## Status and scope

**Question.** Can accumulated experience improve the process by which the system acquires unfamiliar knowledge, not
just the efficiency of its search?

**Where the details are.**
- Every experiment, with its hypothesis, falsifier, result, competing explanation and decision: `NG_LOG.md`.
- The locked evaluation's decision rules, written before the runs: `NG_PREREG.md`.

**What this covers.**
- **Data:** DEV only. VAL_B and VAL_C were never opened, and their guards are unchanged. No result here is confirmatory.
- **Baseline:** L1 is kept unchanged and reproducible.
- **Changes to L1 code:**
  - two default-off hooks (an enumerator observer and its pass-through);
  - an optional `wide_pool` argument in `invent.gate_proposal`.
  - Their defaults are unchanged, and tests show K = 0 identity is exact.
- **Model spend in this phase:** $0.98 (ledger group p6lvd: teacher-assisted invention). The session total is $90.77
  of the $146 cap; no limit was changed.
- **Tests:** 103 pass in `tests/swm2/ws` and `tests/swm2/ng`, excluding `test_synth.py`; the full `tests/swm2/ng` folder
  (10 tests, including `test_synth.py`) also passes.

## What was built

| component | file | role |
|---|---|---|
| fast state (dual timescale) | `src/swm2/ng/fast.py` | evidence items from recent tasks; the query grammar is a Dirichlet posterior around the frozen slow learner's distribution. Optional feature-kernel retrieval. Modes: replace the conditioned phase, or a protected budget share. Exact identity with no evidence |
| near-miss evidence | `src/swm2/ng/nearmiss.py` | scores failed candidates by change-aware agreement, with identity and blank controls and a cross-demonstration minimum |
| priors and description length | `src/swm2/ng/prior.py` | per-type Dirichlet posteriors and bits |
| controlled environment | `src/swm2/ng/synth.py` (agent) | template / compose / negative families over the base DSL; tasks are hard for the innate grammar but identifiable |
| practice-mode invention | `experiments/swm3/nextgen/ng_inv_leveld.py`, `src/swm2/ws/practice_box.py` (agent) | teacher-assisted primitive invention during Level D practice, sandboxed; the teacher only sees practice tasks |
| harnesses | `experiments/swm3/nextgen/ng_*.py` | Level D with sham / irrelevant / permuted / equal-compute controls; bits loop; search validation; stream; retention; meta-learning; structure; decomposition |

## Causal bottleneck report (what limits acquisition of unfamiliar knowledge here)

| bottleneck | evidence | size |
|---|---|---|
| 1. **Representation reach** | Of 40 EVAL_C queries, only 13 were ever DSL-correct, and 25 have no base-DSL program within 100k evaluations; the frozen LLM solves 17 of those 25. Level D at E0 reaches 12 of the 13; E1071 sits at 11. Neither 14× search, practice nor teacher invention gets past the ceiling (+1 query in total). | binding for unfamiliar concepts |
| 2. **Little transferable structure at the level of the support given** | Same-family programs save 4.2 bits; same-concept, other-family programs save 0.4; other concepts cost 0.9. There are 635 families in 1,071 tasks (median 1 per family). | caps concept-level Level D |
| 3. **Bootstrapping: transfer only after a support task is solved** | Synthetic: within a family, transfer is all-or-nothing until one support is solved; near-miss evidence breaks the deadlock (compose 25 → 45 / 55). Real: only 2–8 of 16 support tasks are solved. | large where structure exists |
| 4. **The slow update rule** | Failures change nothing except the input grids that dreams are drawn from (permuted feedback gives the same E0 practice gain as true feedback). Sleep noise is up to ±2. New evidence is diluted to 1/(N+1). | dominates Level D curves at E1071 |
| 5. **Interference from a growing memory** | Fast retrieval displaces programs the slow phases would find: stream 242 vs 259 verified; retention 228 vs 239 at the needed budget. The kernel's experience-fitted normalisation switches adaptation off on novel tasks (synthetic E1071). | moderate |
| candidate ranking | at most 1 task of headroom (cycle 1) | small |
| parent-child structure | +1.3 bits against retrieval's +3.4 | small at this scale |

## Milestones

| milestone | status |
|---|---|
| 1. Reproduce positive transfer; causal reasons Level D failed | **done**: WS4 reproduced exactly; reasons 1–4 above, each with a control |
| 2. Rapid adaptation where shared latent structure exists | **demonstrated** (synthetic): 0 → 13 / 55 after one support (template), 45 / 55 on unseen compositions with near-miss evidence; the negative control is flat |
| 3. Meta-training beats ordinary supervised recognition, retrieval and local target-only training | **partly**: a meta-trained read rule beats uniform local training and fixed retrieval on held-out families (search: 243 vs 219 vs 166, oracle 259), and on real data it beats the default at tight budget (89 vs 79 at 1k). It does not transfer across domains, and the learned gate adds nothing |
| 4. More prior experience improves acquisition of unfamiliar targets | **not achieved**: the value of the same new experience falls with E in both orders (V at 1k: +42 / +16 / +3 and +60 / +18 / 0). G(1071) − G(0) < 0 in both orders. Synthetic T is equal at E0 and E1071 |
| 5. Expand absolute reach at generous budgets | **not achieved**: teacher-assisted practice made 1 never-solved query correct, with no net gain; the fast path does not raise coverage at 20k |
| 6. Retain previous behaviour (≥ 98% at matched compute) | **not achieved at the needed budget** (slow 97.2%, slow + fast 92.7%, protected 94.3%); met at 5k by the slow learner (99.2%). The verified corpus keeps 258 / 259 demonstration fits |
| 7. Replicate on an independent benchmark | **not attempted**: no mechanism met the bar that would justify it |
| 8. Exceed the strongest comparable baseline | **not achieved**: the frozen LLM gets 27 / 40 on EVAL_C against the learner's 11–12 |

## Engineering targets (each separately)

| target | result |
|---|---|
| ≥ 30% fewer target experiences to reach matched accuracy | **No** on EVAL_C (ceiling). On synthetic, near-miss evidence reaches the verified-only fast learner's K = 8 compose accuracy (25) by K = 2 (28): about 75% fewer, within a family, with no E-dependence |
| ≥ 30% lower acquisition compute at matched performance | **At E0 only.** Retrieval at 1k (79 / 127) beats the slow learner at 5k (42). Against E512 there is no saving (80 vs 79 at 1k) |
| ≥ 10 pp on unfamiliar tasks at fixed compute | **No.** EVAL_C: 0 at E1071. On later experience tasks at E512, 5k: +5.5 pp (main) and +2.3 pp (shuffled) |
| ≥ 98% retention at matched compute | **No** at the needed budget; yes at 5k for the slow learner alone |
| increasing acquisition efficiency over checkpoints | **No**: V(E) decreases; the only increasing quantity is the read rule's quality with more training episodes (bits 9.1 → 9.9; search at 1k 85 → 89) |

## The twelve questions

**1. What was fundamentally preventing generalisation?**
- **Representation first.** Unfamiliar concepts are mostly outside the DSL.
- **Then the structure of the experience.** What is shared lives at the level of generator families, which rarely recur,
  not at the level of the concepts the support is grouped by.
- **Then the update rule.** It learns only from solved tasks, re-randomises at every sleep, and dilutes new evidence
  into a large corpus.
- The learner did learn: a better search prior. But that prior saturates, and nothing in the system learns new
  representations autonomously.

**2. Which architectural changes actually addressed it?**
- **The fast timescale** (episodic evidence around a frozen slow learner) addresses plasticity and dilution:
  - it acts after one observation;
  - it adapts strongly where structure exists (synthetic);
  - at E0 it equals the E512 slow learner's tight-budget performance with no training.
- **Near-miss evidence** addresses bootstrapping where structure exists.
- **A meta-learned read rule** addresses "which experience should transfer" in-domain.
- **Nothing addressed representation reach.** Teacher-assisted invention during practice gave 1 query.

**3. How much came from parametric learning?**
- **The slow recognizer.** On 127 later experience tasks at 1k: 12 → 58 → 79 correct (E0 / E128 / E512). On EVAL_C at
  5k: 5 → 11.
- **The meta-learned read rule.** +10 at 1k on real data (79 → 89) and +24 / 300 on synthetic episodes over a uniform
  read.
- The learned gate: 0. Parent-child structure: not built (1.3 bits).

**4. How much came from non-parametric knowledge?**
- **Retrieval over verified programs with the innate prior** gives 12 → 79 at 1k, the same as the E512 recognizer.
  Combined with E512 it adds +1 (1k) and +7 (5k). The recognizer is largely a compressed version of this memory.
- **Library abstractions:** neutral (hybrid track).
- **Invented primitives (symbolic, teacher-assisted):** EVAL_B +8 / +2 in the hybrid track; EVAL_C nothing net.

**5. How much came from additional computation?**
- On EVAL_C, equal-compute search matches practice at K ≥ 16 at E0 (12 vs 12), and 14× compute adds nothing at E1071.
- Near-miss re-search within a task equals simply doubling the budget (22 vs 22).
- Two-stage near-miss decomposition is worse than equal-compute search (3 vs 22).
- Experience substitutes for search compute; it does not add capability beyond what compute reaches.

**6. Does the experienced system actually learn faster from new evidence?**
- **No.** Pre-registered L2: the value of the same new experience decreases with prior experience, in both orders.
- Level D: G(1071) − G(0) is −5.5 / −4.6 tasks.
- Synthetic: the fast learner's T is the same at E0 and E1071, and the slow learner's T shrinks (dilution).

**7. Does the effect grow with accumulated experience?**
- **Final accuracy does; the marginal value of new experience does not.**
- The one quantity that improves with more experience is the learned read rule (more training episodes give a better
  rule), and it saturates by about 180 episodes.

**8. Does it retain previous capabilities?**
- **The slow learner largely does.** Test-correct retention at E1071: 97.2% at the needed budget, 99.2% at 5k. The
  verified corpus keeps 258 / 259 demonstration fits.
- **The fast state reduces tight-budget retention** as memory grows (92.7%). Protected allocation halves the damage
  (94.3%).
- **Within an episode the fast path never loses a query, while the slow path does** (synthetic compose: 5 lost at E0,
  8 at E1071).

**9. Did it improve absolute capability or only search efficiency?**
- **Search efficiency only**, with one exception: teacher invention made one previously unreachable query correct.
- At generous budgets, coverage did not rise (stream 242 vs 259 verified; EVAL_C flat at the DSL ceiling).

**10. What is the strongest counterexample to my own explanation?**
- **Synthetic compose families.** With real shared structure, the fast learner plus near-miss evidence reaches 45 / 55
  on compositions never seen in support, from 8 supports. Near-miss evidence was useless on real data.
- This says the mechanisms are not inherently weak. The real data's structure, and the DSL, starve them.
- **Second counterexample:** at E128 Level D, 5 tasks of headroom and 16 relevant support tasks gave zero gain. That is
  consistent with "no concept-level information", but it could also be a learner failure that I have not isolated.

**11. Which experiment changed my mind most?**
- **The search validation of retrieval.** With no training at all, retrieval over the verified memory equalled the
  trained E512 recognizer (79 vs 79 at 1k).
- It recast the slow learner as compressed memory rather than an acquisition algorithm, and explained why the value of
  new experience falls with E: both read the same contents.
- **Close second: the permuted-feedback test.** The slow learner's practice gain survives wrong outputs, because it
  comes from the input distribution via dreams.

**12. What is the next highest-leverage direction?**
1. **Autonomous representation growth evaluated where it can matter.**
   - Learn reusable, slot-aware operators from failed and near-miss trajectories across families (the synthetic
     template result shows values learned as content, not slots).
   - Test on families whose unfamiliar rules need a new operator.
   - Measure whether representation growth gets cheaper with experience. Teacher-assisted growth showed diminishing
     returns: cost per adoption doubles in the second half of the stream.
2. **An episodic meta-learning objective trained on mixed, procedurally generated environments.** It should cover
   bootstrapping (near-miss evidence), relevance (the read rule) and slot abstraction together, with synthetic-to-real
   transfer as the gate. This is the only place where an outer loop measurably improved acquisition.
3. **For ConceptARC:** support streams grouped by shared computational structure rather than concept label, or a
   substrate (e.g. typed Python fragments) in which unfamiliar concepts are expressible. Otherwise Level D cannot
   measure learning-to-learn.

## Reproduce (container paths; CPU only unless noted)

```
cd swm/experiments/swm3/nextgen
python ng_leveld.py --run L1_main --ckpts 0,1071 --variants relevant,sham,irrelevant,search --ks 0,4,8,16 --qbudgets 5000,20000 --tag d1
python ng_leveld.py --run L1_main --ckpts 0,128,512,1071 --variants fast,fast_irrelevant,fast_perm --ks 0,4,8,16 --tag locked
python ng_learnability.py
python ng_surrogate.py --run L1_main --ckpts 0,128,512
python ng_search_validate.py --run L1_main --ckpts 0,128,512 --budgets 1000,5000 --variants slow,fast,shuffled,fast_recent
python ng_failed.py --run L1_main --budget 2000
python ng_residual.py --set exp_failed --b1 2000 --m 2 --b2 1000
python ng_stream.py --run ngF_main --workers 2
python ng_retention.py --run L1_main --E 1071 [--mode phase --share 0.25]
python ng_structure.py L1_main
python ng_synth.py --ckpts 0,1071 --workers 2 --qbudgets 5000          # agent harness
python ng_meta.py --n-train 60 --n-test 30 && python ng_meta_search.py --budget 5000
LVD_CAP=3 python ng_inv_leveld.py all                                     # paid: teacher-assisted practice (~$1)
```

## Limitations

- **Small samples.** Four EVAL_C concepts are four concepts. The synthetic environment has 11–12 families per kind
  and one seed. Several effects are 1–3 tasks.
- **Bits loop selection.** The description-length loop and the experience search validation use tasks L1 eventually
  verified, a selected set.
- **Not run:**
  - the synthetic environment at E128 / E512 and at 20k;
  - an equal-compute search control for near-miss evidence on synthetic families;
  - independent benchmarks.
- **Look-ahead in E0 feature scaling.** E0 kernel standardisation used feature statistics over all verified tasks:
  feature scales only, no programs.
- **Unvalidated replicate.** One cell of the shuffled-order Level D (T(1071, 16) = +1) contradicts the main order's −1.
