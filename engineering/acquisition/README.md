# Which part of experience should a new problem inherit?

The main result is in [DISCOVERY.md](DISCOVERY.md#abstraction) and [LOCAL.md](LOCAL.md). These are independent CPU experiments on acquisition. Neither Claude worker was modified or run. Each panel has its own scale and task distribution. A win here cannot be compared numerically to an AgentRS worker score.

## Why change the algorithm?

The old GPU average hides concentration of the error. In the public [arena records](https://github.com/fnstggl/agentrs/blob/459326337c19a530f73f79c913b5cfbb58b7db1a/swm/results/swm3/v3/RESULTS.jsonl), the investigator won 2 of 27 order problems and tied 5. Its mean loss was 0.37935 versus 0.31598 for the alternative. On the other 69 problems its mean advantage was 0.02456. Total losses relative to the alternative were +1.7110 and −1.6943, leaving near equality. On order problems, preserving a selected value can destroy its address. The [independent order study](order/README.md) tests this explanation on a new generator. The worker can represent some positional operations, so this comparison alone cannot tell us why it failed.

The [CPU revision procedure](https://github.com/fnstggl/agentrs/blob/56fdedcedba8442a4a078a5240f828c3316da077/swm/src/swm2/v3cpu/relations.py#L54-L169) revises similarity scales, kernel mixture weights and regularization after observing its own errors. In the [body exchange experiment](https://github.com/fnstggl/agentrs/blob/56fdedcedba8442a4a078a5240f828c3316da077/swm/src/swm2/v3cpu/bodies.py#L132-L153), previous problems determine the retained graph. Those revision steps cannot insert a new operation into that graph. The learner can still represent some nonlinear functions using its raw columns. The [state deletion control and pair diagnostic](https://github.com/fnstggl/agentrs/blob/56fdedcedba8442a4a078a5240f828c3316da077/swm/results/swm3/investigation/FAILURE_LEDGER.md#L1069-L1102) motivate jointly evaluating which inputs matter and what they mean. The [GPU routing intervention](https://github.com/fnstggl/agentrs/blob/380f2b6ff48edf175d31a16a78addbfa98a50988/swm/results/swm3/v3/LEDGER.md#L885-L896) shows that role assignment matters with the operations supplied.

## A mechanism that can learn from different answers

Imagine eight knobs with five settings each. Two matter in an unknown order. Each ordered pair gives a 5 × 5 table of possible settings. A machine returns one of four symbols. On the main grouping task, some of the 25 combinations always behave alike within the machine, but the mapping from groups to symbols is drawn again on every new problem. No two of these mappings within a stream are equivalent under renaming. Replies include a 2% chance of uniform replacement. The host withholds ten of 28 unordered pairs from practice.

The investigator receives the two-input language, alphabets, noise model, and task boundaries. It receives neither the relevant inputs nor the grouping nor its size. The host chooses eight groups. Each new question is scored against its unseen reply. Outcomes for the 48 questions never train the learner.

1. [Discover a grouping](abstraction.py). Start with 25 independent cells. For a candidate grouping, sum over all four possible symbols for each group and all 56 possible ordered input assignments on each practice task. Sum log evidence across tasks. Greedily merge the two groups giving the greatest improvement if the gain exceeds one plus the log of the number of candidate merges. This threshold is an engineering choice. A greedy search can miss a better partition.
2. [Learn the new task](binding.py). Reset all symbol beliefs. Each reply multiplies the weight of each input assignment by its predictive probability and updates the label probabilities of the affected group. Average predictions across assignments. A single observation now informs several table cells whenever that relationship holds.
3. [Allow an old group to be partly wrong](local.py). A cell inherits its group label with probability 1 − r. Otherwise it draws a separate persistent label. The new task can contradict one cell without suppressing the rest of the group. Average over r in {0, .125, .375, .75, 1} and over the input assignments. Both endpoints are tested against their standalone implementations. The extra-practice arm learns a prior over rates from 256 additional replies in the new condition with a supplied start boundary. It does not detect that boundary.

With observed counts n(i,c), the likelihood for cell i having true symbol c is proportional to L(i,c) = ((1 − noise + noise/4)/(noise/4))^n(i,c). A group with symbol g contributes the product over its cells of (1 − r)L(i,g) + r mean_c L(i,c). Average this product over g, multiply across groups, then average over input assignments. This computation integrates unobserved labels directly. Inference is exact under the proposed redraw model, while the benchmark changes assignments by permutation. The model is an approximation to the host.

## What the evidence supports

- Across 12 independent streams of 32 recipients each, the learned partition matched truth up to swapping roles in 11/12 streams at 16 practice tasks and 12/12 at 64. At 16 observations per recipient, mean accuracy was 59.3% from scratch, 59.0% with the shared response template, and 87.9% with the learned grouping. Permuting the learned grouping cut accuracy to 43.0%. Under new readouts, loss with 16 observations and the learned grouping was 0.292 versus 0.471 with 32 observations from scratch. The 64-task model first used 2,048 practice replies. Gains from 16 to 64 practice tasks were small. At one or two recipient examples the improvement was also small.
- In that same study a changed grouping made forced reuse harmful, 43.6% against 59.1% from scratch. These two conditions use independently drawn bindings and noise. Compare arms within condition. The subsequent local study pairs these draws between conditions.
- In the new paired panel with four cell assignments changed per task, local exceptions reduced 16-observation loss from 0.8471 for whole-model selection to 0.7308. A fixed 12.5% redraw model did better here at 0.6809. With the original groups intact the frozen model won. With a full shuffle the local model still trailed scratch. As an exploratory sensitivity check, weighting the three conditions equally gives 0.680 for local vs 0.735 for the best single fixed rate tested. That ranking depends on the distribution of changes.
- The invariance across tasks was deliberately built into the generator. These experiments show how to extract it inside a supplied hypothesis class. A faster universal learning algorithm, an all-in compute advantage, human efficiency, and recursive self-improvement all remain open.

## Other experiments and failures

- [Earlier panels](PANELS.md) cover Boolean controllers, an independently implemented relay, SQLite query plans on synthetic data, a learned belief update, and recombination. Prior experience can harm unfamiliar systems. See [protocol](PROTOCOL.md) for the sequence of exploratory decisions. These are local design notes, with no external preregistration.
- [A recurring table, active probes and memory](DISCOVERY.md) show a simpler case where most gains saturate by 16 previous tasks. Learning which two knobs matter and learning the right predictions are different objectives. Targeting future answers improved on targeting input identity. The cheap maximum-entropy choice was competitive. The continual study uses an expanding archive. It cannot establish bounded-memory continual learning.
- [Order diagnostics](order/README.md) use supplied selector models and fresh streams. Their results are separate from the worker's historical scores.

## Reproduction

Run from this directory with Bash, Python and NumPy. Original versions were Python 3.12.16, NumPy 2.3.5 and SQLite 3.55.0. SQLite plans and host timing can differ. Use a clean copy for regeneration.

~~~sh
bash reproduce.sh --verify
bash reproduce.sh
~~~

The first command checks unit tests and reconstructs reports from the compact committed data. The second regenerates the seven initial panels and the local exceptions follow-up with all controls. Per-stream TSVs and the order study's per-world TSVs allow arithmetic checks without training. Rerunning replaces generated outputs, including measured CPU times. See the separate order instructions to regenerate its raw draws. Source-study clocks include failed arms in each reported comparison and omit development runs and process setup. The conditions have different training and inference costs.

For the retrospective audit, run python audit.py GPU_PATH CPU_PATH with the public v3 RESULTS.jsonl linked above (only v3_arena_cnf0, v3_usual_cnu0 and v3_memory_mem0 are required) and the public [CPU record](https://github.com/fnstggl/agentrs/blob/3c64aa29f982356627af241b1dd86de71c9bbff3/swm/results/swm3/v3cpu/SCREEN_revise.json). Never supply sealed records. No private data or model checkpoints are included here.
