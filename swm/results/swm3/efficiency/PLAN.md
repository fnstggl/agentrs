# Can a learner reach frontier-level capability without frontier pretraining? A test plan

Written after reading the proposal "How I would try to build frontier intelligence without frontier pretraining" and the papers it relies on.
Nothing below has been run yet. API spend for this plan: $0.

## 1. The claim, split into parts that can be tested

"Frontier intelligence" is not one quantity. It has three parts that are bought in different ways:

| part | what it is | can a better learning process replace reading it? |
|---|---|---|
| K, contingent knowledge | facts, language, conventions, APIs, history, the results of science | **No.** It is not derivable; it has to be read at least once. What can be saved is the cost of storing it: weights need on the order of 100 to 1,000 exposures per fact (Allen-Zhu and Li measure 2 bits per parameter after about 1,000). A memory that stores a fact after one reading can remove most of that cost (RETRO matched GPT-3 on the Pile with 25 times fewer parameters). |
| S, skill at acquiring new things | finding mechanisms, choosing experiments, building and reusing abstractions | **Possibly.** This is where the proposal's thesis lives, and where our program has worked. |
| C, compute at use time | search, sampling, test-time training | It can replace training compute (TRM, our searchers), but all of it must be counted. |

So the honest, testable version is: *a learner that stores knowledge after one reading and acquires skill through structured interaction reaches a given level of capability with much less total compute than standard training, and its advantage does not shrink as scale grows.*

That splits into five hypotheses, in the order they have to hold:

- **H1 sample efficiency.** It needs far fewer interactions than a neural learner to acquire unfamiliar mechanisms. Known to hold when the hypothesis language is given (EMPA, DreamCoder, our learners); open when the language must be learned.
- **H2 compounding.** The cost of acquiring the next new thing falls as more is known, on tasks nobody designed for the learner. This is what would make the advantage grow with scale instead of being a constant factor. **Our main question for twelve cycles; not shown so far outside worlds we wrote.**
- **H3 compute frontier.** Counting every cost, it reaches each capability level with less compute than standard training, at several scales, and the gap does not shrink.
- **H4 transfer.** What it learns in the training environments helps on real tasks it never saw.
- **H5 recursive improvement.** An improved learner is better at improving the learner (level 4 in the proposal). Not shown by anyone yet.

Without H2, structured learners give a constant factor in narrow domains, and constant factors in narrow domains have historically lost to scale.

## 2. What it would actually require

1. **A way to read knowledge once.** An episodic or retrieval memory for K, separate from the slowly trained skill (complementary learning systems).
2. **Environments with depth.** Many tasks whose solutions need *several* previously learned parts at once, that plain search cannot find. If one part is enough, a few related examples replace all other experience, and nothing compounds. This was the cause of our negative results.
3. **Cheap, verifiable feedback and the ability to intervene.** Millions of interactions, each checked automatically; the learner must be able to choose its experiments.
4. **Structure nobody wrote for the learner.** Worlds written in the learner's own language prove only that the mechanism can compound (our cycle 11), not that it does on real tasks.
5. **A representation that can express the mechanisms, and a way to grow it.** EMPA was given the game language; our learners were given their operations; 46% of ConceptARC tasks were never solved in ours. Learning the language is the unsolved part.
6. **Full cost accounting at several scales**, against standard training on the same tasks, including any inherited pretrained model, environment simulation, search and meta-training.

## 3. What the evidence says now

| evidence | what it shows | read |
|---|---|---|
| Children vs language models (arXiv 2608.17120) | children's word learning accelerates (acceleration parameter about 11 to 13; 1 means no acceleration); GPT-2 trained on 24M words of child-directed speech stays near 1 | real target; correlational; mechanism not tested |
| EMPA (2107.12544) | within 10 times of human efficiency on 79 of 90 games; DDQN over 1,000 times worse on 45 | its theory space is a subset of VGDL, the language the games are written in |
| NoteTaker (2612.06319) | a 9B notebook writer trained by RL on later-task outcomes: 53.8 against 36.5 for the best fixed memory harness and 28.7 without memory | the strongest result for learned memory updates; mostly within-benchmark |
| Continual AutoResearch (2611.05108) | persistent agents find a first solution sooner; final results about the same as reset agents | memory speeds up, does not compound |
| AIDE² (2609.26457) | an agent improved its own harness from 0.703 to 0.778; as an improver it scores 0.780 against 0.782 for the human-built agent | no second-order acceleration |
| RSI4S-Bench (2612.10785) | self-modifying the improver gives no systematic gain (51.7% of pairs); a fixed agent beats them in 13 of 18 and 15 of 18 | same |
| Model Discovery Agent (2608.09696) | information-gain experiment design shows "some evidence" of beating random designs | the 33.3-point figure in the proposal was not found in the text |
| q0 (2606.03938) | 12.9 times data efficiency at 100M tokens, epoch-matched | no compute accounting; data efficiency is not compute efficiency |
| ARC-AGI-3 (2603.24621) | interactive games scored by actions relative to about 500 humans; frontier models under 1% at launch | a real test bed for acquisition efficiency |
| **Our program, cycles 1 to 12** | memory makes search cheaper and adds a little reach (circuits +7.8 points); learned update rules never beat the strongest fixed rule (4 tests); compounding negative or zero on ConceptARC (−11.9 points), its richer language (−11.5) and logic circuits (−4.8 and −1.3); positive only in worlds we wrote (+52); a perfect memory does not compound on the circuits either (−2.1) | the environment, not only the learner, decides whether compounding is possible |

## 4. Corrections to the proposal

- Continual-ARC "98.5%" was measured on familiar tasks replayed. In the matched held-out test, experience gave Haiku −6.3 points (CI −20.8 to +8.3); the published 86% came from escalation to a larger model.
- The CAM figures (5/192 to 26/192) and the 2.23 times reward for SWM could not be found in this repository.
- Model Discovery Agent: the 33.3-point gain over a fixed library was not in the parts of the paper read; the paper itself is cautious about experiment design.
- DiscoRL: "40% less compute than MuZero" could not be confirmed; the paper was not reachable, and secondary sources report better wall-clock efficiency without a figure.
- The Tiny Recursive Model reference points to a follow-up (2511.02886); the model is 2510.04871.
- Flapping Airplanes: $180M seed and, per one report, $1B at a $6B valuation; the trillion-parameter remark was not verified.
- The proposal's month-1 plan builds new environments with hidden mechanisms. That repeats our cycle-11 trap unless the structure comes from outside the learner's language.

## 5. Environments: simulated or real?

The principle does not need the physical world and should not start there: feedback is slow and expensive. It also should not rest on simulations we write ourselves (requirement 4). The best test beds are **digital environments whose structure exists for reasons of their own**:

| candidate | why | concern |
|---|---|---|
| **Formal mathematics** (Metamath set.mm, public domain; later Lean) | tens of thousands of theorems, each proof built from several earlier ones; checking is instant; GPT-f and REFACTOR give baselines | search from axioms is hard; needs care to keep the screen fair |
| **ARC-AGI-3 public games** | made for humans; levels add mechanics; scored by actions against humans; tests choosing experiments directly | probably needs a free API key; frontier agents have since improved (one report, unverified) |
| **A real code library** | functions build on functions; unit tests verify | searching without a language model is hard |
| **Instrumented small ML training runs** (the proposal's choice) | real and directly useful, rich measurements | noisy, slower; better as the payoff domain once a mechanism works |
| Logic circuits, ConceptARC | already measured | negative controls: a perfect memory does not compound there |

Simulators remain useful for development and for meta-training a learner (TabPFN, AdA); evaluation must be on the environments above.

## 6. The experiments, cheapest decisive first

**E0. Screen environments with a perfect memory** ($0, CPU, about a week). For each candidate, run the compounding contrast T(E) − T(0) with a memory that has every learnable part exactly, and a fixed search. In mathematics: the query is a theorem, R is four theorems of its own section, E is the rest of what came before; "learnable" means provable within the budget from what is already proved.
*Pass:* perfect-memory contrast with a 95% interval above +5 points, at least 10% of queries that need both R and E, and an acquisition cost that falls with the number of theorems known. *Prediction:* mathematics passes; circuits and ConceptARC fail again (controls).
*If nothing passes:* the compounding thesis has no real test bed with this kind of search, which is itself the finding; go on with E2 and E3 only.

**E1. Does a learner reach the perfect memory?** ($0 CPU, at most about $30 of API for a language-model reference, 2 to 4 weeks). On a passing environment, in two variants: (A) the intermediate lemmas are given as tasks in the library's order; (B) only the main theorems are given, and the learner must invent its own lemmas (REFACTOR, DreamCoder).
Arms: no memory; storing everything proved (strongest fixed learner); own abstractions; a learned memory update in the style of NoteTaker; a language model with memory as a reference, its pretraining reported separately.
*Measures, registered before running:* T(E) − T(0); the slope of acquisition cost against the number of things known (the children's curve); the share of the perfect memory's compounding recovered; retention of at least 98%.
*Pass:* contrast above zero and at least half of the perfect memory's, in variant B. If the perfect memory compounds and the learner does not, the gap says where: representation, search or what is stored.

**E2. Choosing experiments** ($0, 1 to 2 weeks, in parallel with E1). Our learners have always been passive.
(a) Logic circuits with queries: the learner chooses which input vectors to see. Random, information-gain and learned choices; inputs needed for 95% accuracy on hidden vectors; and whether experience makes the choice better (a second way to compound: knowing where to look).
(b) ARC-AGI-3 public games: actions per level against the human median; random exploration, our learner with competing hypotheses and information-gain actions, a language-model agent as reference.
*Pass:* at least 3 times fewer inputs than random on held-out circuits, and fewer still with experience.

**E3. The compute frontier** (needs GPUs: about $300 to $1,500; 2 to 4 weeks after E1). The only experiment that tests the headline. On the E0/E1 environment, train a standard neural learner (transformer on the environment's data plus expert iteration, as in GPT-f) at three or four compute levels spanning about 100 times, and the structured learner at matched total compute.
*Claim more compute-efficient only if* it reaches each capability level with at least 3 times less compute at the largest scale and the ratio does not shrink with scale. If the ratio shrinks, it is a small-scale advantage.

**E4. The payoff domain.** Instrumented small ML research tasks, as the proposal suggests, once E1 and E3 are positive.

**E5. Recursive improvement, level 4.** Generations that rewrite the learner's own update and abstraction rules, judged on fresh problems at equal budgets. Only after E1; the published attempts are negative so far.

## 7. What would change the conclusion

- For: an environment nobody built for the learner where the perfect memory compounds (E0), a learner that recovers most of it (E1), and a compute ratio that holds or grows with scale (E3).
- Against: no environment passes E0; or the learner never closes the gap to the perfect memory; or the compute ratio shrinks with scale.

## 8. Needed before starting

- A go-ahead for E0 and E2 (CPU only, $0).
- A spending cap for GPUs before E3. A Vast.ai connection is available in this session; nothing will be rented without an explicit cap.
- A rule on pretrained models: as baselines only (recommended for the main claim), or as components with their pretraining cost reported separately.
- For ARC-AGI-3, probably a free API key from arcprize.org, entered through the secure credential form, not in chat.
- The Anthropic budget stays as it is ($90.77 spent of $146), enough for language-model references.

## Sources

- Children, but not language models, show accelerating returns in word learning: https://arxiv.org/abs/2608.17120
- EMPA: https://arxiv.org/abs/2107.12544 · DreamCoder: https://arxiv.org/abs/2006.08381 · TabPFN: https://arxiv.org/abs/2207.01848 · AdA: https://arxiv.org/abs/2301.07608 · Deep Adaptive Design: https://arxiv.org/abs/2103.02438
- NoteTaker: https://arxiv.org/abs/2612.06319 · Continual AutoResearch: https://arxiv.org/abs/2611.05108 · AIDE²: https://arxiv.org/abs/2609.26457 · RSI4S-Bench: https://arxiv.org/abs/2612.10785
- Model Discovery Agent: https://arxiv.org/abs/2608.09696 · q0: https://arxiv.org/abs/2606.03938 · Synthetic megadocs: https://arxiv.org/abs/2603.18534 · Synthetic pre-pretraining: https://arxiv.org/abs/2609.39827
- Knowledge capacity (2 bits per parameter): https://arxiv.org/abs/2404.05405 · RETRO: https://arxiv.org/abs/2112.04426
- GPT-f on Metamath: https://arxiv.org/abs/2009.03393 · REFACTOR: https://arxiv.org/abs/2402.17032 · ARC-AGI-3: https://arxiv.org/abs/2603.24621
- TRM: https://arxiv.org/abs/2510.04871 · Quantization model of scaling: https://arxiv.org/abs/2303.13506 · DiscoRL project page: https://google-deepmind.github.io/disco_rl
- Flapping Airplanes funding: https://techcrunch.com/2026/10/21/year-old-ai-lab-flapping-airplanes-raises-1b-at-a-6b-valuation/
