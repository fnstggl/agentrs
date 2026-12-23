# Phase 8 summary: can experience teach SWM to extract, revise and reuse structure?

Development data only (ConceptARC-100 EXPERIENCE, EVAL_B, EVAL_C, TARGET_STREAM, generated worlds, and public logic circuits). VAL_B, VAL_C, every
guard and amendment V are untouched. API spend in this phase: **$0** (session total $90.77 of the $146 cap). Every prediction,
falsifier, outcome and decision, including my own errors, is in `P8_LEDGER.md`. *Verified* means that a program found by the
learner also passes the task's alternative examples, which is permitted practice feedback. *Right* means right on hidden test
outputs, used for scoring only.

## Answer

**Yes for reuse, partly for revision, no for learning how to learn.**

1. **The system learns from its own solutions, and it transfers.** From an empty start, at 5,000 evaluations per task, it
   verifies 272 / 281 of 1,071 tasks (two orders) against 95 / 95 for the same system without memory. On 380 tasks from four
   concepts whose task families it never met, right answers rise from 76 to 175 of 760 as experience grows from 0 to 1,071 tasks
   (measured with the first counting setting, before tuning).
2. **What it learns is simple.** The best learner is a similarity-weighted count of which operations worked. Stored programs,
   templates, typed holes, graded variations, fragments and relations between operations were each beaten or matched by it.
3. **Revision works when evidence is filed correctly**: +5.0 points on one-example queries, +9.4 after a rule change. This came
   from a change I made to the bookkeeping, not from a learned rule.
4. **No learned update rule beat the strongest fixed one**, in four separate tests.
5. **Learning does not compound.** The same 16 or so related solutions add 18.1 points to a learner with no other experience and 6.2
   points to one with all of it: difference -11.9 points, CI [-15.4, -8.7]. Experience and related evidence replace each other.
6. **The language was a limit on what could be solved, not the reason for point 5.** With counting and copying operations added the learner
   verifies 349 / 343 tasks, and the same comparison gives -11.5 points, CI [-15.1, -8.2] ("Language test" below).
7. **A learner that builds its own operations compounds in worlds made to have shared parts, and not on this benchmark.** In 24 new artificial worlds
   it answers 25 of 48 hard queries once it has met their parts and one related task, and 0 of 48 without either; every other method, and
   untrained search at 100,000 evaluations, answers 0. 30 further worlds repeat this (45 of 60; 49 when old failures are tried again). On the benchmark the same code reaches 7 new tasks beyond 100,000 untrained evaluations, 3 of
   which survive stronger baselines, and related evidence still does not gain value with experience ("Self-built operations" below).
8. **Best system so far:** the earlier learner and the new rule search sharing one budget of 5,000 verify 471 / 468 of 1,071 tasks, against 349 / 343
   before and 361 / 361 for the same two searches without memory. The new search is engineering; self-built operations are 7 and 11 of these tasks.
9. **On a public benchmark nobody built for this learner, logic circuits, memory helps and learning still does not compound.** On 28 unseen circuits the
   learner answers 167 of 396 tasks against 136 without memory and 138 for untrained search at 20 times the budget; on 37 further circuits 284 of 620 against 261. It keeps at least
   99.3% of the answers it would have without memory. Related tasks are worth less to an experienced learner there, not more (-4.8 points, CI [-8.1, -1.7], and -1.3, CI [-3.7, +0.5]). A memory that knows every learnable part
   perfectly does not compound either (+0.8, CI [-3.8, +5.7], and -2.1, CI [-4.1, -0.3]), so this benchmark leaves little to gain ("Real benchmark" below).

## What each question got

| question | best evidence | verdict |
|---|---|---|
| rapid adaptation | 16 practice tasks of an unseen concept: 56 to 70 right of 358 with no experience, 76 to 89 after 128 tasks, no gain after 1,071 | yes, for learners with little experience |
| transfer to unseen concepts (no practice) | 5k evaluations: 76, 105, 146, 175 right of 760 at E = 0, 128, 512, 1,071; at 1k: 48, 79, 107, 118 | yes |
| transfer across concepts inside the stream | own concept hidden: 107 / 122 of 559 against 48 / 52 without memory and 144 / 154 with everything | yes, 61 to 69% of the gain |
| new reach | 30 / 36 tasks solved at 5k evaluations stay unsolved by untrained search in the same language at 100k; most other gains are cheaper search (81 of 133 fall by 100k) | yes, small: 11 to 13% of what it solves |
| better use of the same new evidence (compounding) | matched evidence, cycle 9: -11.9 points, CI [-15.4, -8.7]; frozen practice test: -4.2, CI [-8.2, -0.9] | no, the opposite |
| the same after adding counting and copying operations | cycle 10: -11.5 points, CI [-15.1, -8.2]; -0.71 doublings of search saved, CI [-0.87, -0.56] | no, unchanged |
| new reach through self-built operations | cycle 11: 7 of 899 new tasks beyond 100k untrained evaluations (registered bar 5); 3 survive 1,000,000 evaluations and two other baselines | yes, small |
| compounding with self-built operations, benchmark | -1.3 points, CI [-3.2, +0.4]; -0.38 doublings, CI [-0.54, -0.23] | no |
| the same in artificial worlds with shared parts | +52 points, CI [+33, +71]; repeated on 30 other worlds: +70, CI [+57, +83]; 0 with parts of another world | yes, by design of the worlds |
| memory on a benchmark not built for it (logic circuits) | cycle 12: +7.8 points, CI [+3.9, +13.0], on 28 circuits; +3.7, CI [+1.8, +6.0], on 37 others (corrected learner) | yes |
| compounding there | cycle 12, deciding test on 37 new circuits: -2.4 points, CI [-5.3, +0.3]; corrected learner -1.3, CI [-3.7, +0.5], and on Espresso -4.8, CI [-8.1, -1.7] | no |
| finding the first solutions of a new concept | 4, 13, 14, 18 of 64 practice tasks solved at E = 0, 128, 512, 1,071 | yes |
| learned writer or update rule beats the strongest fixed one | 4 tests, see below | no |
| retention | every solved task solved again at 5k; within the evaluations first needed 96.7 / 96.4% | full budget yes; 98% goal narrowly missed (L1: 89.0%) |

## The original goals

| goal | result |
|---|---|
| 10 points more on unfamiliar tasks at fixed compute | against the same learner without experience: **yes**, +13.0 points, CI [+6.9, +20.8]. Against L1: **no**, both get 11 of 40 on EVAL_C at 5k; on the source stream +6.3 / +7.4 points |
| 30% less compute at matched performance | on unseen concepts 1k evaluations with experience (118 right) beat 5k without (76), not counting the cost of the experience. Against L1 on the stream: 22% fewer evaluations, 37 / 46% less CPU time, with more tasks solved. **Partly** |
| 30% fewer practice examples | 128 earlier tasks and no practice (76) beat 16 practice tasks and no experience (70). **Yes against no experience**; relevant practice adds nothing after 512 tasks |
| 98% retention | 100% at 5k; 96.7 / 96.4% within the evaluations first needed. **No on the strict version**. On logic circuits, answers right without memory that stay right with it: 89.5 to 97.3% before and **99.3 to 100%** after a change made on design circuits |
| learning becomes more efficient with experience | **No** (cycles 9 to 12) |

## The best learner and where its gain comes from

Source stream, 5k evaluations per task, own experience only, verified of 1,071 (main / shuffled order):

| | no learning | counts, first setting | counts, tuned | L1 end to end |
|---|---|---|---|---|
| base language | 112 / 112 | not finished | 210 / 219 | 204 / 202 |
| with hand-added operations | 95 / 95 | 222 / 220 | **272 / 281** | not run |

- **Learned by the system:** which operations work for tasks that look alike. Worth +98 / +107 tasks in the base language and
  +177 / +186 in the richer one.
- **Engineering:** 31 hand-added operations and a second search queue; the similarity measure over 51 hand-built visible features;
  one weight (trust in evidence against the starting probabilities) chosen on positions 1-512 of the main order. The added
  operations are worth nothing without learning (-1.6 points, CI [-4.0, +1.0]) and +5.8 points with it.
- The clean part for the tuned weight is positions 513-1,071: 144 / 154 against 116 / 133 with the first setting.
- One tuned number does as well as L1's neural guide, library and self-generated practice in the same language.

**Paired learning curve.** Tasks gained over the same system without memory, by quarter of the stream: 38, 45, 52, 42 and 32, 55,
43, 56. It rises after the first quarter and then levels off (`learning_curves.json`, all arms).

## What was tried and dropped

| idea | result | decision |
|---|---|---|
| ordered programs with slots (templates, typed holes) | beat no learning (+7 to +32 tasks), lose to counts; on top of tuned counts 263 / 263 against 272 / 281 | dropped |
| deciding what to store | a writer with perfect hindsight adds 1 to 2 tasks | no headroom, not trained |
| graded variations of one example | +38 / +43 tasks when given a memory found with twice the budget; -1 to +2 with its own | dropped |
| stored structure on top of L1 | 198 against 204 | dropped |
| fragments promoted to operations | help on unseen compositions, cost 13 of 50 right answers where nothing recurs | dropped |
| relations (which operation goes inside which) | 252 / 250; scrambled relations 245 / 251; no gain over tuned counts | dropped |
| long searches as an investment | 1 to 3 of 32 found anything | dropped |

In 32 held-out worlds built so that whole structures recur, tuned counts still beat typed holes: 32 against 17 right of 180 at 1k
evaluations (+8.3 points, CI [+3.1, +14.3]).

## Learned update rules: four tests, no win over the strongest fixed rule

| what was learned | learned minus strongest fixed rule on held-out tasks |
|---|---|
| how far to generalise one example (4R-2) | 200 against 197 of 1,024; permuted experience gives 199 |
| how to revise a belief (5R) | -0.4 points, CI [-0.9, +0.1] |
| how to revise, with corrected evidence (5R-2) | +0.1 points, CI [-0.3, +0.6] |
| similarity, trust and forgetting (cycle 8) | 178 against 174 of 680; training on 1,071 instead of 128 tasks changes nothing |

Two registered contrasts passed (4R-2 replication, cycle 8), but only because the comparison rule was not the strongest one. They are
not counted as wins.

## A failed and then repaired knowledge revision (`revision_trace.json`)

One held-out world. The learner first acquires "crop the ?which object" from one task with 576 evaluations, then solves later tasks
of that kind with 3. The first task points to the object of the most common colour, the next ones to the smallest object, and it revises
that correctly. After task 8 the rule silently changes to the object with a unique colour. The learner still solves every practice
task (39 evaluations each), but credits them to a near-duplicate operation that differs only in how it separates objects. The first
operation is consulted first and keeps answering with the old rule.
Repair: a solved task counts as evidence for every stored operation that explains it, and a new operation is checked against
earlier tasks. In this world 34 of 42 queries are then right instead of 32. On 60 fresh worlds: 84.9 against 79.9% (+142 / -16), and
94.4 against 85.0% after a rule change. My first explanation of why it works was wrong: in 65 of 74 cases the old operation could
not explain the task at all. What helps is replacing a hypothesis by a rival that explains more of the learner's own past.

## Why no update rule wins and nothing compounds (cycle 9)

| solved programs of other concepts | own concept hidden | own concept available (about 16 programs) |
|---|---|---|
| 0 | 100 of 1,118 | 302 |
| 32 | 197 | 306 |
| all (about 183) | 229 | 298 |

About 16 related solutions are worth as much as the whole memory. Once they are there, other experience adds nothing. Even a learner
that is told which past tasks are related gains only +0.4 points at 5k (CI [-0.7, +1.5]) and +1.3 within 1,000 evaluations
(CI [+0.3, +2.2]). So a cleverer rule for reading memory has almost nothing left to win here.

## Phase 7 measured again

- **79 against 79, 89 against 79.** On all 559 later tasks at 1k: training on a prefix and simply reading it are equivalent, 84
  against 84 (+11 / -11) and 88 against 89 (+8 / -9). Rolling access to the same later tasks: 94 against 96 (shuffled).
- Nearly all solved tasks lie in the subset L1 had verified at 20k; 5 to 6 of the other 432 are reached.
- With one phase, one scale and one budget, later evidence is still worth +64, +20 and +1 at E = 0, 128, 512 (shuffled): the falling
  value of new evidence is real, not an artefact of phase allocation.
- The old slow pathway does learn from labels: without synthetic replay, 16 practice tasks take it from 5 to 10 right of 40, while
  permuted labels and inputs alone leave it at 5. With replay on, inputs alone move it between 5 and 9 and hide that effect. With
  1,071 tasks of experience nothing moves it (11).
- The Phase 7 gain of the meta-trained reading rule depended on generator programs. With support the learner found itself it is +4 of 300
  (CI [-1.0, +4.0] points) instead of +24, and spending the same evaluations on the query itself beats every form of practice: 167 against 133.
- The gap of 6 against 22 on synthetic compositions is not mainly calibration, as I had claimed: a better scale recovers 4 of 16 queries. Scale and
  learned relevance together close it (24).
- On the locked protocol, relevant practice with the learned reading rule is worth 0 to 2 of 40 queries over practice on another concept.

## Why it stops here

Of 1,071 source tasks, 673 (63%) were never verified by any run in the earlier language, 570 (53%) are left after adding counting and copying, and
495 (46%) after rule search (cycle 11). No way of remembering can help there. What can be solved is limited by what the language can express and what search can find, and
experience here only reorders the search. That reordering is probably also why related evidence and general experience replace each other: both
move the same operations forward. (An earlier version said 687 tasks had no fitting program; that counted only the searches available then.)

## Language test (cycle 10)

*Question.* Did the language hide compounding? Nothing had ever solved the 90 counting and 90 copying tasks.

*Change, engineering.* A third search queue with two writing operations, `tally` (draw a number as equal marks) and `stamp` (copy listed objects), and
operations that say what to count or copy (`swm2/sl/place.py`). Where they write is read off the demonstrations and charged to the budget. Designed on tasks 1-512
of the main order, frozen, criteria registered, then tested on tasks 513-1,071 in both orders.

| verified of 1,071 (main / shuffled) | no memory | learner | learner, earlier language |
|---|---|---|---|
| all | 186 / 186 | **349 / 343** | 272 / 281 |
| Count and Copy (180) | 91 / 91 | 86 / 82 | 0 / 0 |
| other concepts (891) | 95 / 95 | 263 / 261 | 272 / 281 |

| value of the same related evidence, experienced minus novice | solved at 5k | doublings of search saved |
|---|---|---|
| all tasks (1,118 runs) | **-11.5 points [-15.1, -8.2]** | **-0.71 [-0.87, -0.56]** |
| Count and Copy (215) | -0.5 [-4.2, +3.6] | -0.27 [-0.49, -0.05] |
| other concepts (903) | -14.2 [-18.4, -10.2] | -0.82 [-1.01, -0.64] |
| all tasks, more cautious trust in evidence (post hoc) | -9.7 [-13.2, -6.4] | -0.46 [-0.58, -0.35] |

- Both registered measures are clearly negative again and do not differ from the earlier language on the same tasks (+0.4 points, CI [-1.0, +1.8]).
- **Weak spot:** the new operations made Count and Copy easy. Untrained search solves 106 of their 215 later runs and all learners together 115, so only search
  effort is informative there, with intervals close to zero.
- **Experience does not solve more of the new kinds**; it finds the solutions sooner (+0.37 doublings over no memory, +0.45 with cautious trust). It solves slightly
  fewer: -2.8 points [-7.3, +1.1] and -5.0 [-9.8, -0.5]. Cautious trust removes most of that loss but costs 1.9 points on the other concepts.
- **A cost of the larger language:** other concepts lose 9 and 20 tasks (-1.0 points [-2.4, +0.2] and -2.2 [-3.9, -0.7]). Hiding the counting and copying solutions
  wins back 6 and none of them, so they do not simply crowd out the rest. The trace shows another cause: a shortcut built from the new operations
  solved an early task first, the more reusable operation was never stored, and later tasks that had depended on it stayed unsolved. The learner
  keeps the first program that passes; it never asks which one will be more useful. This is one traced case, not a measured rate.
- The other ten concepts kept their language. For them a ceiling is less likely now, but it was not tested.

## Self-built operations (cycle 11)

*Question.* Can the learner build operations from its own tasks and reuse them on different ones, and does it then compound?

*How it works* (`swm2/sl/goals.py`, `rules.py`, `ops.py`). In many tasks the effect is plain and only the rule for which objects it applies to is missing. Trying the
effect on one object at a time labels every object as acted on or not, so **a failed task becomes a labelled data set**. The learner constructs a rule
that fits part of these labels, keeps it only if it holds on examples that were kept out, gives it a name and may use it inside later rules. It
replaces an own rule when a wider one also explains the old evidence. All baselines get the same labels, the same rule search and the same budget.

**On the benchmark** (559 later tasks in each of two orders, criteria registered first, 5,000 evaluations):

| solved, main / shuffled | within 100 | within 5,000 | within 100,000 |
|---|---|---|---|
| no memory | 130 / 148 | 172 / 184 | 187 / 206 |
| counts (strongest fixed learner before) | 163 / 178 | 183 / 195 | 190 / 208 |
| counts + stored rules that worked | 168 / 185 | 180 / 199 | not run |
| own operations | 173 / 185 | 185 / 201 | 194 / 212 |
| own operations built from random labels | 168 / 185 | 180 / 199 | not run |

- **New reach: small but real.** 7 new tasks are solved with a rule built from a failed other task and not by 100,000 untrained evaluations; I had
  predicted fewer than 5. Afterwards I tried to explain them away: 1,000,000 evaluations solve 4 of them, building from the query alone 2, counts at
  100,000 solve 4. **3 survive everything**, all about inside and outside. All three are right on the hidden outputs in at least one order.
- **No claim against the strongest fixed learners:** +0.6 points over stored rules (CI [-0.3, +1.6]) and +0.7 over counts ([-0.5, +2.1]).
- **It is not cheaper overall.** It solves with fewer evaluations (796 / 816 per task against 839 / 869 for counts) but building costs 864 / 924 more per task.
- **No compounding** (table above). On the four unseen concepts every method solves the same 89 of 340, because untrained search has them within 49 evaluations.
- *Why:* on tasks 1-512, rules built from ALL examples of a hard task solve only 1 of 43 other hard tasks. Most are patchworks of 13 or more symbols, a
  sign that the language lacks the word the task needs. Rules that do recur are mostly simple enough for plain search.

**One trace** (`ops_trace.json`). Task 33 of the main order fails: some objects move and others do not. From its labels the learner builds "not within the object of
unique colour, and not that object itself", in effect *outside the container*. It used that rule directly in **21 later tasks, 20 of them right, in five
concepts and with eight different actions**: moving, counting, removing, copying, growing, drawing lines and others, after a median of 2 evaluations.

**In artificial worlds** (24 worlds, 48 queries, none seen before; hidden rules on three levels, each containing one of the level below):

| right on hidden outputs, of 48 | no earlier tasks | 12 tasks on the parts | 12 tasks of another world |
|---|---|---|---|
| own operations, without a related task | 0 | 0 | 0 |
| own operations, with one related task | 0 | **25** | 0 |
| counts; counts + stored; random labels | 0 | 0 | 0 |

- Untrained search at 100,000 evaluations: 0. The related task alone with 13 times as many candidate rules: 0. With the related task the learner gets 0, 1, 16 and 25 right
  after 0, 4, 8 and 12 earlier tasks: **the same new evidence is worth more the more it already knows.**
- When it owns the part a query needs it is right in 24 of 26 cases, otherwise in 1 of 22.
- **What this does not show:** I wrote these worlds in the learner's own rule language, with shared parts on purpose. They prove that the mechanism can compound, not
  that it does so on tasks nobody designed for it.

**Trying old failures again (cycle 11b).** A failure was used once, when it happened, so a part learned later came too late. Now failures are kept and tried again
whenever a rule is added or revised. On 30 further new worlds (60 queries, criteria registered first): **49 right against 45 without retry** (+6.7 points, CI
[+1.7, +13.3], 4 gained, none lost), while spending the same building cost on more candidate rules gains nothing (45). These worlds also repeat the main result:
45 right with parts and one related task, 2 with the related task alone, 1 with the parts alone, 1 for untrained search at 100,000. On the benchmark (exploration, tasks already
seen) retry changes little: 188 / 201 against 185 / 201 solved, 10 instead of 7 new tasks beyond untrained search, at six times the building cost.

*Learned by the system:* the rules, their names, when to use them, and when to replace them. *Engineering:* the labels, the rule language, the search, the
construction procedure and the test on kept-out examples.

## Real benchmark: logic circuits (cycle 12)

*Question.* Is there a public benchmark, not built for this learner, whose hard tasks share parts, and does the learner compound there?

*Search.* The number sequences of OEIS were screened first and rejected: perfect parts from other hard tasks open only 27 of 1,482 hard ones (1.8%). Logic circuits
qualified (29 of 194, 15%): the Espresso examples of UC Berkeley and the multi-level circuits of LGSynth91. One output of a circuit is one task: see it for 75% of the input vectors,
give a rule, get feedback on 12.5%, be scored on the hidden 12.5%. The learner of cycle 11 runs unchanged except that every arm, no memory included, may also build a rule from the
task's own labels. Everything was designed on 32 circuits; the 65 test circuits were untouched and the criteria were written first.

| right on hidden vectors | Espresso, 28 circuits, 396 tasks, 3 orders | kept | second set, 37 circuits, 620 tasks | kept |
|---|---|---|---|---|
| no memory | 136 | | 261 | |
| no memory, 20 times the budget | 138 | | not run | |
| counts + stored rules (strongest fixed learner) | 147.7 | 91.7% | 278 | 97.3% |
| own operations, old failures tried again | 156.0 | 89.5% | 276 | 96.6% |
| the same from random labels | 144.3 | 90.4% | not run | |
| counts + stored, plain first | 158.3 | 99.5% | 284 | 100% |
| **own operations, plain first** | **167.0** | **99.3%** | **284** | **100%** |

*Kept* = share of the answers right without memory that are still right with it.

- **Memory helps on a benchmark nobody built for it.** Best learner minus no memory: +7.8 points [3.9, 13.0] and +3.7 [1.8, 6.0]. It is the content that helps: memory of another
  circuit is worth 6.5 points less [2.3, 10.7] (measured before the change below).
- **New reach.** 26 of the 396 Espresso outputs are right in at least two of three orders and wrong for untrained search with 20 times the evaluations and more rules to build from (29 before the change below).
- **Memory first cost answers; that is fixed.** Rules built from own parts fitted all visible labels and were wrong on hidden ones. Now the learner first builds exactly what it would build
  without memory and uses own rules only if that fails. This is engineering, designed on the design circuits. It reaches the 98% goal in both sets and gains 2.8 points on Espresso [0.3, 5.5].
- **No claim for self-built operations against stored solutions:** +2.1 points [-1.2, 6.4] on Espresso, mostly from one circuit, and -0.3 [-1.2, 0.3] on the second set.
- **Learning does not compound here either.** The four related tasks are other outputs of the same circuit; the experience is the rest of that circuit. How much more they are worth with experience than without:

| points, 95% interval | Espresso | second set |
|---|---|---|
| first learner | +1.5 [-2.6, 5.7]; three new draws: +0.3 [-2.0, 2.8] | -2.4 [-5.3, 0.3] (the deciding test) |
| corrected learner (plain first) | **-4.8 [-8.1, -1.7]** | -1.3 [-3.7, 0.5] |
| perfect memory (privileged control) | +0.8 [-3.8, 5.7] | **-2.1 [-4.1, -0.3]** |

- **Much of the reason lies in the benchmark.** The perfect memory knows the true function of every met output that can be learned step by step. It does not compound either. On the second set 178 of 381 queries
  are right without memory, 176 stay wrong even with the perfect memory, and only 2 need both the related tasks and the experience (Espresso: 109, 108 and 8 of 263). On the second set no better way of remembering
  can be expected to change the result with this search; on Espresso a small effect is not excluded.
- **The test could have shown it.** In a circuit with 20 outputs a task that needs two particular other outputs adds +0.35 to this value on average, a task that needs one adds 0, and a task that can use either of two
  adds -0.35. What is missing is tasks of the first kind.
- **A weakness of the learner found on the way.** In 9 of 396 Espresso queries the related tasks help only when there is no other experience. The perfect memory gets 6 of the 7 it was tested on. Probably the builder
  picks wrong pieces once it owns many; that was not tested. Repairing all nine would leave the corrected learner at about -2.5 points.
- **A cheap check says where memory pays.** The *ladder*: which tasks can be learned alone, which only once those are known, and so on. On the second set the share of tasks above the first step
  predicts each circuit's gain (rank correlation 0.72, p = 0.0001, registered). With the corrected learner nearly all of the gain is in circuits with a ladder: 28.7 of 31.0 outputs on Espresso and 22 of 23 on the second set.

**One trace.** Circuit `amd` (24 outputs, 4 right without memory). In one order the learner answers 17: it builds a rule from early outputs, uses it inside the next one, and so on, up to 13 layers of own
rules. In the two other orders it answers 10 and 7; why was not examined, but it shows how much the order matters. Learned: the rules, their names and their use. Engineering: the language (not, and, or, xor), the builder, retrying, plain first.

*A bug.* Replays showed that learners in the same process could read each other's rule values in this engine. It was fixed and all test runs were repeated: 5 of 30,688 outcomes changed, no contrast and no conclusion did.

## Limits

- One grid benchmark, one task generator, generated worlds and one family of logic circuits. No generality or state-of-the-art claim.
- Circuits: one rule language and one builder; related tasks are random other outputs of the same circuit; the 75% visible share was chosen on design circuits; the second set was run in one order; the
  corrected learner and the perfect memory were tested on circuits already used for the first tests. Results depend on the order of the tasks. Nothing was compared with published circuit-learning systems.
- The perfect memory is a limit for remembering with this search, not for a learner with a different search or language.
- EVAL_B, EVAL_C and TARGET_STREAM were used in earlier phases. They are development evidence.
- The unseen concepts share 22 of their 39 underlying actions with experience.
- Only TARGET_STREAM has alternative examples, so "verified" on EVAL_B and EVAL_C is not possible.
- Not finished: end-to-end graded variations at 0.6 and with learned spread; counts with the first setting in the base language.
- On EVAL_C a frozen language model without memory gets 27 of 40 (earlier phase); this learner gets 11.
- Not done: a joint learned policy over ignore, store, generalise, compose, specialise, revise and retire, and the full cross of fixed and
  learned writing with fixed and learned reading. Storing, generalising, revising and reading were each tested as learned choices and none beat
  its strongest fixed rule. Composing was tested with fixed rules only; retiring was implemented but not tested as a learned choice.
- Not done: E = 512 and 128 at 20k evaluations on held-out tasks, and L1 on TARGET_STREAM at the same budget.

## The experiment that would change the conclusion

The experiment named here before, a public benchmark whose hard tasks share parts, is done (cycle 12). Shared parts were there and memory paid, but nothing compounded. Counting shared parts was too weak a test: parts can be shared
in circles, and one part is often enough, so that related tasks and experience replace each other.
- *The better screen:* run the compounding test with a **perfect memory** before running any learner (`p8_circ.py ideal`; 10 to 20 minutes here, no training). With a given search, a benchmark can only show compounding if that value is clearly above zero. Then
  a learner either reaches it or has a fault that can be located. The artificial worlds of cycle 11 show that a learner can do it when the tasks require several parts at once; whether they pass this screen was not computed, and the screen
  has not yet come out clearly positive on any data.
- *What would change the conclusion:* a public benchmark that passes this screen and on which the learner's own value is above zero.
- *What would not:* more circuits of this kind, better storage, or more hand-added operations.

## Checks

- **Independent recount** (`recount.json`): the best learner was run again from an empty start and its programs were rescored from the raw files by
  separate code. All 272 / 281 claimed solutions fit the demonstrations and all alternative examples, 267 / 275 are right on the hidden
  outputs, no task exceeds 5,000 evaluations, and outcome and cost match the first run on 1,071 of 1,071 tasks in both orders.
- **Recount with counting and copying** (`recount_place.json`): 349 / 343 claimed solutions all fit, 342 / 336 are right on the hidden outputs, none is over budget, and
  both runs repeat exactly. The earlier language gives identical results on the changed solver code (1,071 of 1,071 in both orders).
- **Recount of self-built operations** (`ops_recount.json`): 729 claimed solutions in both orders checked by a second evaluator that shares no code with the
  first: none fails, 708 are right on the hidden outputs, none is over budget, no rule is used on the task it came from, and the replay is identical.
- **Recount of the circuits** (`circ_recount_*.json`): 7,406 claimed answers of the streams and of a sample of the compounding cells were rescored from the raw files by code that shares nothing with the
  learner. All fit every visible and feedback label, and right or wrong agrees with the run every time. A sample of 397 compounding queries was run again: all 1,764 cells are identical.
- **Tests:** 198 pass (`tests/swm2/sl`, `ws`, `ng`). They cover the guards on reserved sets and that a disabled fast path changes nothing.
- **Leaks:** no task ids, grids or keys in the committed files (checked against all 1,591 task ids).

## Reproduce

```
cd swm/experiments/swm3/phase8            # Python 3 with numpy; ConceptARC-100 data and raw runs stay outside the repository
python p8.py later --run L1_main          # Phase 7 comparison (same with L1_shuf)
python p8_stream.py run --lang rich --B 5000 --arms "none,counts,counts tuned,edges,edges broken,generalize+counts tuned"
python p8_stream.py run --B 5000 --arms "none,counts tuned"
python p8_curves.py                       # paired learning curves
python p8_frozen.py states; python p8_frozen.py transfer; python p8_frozen.py practice; python p8_frozen.py report
python p8_interact.py                     # the same relevant evidence at different experience
python p8_retain.py run                   # retention and hidden related experience
python p8_rule.py search; python p8_rule_more.py       # learned update rule
python p8_worlds.py fixed --split test; python p8_worlds_more.py
python p8_revise.py make; python p8_revise.py report; python p8_trace.py   # revision and its trace
python p8_reach.py deep                   # new reach against 20 times the budget
python p8_recount.py replay; python p8_recount.py check
python p8_stream.py run --lang place --arms "counts tuned" --B 5000                              # language test
python p8_lang.py none; python p8_lang.py interact; python p8_lang.py report; python p8_lang.py cautious; python p8_lang.py dilute
python p8_recount.py replay --lang place; python p8_recount.py check --lang place
python p8_ops.py cases; python p8_ops.py test; python p8_ops.py report; python p8_ops_recount.py           # self-built operations
python p8_ops.py stress; python p8_ops.py combine; python p8_ops.py trace; python p8_ops.py explore
python p8_ops_world.py run --lo 100 --hi 124 --tag test; python p8_ops_world.py parts --lo 100 --hi 124 --tag test
python p8_ops_world.py retry --lo 200 --hi 230 --tag retry; python p8_ops_world.py parts --lo 200 --hi 230 --tag retry
export OPENBLAS_NUM_THREADS=1                                                                            # logic circuits (data: Espresso examples, LGSynth91)
python p8_num.py screen                   # number sequences, rejected
python p8_circ.py data; python p8_circ.py data --set ml; python p8_circ.py screen; python p8_circ.py ladder --split test; python p8_circ.py ladder --split test --set ml
python p8_circ.py stream --split test --tag esp_test
python p8_circ.py stream --split test --tag esp_test --arms "counts + stored, plain first" "own operations + retry, plain first"
python p8_circ.py stream --split test --tag esp_test_long --orders 1 --B 100000 --pool 2000 --arms "no memory"
python p8_circ.py stream --split test --tag esp_test_half --frac 0.5 --arms "no memory" "counts + stored" "own operations + retry"
python p8_circ.py stream --split test --set ml --tag ml_test --orders 1 --arms "no memory" "counts + stored" "own operations + retry" "counts + stored, plain first" "own operations + retry, plain first"
python p8_circ.py run --split test --tag esp_test_cells --queries 12 --control 1 --arms "counts + stored" "own operations + retry"     # compounding; second set: --set ml --tag ml_test_cells
python p8_circ.py run --split test --tag esp_test_cells_plain --queries 1000 --first 1 --arms "own operations + retry, plain first"
python p8_circ.py run --split test --set ml --tag ml_test_cells_plain --queries 12 --arms "own operations + retry, plain first"
python p8_circ.py run --split test --tag esp_test_cells3 --queries 1000 --draws 3 --first 1 --arms "counts + stored" "own operations + retry"
python p8_circ.py ideal --split test --tag esp_test --queries 12; python p8_circ.py ideal --split test --set ml --tag ml_test --queries 12       # perfect memory
python p8_circ.py reach --split test --tag esp_test; python p8_circ.py gain --split test --set ml --tag ml_test; python p8_circ_recount.py --tag esp_test
python p8_circ.py again --split test --tag esp_test_cells --draws 6; python p8_circ_recount.py --tag esp_test_cells_again
cd ../../.. && python -m pytest -q tests/swm2/sl tests/swm2/ws tests/swm2/ng
```
