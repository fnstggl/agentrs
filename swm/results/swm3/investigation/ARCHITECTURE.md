# Architecture

What exists, what learns, and from what. States: *built* (code and tests), *trained* (development), *registered* (confirmatory test written), *decided* (by `evidence`). File names are in `swm/src/swm2/investigation/` unless a path is given.

## Learners

| Part | Input | Output | Learns from | Written by a human or by Claude | State |
|---|---|---|---|---|---|
| Investigator (`investigator.py`, `core.py`) | labelled rows as tokens | weights of 4 competing networks, a probability for each, an update rule of 12 numbers per tensor | independent loss of these networks, before and after their own training | reasoning core (own gated one or upstream HRM-Text), upstream MotherNet decoder, rule family | trained, 1 seed |
| Researcher (`nested.py`, `rule.py`) | readings of a fresh network in training | the next 8 steps' update rule; may run trials | independent loss of the finished network, through the training | rule family, what can be read | trained; no advantage (V8) |
| Improver | a researcher or an improver, and memory | an edit of its weights | performance of the edited one after practice | the edit is a learned step on gradients | built; A40 worker |
| Decision learner (`decide.py`, `twins.py`) | everything seen so far, all possible next experiments | which experiment, when to answer, what to answer | complete returns of forked branches of every action | problems, credit rule | trained; registered on the twin problems and on real purchases (V10, V24) |
| Inventor (`invent.py`) | the program so far, where it fails (kept-out rows), candidates | next computation, stop | independent gain | 8 operations, reader, acceptance rule | trained; seeds registered |
| Judge (`builder.Judge`) | rows of every candidate computation, residual, summary numbers | which candidate, stop | independent gain in practice worlds | enumeration of candidates, closed-form refit; starts as leave-one-out greedy | trained, 1 seed; registered |
| Scout (`scout.py`) | rows of an inner computation, inputs, residual | how much the best computation built on it would gain | full search in practice worlds | two network shapes | first attempt training-limited (V13) |
| Memory (`memory.py`) | the learner's own finished programs | stored computations, merged by behaviour, offered in new problems | nothing is trained; contents are found by search on data | search, removal test, merging rule, search over pairs | decided for 14 mechanisms (V25) |
| Operations of its own (`forms.py`) | labelled rows of many unsorted tasks | functions of two quantities (121 coefficients each), stored as new operations; computations built from them | leave-one-out error of the rows; answers of all tasks that share a function, pooled | free surfaces over pairs, pooling, merging, composing, revision by gradient | development; registration being read |

## Judges, never changed by a learner

| Part | Does |
|---|---|
| `nested.IndependentEvaluator`, `scorer.py` | score results on rows no learner sees; own digest of code |
| `exam.py` | opens fixed problems; the final set is closed unless the whole code is unchanged since the freeze. It was never opened |
| `evidence.py` | recomputes every registered claim from raw records; refuses missing, mixed or swapped ones |
| `gates.py` | behavioural checks of a system (does it use its rows, do passes matter, does the child stand alone, does the planner look ahead). `tests/swm2/investigation/test_defects.py` shows every one of the 20 deliberate defects refused |
| `provenance.py` | copies and duplicates earn no credit; a finished human algorithm cannot be entered as a discovery |
| `supervision.py` | an unread external review stops every job |

## One problem from start to end (judge and memory)

1. A few labelled rows of a new problem. 256 more rows exist for the score only.
2. A linear reader is fitted in closed form; its strength is chosen by exact leave-one-out error.
3. All next computations are formed: 8 operations on pairs of what exists, plus the stored computations at all places.
4. A choice: smallest leave-one-out error (conventional), or the judge (learned), or two stored computations at once (memory).
5. Refit, repeat, stop. Then the parts whose removal worsens the learner's own error are stored without the names of their inputs.

## Limits by construction

- Eight fixed operations. A mechanism outside their closure cannot be found by the inventor, the judge, the memory and the ladder. `forms.py` removes this limit for smooth functions of two quantities, and only for them.
- Problems are small (6 inputs, at most 128 rows), chosen so that a CPU can run thousands of complete investigations.
- Judge, memory and scout add computations to a linear reader; they do not write weights of deep networks. The investigator does, and is weaker than tuned conventional learners from 128 rows on.
