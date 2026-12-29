# Learning to ask and learning to teach

[Acquisition plan](https://github.com/fnstggl/agentrs/blob/c7ce88738515223e15fcf6a16ee6d3d0c200bf04/evidence/inquiry_plan.md) · [Teaching plan](https://github.com/fnstggl/agentrs/blob/fa316c37dbac87d5464a80ddd16e61e46bc21768/evidence/mentor_plan.md)

Both promotion tests failed. These are synthetic development studies with two learned operations, a supplied tree grammar and an engineered search algorithm. No human comparison. No claim about autonomous discovery of that algorithm.

## Four purchases

[All scores](inquiry_audit.json) · [Checks](inquiry_checks.json) · [Driver](inquiry_panel.py) · [Search](../swm/src/swm2/v3gpu/refine.py)

64 recipients in 16 histories. The 32 restricted recipients break a relation between inputs on only eight of 48 offers. The other 32 can use the whole input range. Each recipient starts at a common eight labels within a comparison. Each selected program gets a new affine readout from the available labels. Lower mean squared error on 96 separate queries is better.

| Rule | 8 | 9 | 10 | 11 | 12 | 12 with the initial program locked |
|---|---:|---:|---:|---:|---:|---:|
| Learned on 12 histories | .17121 | .11088 | .08115 | .06471 | .05851 | .16585 |
| Three histories repeated | .17121 | .09443 | .05712 | .05687 | .04757 | .16578 |
| Shuffled practice outcomes | .17121 | .16842 | .16273 | .15746 | .14367 | .17084 |
| Maximum disagreement | .17121 | .09393 | .07020 | .04909 | **.04596** | .16393 |
| Input leverage | .17121 | .11835 | .10746 | .07800 | .07389 | .16792 |
| Leverage times disagreement | .17121 | .09700 | .06901 | .05804 | .04981 | .16689 |
| Recycled replies for scheduling only | .17121 | .11088 | .07667 | .07020 | .06284 | .15904 |

The learned policy changed the final wiring on 21 of 64. Holding the whole first program fixed, including its nonlinear edit, removes most of the gain even with the same true labels and a fresh readout. This intervention combines changes to the wiring and the parameters of its operations. The same solver with maximum disagreement benefited at least as much on average.

Paired gains of learned over disagreement were -.01255 [-.03308, .00343] at 12, positive in four histories. Against the product rule the gain was -.00871 [-.01539, -.00223]. Practice outcomes matter relative to shuffling (+.08516), but varied practice failed to beat repeated practice. Using true replies to schedule later purchases changed the set in 62 cases versus recycled replies, with an uncertain gain of .00433 [-.01331, .01965]. All intervals here resample 16 histories, conditional on one training. Secondary comparisons are descriptive.

In the restricted group the learned policy bought a relation-breaking offer in 32 of 32 cases, versus 20 for disagreement. Its loss was still .06853 versus .04673. Finding an input unlike the first eight does not establish its value for distinguishing the useful programs. The linear scorer sees transformed forecast and coverage statistics. Its practice target is relative regret for a single additional observation under a fixed shortlist. The deployment target is absolute error after four purchases and a reopened shortlist. The difference is a plausible cause, not isolated by this run.

## Teaching a new updater

[Outcomes](mentor_audit.json) · [Teacher](../swm/src/swm2/v3gpu/mentor.py) · [Driver](mentor_trial.py) · [Frozen digests](mentor_lock.json)

On 64 other recipients with deeper nesting, one purchase and a frozen shortlist, each of four starts trains a 97-parameter updater. Its coordinate rule updates both question policies and other updaters. The child column begins from a fresh updater, trains it with the given teacher and discards the teacher. That pupil trains a fresh question policy on three further histories. The 16 evaluation banks are shared with the previous study. These losses are on different tasks.

| Procedure | Direct policy training | Via fresh pupil |
|---|---:|---:|
| Original trained teacher | .14183 | .14453 |
| Generation 1 | .14254 | .14638 |
| Generation 2 | .14978 | .15118 |
| Generation 3 | .14101 | .15269 |
| Continuous practice with the original teacher | .15853 | .14883 |
| Continuous practice with conventional updates | .14489 | .14245 |
| Conventional update as teacher | .13293 | .14042 |

Generation 3 beats the frozen-teacher continuation directly by .01752 [.00269, .03335]. Through a fresh pupil the gain becomes -.00386 [-.01235, .00369], with only two starts favorable despite 132 of 256 choices changing. Against the conventional teacher the pupil loses .01227 [.00198, .02220]. The fixed disagreement rule reaches .12362, uniform random averages .14585, no purchase .18317 and hindsight selection .05129. All 64 live deployments agree with the corresponding entries of the 48-way outcome tables to recorded precision. The other choices use those tables. This comparison supplies no evidence of recursive improvement.

A [training trace](mentor_trace.json) reproduced the frozen digests. Starts 0 and 3 already worsened the practice objective (.4310 to .4994 and .4321 to .4766) despite every step pointing downhill for its sampled batch at infinitesimal step size. [Mixing histories](mentor_mix.json) at the same number of states per batch improved the mean final training objective from .42332 to .40290. The ordinary continuation's pupil reached .36248 with mixed histories. This retrospective change does not explain away the failure. The original outer objective trained for direct policy performance. It did not directly reward producing a better teacher.

## Costs and reproduction

[Cost records](inquiry_cost.json). Each learned bank used 2,144 training observations including 768 for the direction prior. Twelve practice and 16 evaluation banks cost 72.25 and 95.87 CPU seconds. Acquisition practice exposed 48 tasks of 152 outcomes including grading, used 192 states, 8,928 counterfactual actions and 42,585,600 search and counterfactual fits in 60.56 seconds. Fitting the three policies took 1.82 seconds. The acquisition evaluation used 143,200 search fits and six fresh grading fits per run. Seven arms plus one shadow on 64 recipients cost 73,318,400 search fits, 3,072 grading fits and 337.68 CPU seconds including the 41.47-second shadow. A fixed rule can skip policy training.

Teacher freezing and reproduction took 6.04 and 9.17 CPU seconds. The one-purchase evaluation used 16,742,400 candidate fits plus direct grading and diagnostic work in 50.82 seconds. The two retrospective traces used 5.60 and 5.00 seconds. Times are process measurements for these stages. Fits vary in work. Shared practice is counted once here. Development, testing and earlier studies add cost. No all-in compute win established.

Follow both linked plans in order. For a lightweight arithmetic recheck from published rows, run from the repository root.

    python evidence/audit_inquiry.py
    python evidence/inquiry_panel.py read evidence/inquiry_?.jsonl
    python evidence/mentor_trial.py read evidence/mentor_?.jsonl

With the local practice cache, the two post hoc diagnostics are reproduced by running mentor_trace.py and mentor_mix.py in evidence with question_dev as their only argument.
