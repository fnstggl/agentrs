# What can four measurements identify?

[Prospective test](https://github.com/fnstggl/agentrs/blob/d8e2e1dda307ddab1be93387cd92d50a410e3fd7/evidence/end_plan.md) · [Primary results](end_results.json) · [Interventions](end_diagnose.json) · [Matched worlds](end_limit.jsonl)

**Reject this implementation of delayed credit.** The most consequential finding was a property of the simulator. For 12,276 of 12,288 questions on unfamiliar switches, a valid alternative mechanism has exactly the same observable history through four purchases but a different answer to the question. A separate twin may be needed for each question. This is not a claim that a single twin reverses every prediction.

## Why the learner cannot resolve those cases

Each sensor has an internal circuit and a switch effect. For an unrelated switch the simulator draws an independent binary function of 12 bits. Sensor values and intervention strengths are under the investigator's control. The switch addresses are assigned in order. The first eight recipient observations have strength zero. The source experience only describes a different switch.

For any future address outside the affine span of the purchased addresses over binary coordinates, choose an affine sign that equals +1 on the purchased addresses and −1 at that future address. Multiplying each component sign by this factor preserves the majority/composed-majority form of the host. For a conditional selector multiply only its two output branches. Each altered component is still a signed parity. Reject any construction that would reuse a component mask or introduce a forbidden zero mask. The transformation is its own inverse.

The [evaluator](end_limit.cjs) reproduced the host signs, checked the alternative functions, rerendered the actual devices, checked all eight initial and four purchased responses exactly, and verified distinct future outputs. Identical replies imply an adaptive investigator with the same random state would make the same decisions. No target labels entered learning. The argument treats hidden draws as unknown and excludes access to the simulator seed. It applies to this measurement interface. A different address policy or shared experience changes the question.

With outputs a and b on a matched pair, any prediction z incurs average squared error

    ((z-a)² + (z-b)²)/2 = (a-b)²/4 + (z-(a+b)/2)².

The first term is unavoidable **on this equally weighted paired exam**. The second measures avoidable deviation from the pair midpoint. The pair is a diagnostic, and the midpoint need not be inferable either.

| Four-purchase paired exam | A | B |
|---|---:|---:|
| Verified ambiguous questions | 6,138 / 6,144 | 6,138 / 6,144 |
| Terminal learner MSE on verified pairs | .10130 | .08549 |
| Minimum even with both answers known but world hidden | .06825 | .06097 |
| Difference | .03305 | .02452 |
| Unavoidable fraction on this paired test | 67.4% | 71.3% |

These fractions are **not** exact bounds on the original unpaired averages. After eight dynamic observations the same construction still works for 11,922 questions. After 24 it finds no such pairs. Failure of this construction does not establish identifiability.

## What was trained and what failed

In [practice](end_practice.cjs), fork seven actions from each state. Keep identical calibration, prefix and noise. Refit the proposed program and grade it immediately, then continue with a fixed impact policy and grade the final graph after four purchases. Fit separate [measurement policies](end_fit.cjs) on the same 5,376 forks using either grade. Both maximize predicted negative MSE. This is one policy-improvement step under a supplied continuation, not global optimization of the learned trajectory.

A [distribution-based score](end_action.cjs) compares two mixtures over possible responses. Opposite signs that yield the same mixture no longer count as information. The investigator has 120 settings to choose from at each step. The [live caller](end_panel.cjs) uses genuine responses, updates graph probabilities, exports a single graph and fits it cold. Each panel has 64 fresh histories with related and unrelated recipients, reported as paired history means.

| Policy | A at 12 | A common 28 | A at 32 | B at 12 | B common 28 | B at 32 |
|---|---:|---:|---:|---:|---:|---:|
| Terminal | .06642 | .05864 | .05839 | .04963 | .04125 | .04113 |
| Immediate | .05584 | .04579 | .04563 | .05127 | .04009 | .03986 |
| Terminal with 24 practice histories | .06417 | .05187 | .05157 | .04845 | .03930 | .03915 |
| Rotated training grades | .05654 | .04958 | .04937 | .06137 | .05278 | .05184 |
| Planning on forecast replies | .06238 | .05248 | .05249 | .05148 | .04243 | .04237 |
| Wiring first then impact | .05622 | .04884 | .04915 | .04838 | .03863 | .03874 |
| Distribution-based impact | .05465 | .04801 | .04826 | .04425 | .03893 | .03963 |
| Original wiring-first local search | .05645 | .04880 | .04842 | .04431 | .03507 | .03509 |
| Original trained blind | .06665 | .05755 | .05810 | .05031 | .03941 | .03994 |
| Passive four | .06561 | .05848 | .05884 | .06816 | .05575 | .05608 |

The 12-row fit uses eight common and four adaptive rows. The 28-row fit discards all adaptive rows and adds 20 common ones. The 32-row fit keeps all rows on the same frozen graph. Counts exclude shared prior experience, including a separate eight-row steady problem used to infer the inherited tree and 256 six-reading switch episodes. They are not total sample costs.

At 12 the paired 95% intervals on improvement over immediate were [−.02221, −.00034] and [−.00831, .01288]. At common 28 both point estimates favored immediate. No gain from additional practice was established. Eight passive purchases beat four terminal ones in both panels. Crossed replies for graph selection only raised loss to .17623 and .19144. Real measurements matter for choosing a graph. Planning on actual replies failed to beat planning on forecasts reliably. Reopening the graph at 32 reduced MSE to .04206 and .03437 using extra inference.

## Why a different training reward was insufficient

At the first decision, the best immediate and terminal actions disagreed on 158/192 practice cases. The identity of the best action is a noisy label. When fitting on 88 histories and grading the other eight in rotation, the learned terminal rule found the lowest terminal error among seven candidates just 9.4% of the time at step one. Step two helped on average. Step three was worse than uniform choice. See [held-out practice](end_hold.json).

[Replace just one decision](end_swap.cjs) in the reference sequence, allowing later actions to respond to the changed measurement. In A the terminal third choice raised MSE from .05622 to .06056. In B it reduced it from .04838 to .04517. Its average absolute intervention strength at step three fell from .938 to .485 in A and .900 to .451 in B. The loss effect changed sign. Neither relying on the reference continuation alone nor switching reward definitions provides a stable solution. The policy has to learn which disagreements can actually be resolved.

## Reproduction

Use Node 24 from the evidence directory. The six end_forks files contain [index, ten features, immediate MSE, terminal MSE, subsequent action IDs] for every practice fork. The eight end_data files contain [MSE at 10, 12, 32, common 28, exact tree and site, graph identifier, action IDs] plus passive or terminal diagnostics. For the original local-search arms the indices are −1. Terminal traces include forecasts, sample predictions and replies. The common 28 crossed scores are regenerated from logged IDs by the [replay checker](end_replay.cjs). Four swap archives store loss, exact match, action index, old impact, distribution impact, absolute strength and wiring proxy in wire, terminal, immediate and distribution order.

```bash
node end_hold.cjs
node end_read.cjs
node end_diagnose.cjs
node end_panel.cjs end_sources.jsonl > repeat_end.jsonl
node end_swap.cjs end_sources.jsonl > repeat_swap.jsonl
node end_limit.cjs end_sources.jsonl > repeat_limit.jsonl
for j in {0..23}; do node end_practice.cjs "gate_src_$j.jsonl" > "end_train_$j.jsonl"; done
node end_fit.cjs
```

Timing fields vary. Practice used 96 histories × 2 recipients × 4 states × 7 actions, including rejected actions and their continuations. The main test used 256 recipients and 16 arms. It establishes neither a speed advantage nor any human or recursive comparison.
