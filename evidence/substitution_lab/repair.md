# Generating an experiment exposed the missed distinction

Post-hoc test on the only failed recipient, CSV 211. The original
results and verdict stand. Commit 6737c9ead3f3ef15b3bc85446568c274c26baa2c
fixes the 15-observation prefix hash, all 22 alternatives and each one's
forecast before payment. The diagnostic replaces the 16th 12-action
trace. It uses no 17th trace and makes no change to training or binding.

Each search node contains the current state of every competing machine
and a partition by its answers so far. Each next action updates both.
Two prefixes with the same states and partition admit identical future
splits. Merge them. Retain the 256 prefixes separating the most prior
mass of pairs. This is a hand-authored planning algorithm. Its output
is a newly generated experiment. There is no global optimality claim.

| On the same prefix | Recorded | Synthesized |
|---|---:|---:|
| Distinct predicted replies | 2 | 7 |
| Remaining hypotheses | 14 | 3 |
| Fresh 24-action streams correct | 113/128 | 128/128 |
| Exact against the reference state machine | No | Yes |
| Rival transitions simulated in planning | 8,448 | 236,148 |

The answer eliminated the old favorite, not every incorrect alternative.
The same ranking rule then preferred the correct graph with mass 432
over two others with mass 96 and 48. A fresh reverse-order restart
obtained exactly the same support, program bytes and answers. Ordinary
merge was 0/128. This case identifies a missing experiment, not a
causal advantage from persistent search after collecting the data.

## Work controls

The original choice scored 32 random offers. To separate planning from
budget, planning_check.py draws 894 offers per run (236,016 transitions)
and optimizes the same forecast objective in 32 independent random
streams. time_rival.py uses vectorized search with at least the recorded
153.27 ms of planner CPU per start, reaching 8,192 to 20,480 offers in
16 starts. Both use only the fixed 22 alternatives, with 18 distinct
behaviors by product traversal. Neither asks the parser any questions.

| Choice | Forecast classes | Prior mass correctly selected, out of 2,808 |
|---|---:|---:|
| Original | 2 | 1848 |
| Best observed with matched transitions | 6 | 2356 |
| Best observed with matched CPU | 6 | 2408 |
| Synthesized | 7 | 2522 |

The table reports the maximum in each column separately. For each
hypothesized truth, apply the same selection rule to its predicted
reply and count success if the chosen program behaves identically on
every continuation from reset. Weight by prior path multiplicity.
This is conditional expected identification under the supplied prior.
It is not accuracy on new problems. No random search reached the
synthesized split objective. The CPU comparison is local to one decision
after common search. It excludes practice and deployment. It uses
historical CPU time on the same development environment, not a controlled
hardware trial. The samples are planning seeds on a single selected
failure, not independent recipients.

## Replay from evidence

    python -m substitution_lab.regression substitution_lab/results.jsonl substitution_lab/offer.json | cmp - substitution_lab/replacement.json
    python -m substitution_lab.planning_check substitution_lab/offer.json substitution_lab/results.jsonl
    python -m substitution_lab.time_rival substitution_lab/offer.json
    python -m unittest substitution_lab.test_construct substitution_lab.diagnostic_test

CPU times and timed-search counts vary. The planner regression recomputes
the question and every rival forecast before it obtains the answer.

The transferable component worth carrying forward is the partition of
future predictions, not the input syntax. A new mechanism must generate
the missing rival when the current set shares one wrong assumption.
Use the present planner as a cheap nonlearned control. Retire these
parser tasks. There is no G2, human-efficiency or recursion pass.
