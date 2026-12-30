# Independent internal audit of the larger-board panel

The reviewer did not implement the original host, acquisition protocol,
editor, deployment or scoring. The only shared solver component here is
the additional public filter, which the reviewer supplied. Its identical
replay is a separate diagnostic. The broad solver and bounded witness
control were rebuilt independently. All observations were already in
the eight development archives.

From `evidence/` with Python 3.12 and the project NumPy environment,
one local run took about 45 CPU seconds for the panel and 2 for tests.

```sh
set -o pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m morphism.review.panel_check | cmp - morphism/review/panel_check.json
python -m morphism.review.test_panel_check
```

## Evidence and deployment

The independent host reconstruction and fixed-policy buyer gave the
same 512 paired cases, 4,096 active purchases, ordered traces, forecast
receipts and 102,400 commands. The bounded solver uses separate FIFO
queues by cost. Every generated option and score enters a reconstructed
receipt. Some buyer searches reached their expansion limit on 41 nested
cases. The final buyer and 15,000-expansion witness control selected
identical graphs on all 512 cases, so those two columns provide one
empirical outcome here.

The audit checks all 25 deployments per case at 16 and 45 at 32.
It reconstructs the visit mask and majority lamps from the relevant
paid prefix, including reset, with lowest-index ties and unseen default
zero. The original records commit to the graph, fitted lamps and D01
program hash and size. The reader regenerates the program, decodes it,
checks its outputs and delayed stores on every state and command, and
evaluates terminal hits by backward pair counting. The all-length
predicate uses pair reachability. All 35,840 grades agree. Each score
pair in `panel_check.json` gives hits out of 33,554,432 and exact
machines out of 128. At 32, unsuffixed 16-stage graphs keep their
structure and receive a fresh full fit. Reopen, repeat and suppress
use different structural evidence but all receive that same full fit.

The stored replay digest binds the five live updates. The check also
reconstructs prefix forecasts, D03 bindings, control substitutions,
structural evidence order, prior-memory digests and reported work
arithmetic. Fresh cold solvers receive empty prior memory. Identity
replay and restoration reproduce every live byte commitment. The
semantic sham is equivalent from reset on all words. The first-binding
cut removes a state-creation token's incoming edge in only 46 compound
and 105 nested cases. It improves one nested case, 968014, at both
budgets. A general split-specific causal claim would exceed this test.

## Holding evidence

* At 16 the live editor reached exactness on 97 compound and 56 nested
  cases. Broad enumeration reached 116 and 80. The live terminal means
  were 0.859 and 1.879 percentage points below broad. The greedy editor
  also exceeded both live means. At 32 the frozen live graph trailed
  fresh broad by 1.723 and 4.353 points, losing in all eight paired
  groups for each structural class. No uncertainty calculation is
  necessary to reject the required positive improvement on these means.
* Live added a state on 127 compound and all 128 nested cases. The 96
  exact compound machines with an added state had every state reachable
  yet contained equivalent states. A syntactic state increase alone is
  weak evidence. On the 32-reply fit, 20 frozen compound and 52 frozen
  nested graphs contradicted at least one paid observation.
* In nested 967602, reset requires lamp 3. Paid word 11 starts with
  `[0,3]`, requiring 2. The edges-only control reaches state 0 in both
  histories, impossible for any state-only lamp assignment. Live reaches
  states 0 and 6. Its seven states are reachable and pairwise
  distinguishable, and it is exact. The first-binding cut leaves
  185,174 hits out of 262,144. Broad and witness produce the identical
  correct program. This example demonstrates necessary capacity without
  a learned advantage.

## Limits

The joint enumeration counts peak at 3,825,565 and 3,755,973 reported
advances. No recorded solver exceeds ten million. These counters omit
work including candidate construction, some eligibility checks and
deployment. Timing and memory are reported by the original processes.
The audit does not establish matched total compute. It validates
commitments and consequences of learned selections. It does not
independently reproduce network optimization, digest-only internal
rankings, actual replay process isolation or the absence of a hidden
channel. The public-filter challenge above carries no independent
approval. These are development findings only.
