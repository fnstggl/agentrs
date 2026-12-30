# Keep possible hidden trajectories through the edit

Implementation regression only. Frozen practice results are unchanged.
partial.js splits a group of possible edits by what a missing instruction
would return now. It propagates the corresponding full future state and
keeps a distinct set of surviving edits per state. Earlier agreement on
observable readings never forces histories into the same hidden state.
One intervention can eliminate an entire proposed graph family.
The primitive arithmetic, two-instruction scratch search space and
breadth-first questioning rule are supplied by the developer.

On a constructed scalar recurrence, start with [4,4] returning [2,1].
Of the 25,872 two-instruction candidates, 41 remain. Before paying, form
the forecasts of all survivors. The query [7] returns [4] and leaves
three candidates. Then [1,7] returns [1,3] and leaves two. Stop on
exhaustion of the two-input horizon, which alone does not prove equivalence.
The separate product check exhausts all reachable pairs in 39 states.
Both programs implement the same rule. On nonnegative integer x and
previous reading r it is max(0,ceil((x-r)/2)). Subtracting floor((x+r)/2)
from x and clamping gives the same result as rounding up half the
positive difference. This is a developer-selected fixture.

The first serialized D01 graph in ported.json agrees on all 6,561
four-command streams under a distinct JavaScript interpreter. The source
includes a finite check of 7,756 membership decisions against direct
simulation. Reproduce with node partial_check.js and node solo.js.
The recorded port was executed in V8. It has not been used to change
the prior test scores or to certify production behavior.

## Preserve the negative controls

The initial Python integration at seed 4081 began with four paid words,
[4,4], [6,2], [1,7], [8,5]. The search retained 12 candidates with the
same final operation. Its first fitting local site contained five repairs.
The first pairwise question required three steps and exceeded the two-step
cap even though other pairs were separable. A bounded group search found
a legal question [1,8] but the surviving local explanation achieved only
3,155 of 6,561. Reopening the final operation plus a latent input produced
seven combined options. The second query [2,8] ruled out the remaining
local candidate. The fresh process reported 6,561 with the edit, 401
after removal of delayed signals and 6,561 for sham and restoration.
The executor disconnected before those Python files could be uploaded.
These are development observations pending publication of that source.
The JavaScript implementation is a separate reproducible reconstruction.

The same two scratch programs already fit all four original words.
solo.js independently enumerates the full restricted language and proves
both by comparing their complete reachable states to the scalar recurrence.
The two extra experiments were unnecessary for a solver with this grammar.
No learned acquisition, speed or retention advantage is established.
The useful repair is to reopen more than one linked operation and propagate
alternative histories. The 64-task preflight remains closed. G2 is open.
