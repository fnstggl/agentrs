# What changed after a scheduling conflict?

D09 development, new feasibility screen. The [preview study](../residency/decision.md)
revealed the order of each file update in the paid response.
Can a learner construct a coherent explanation when even the
decision to update is uncertain? A noisy message can mean an
incorrect guess at a priority or a misleading report of a
previous decision. Here an edit can retract earlier inferences.

Consider importing scheduling shortcuts into an editor. The
editor maintains a **strict partial order** on six work items.
Each of 30 command keys asserts an ordered pair a before b
with a different from b. The labels are opaque. Each ordered
pair occurs once. Tests reset the editor to no constraints.
The user wants to forecast which requests would conflict before
applying a new script. This is simulated ordering feedback,
without human data. The [static freight switch](../freight/plan.md)
used a single path query. Here the unknown ordering changes
at every edit and a previously true comparison can disappear.

## Session rules

The internal conflict bit is one when b already precedes a.
An existing or redundant forward constraint is harmless.
On a compatible request add the asserted pair and close under
transitivity. Compare two repairs on a conflict.

* Protect leaves the order alone.
* Promote first forgets all comparisons **ending at a**.
  Keep every other comparison, including inferred ones.
  Then insert a before b and close under transitivity.

Removing the column ending at a leaves a transitive order.
The new pair has no reverse path, so both updates preserve
irreflexivity. For any key x and its unknown inverse y,
the sequence x,y,x yields 0,1,0 on Protect and 0,1,1 on
Promote. The first two ticks are identical. A single
repeated key can never provoke a conflict. For distinct
a,b,c, the pairs a→b,b→c,c→a conflict at the third step.
Replacing a→b with a→d avoids that conflict. The last
request is identical and the initial features collide.

The controls ignore constraints. Keep and Invert indicate
an immediate repetition with direct or reversed coding.
Rebind signals equality with the command two steps back.
Missing commands never match. For every device report
the bit after a possible global flip and an independent
reporting error with probability 1/10 per tick. Errors
do not change a scheduling decision. No solver receives
the true decision, item names or command dictionary.

## Exercise and split

An order costs one reset, 24 tokens in 0..29 and one read.
Return all 24 reported bits at once. Pay 416 moves through
16 orders and 832 through 32. The first orders repeat
key zero then key one, each for all 24 steps. There is no
reply within 16 primitive moves. Allow all subsequent
commands, repetitions and order choices. Score every case.

Use eight development groups g = 773400..773407. Reserve
773500..773507 for recipients and 773600..773607 for
revision. With default_rng(g) permute the 30 ordered pairs
in lexicographic order. Then draw one integer in 0..1 for
the shared display reversal on changed cases. Couple
report flips across conditions by default_rng(g+100000)
drawing a 32 by 24 matrix of uniform floats below .1.
Random keys, other conditions and hidden noise never enter
a fit. Inferences may exploit the full public prior.

Evaluate 256 fresh 36-step scripts. With default_rng(g+1000000)
draw a 256 by 36 array of uniform integers 0..29, then
uniform floats of the same shape, then integer lags 1..8.
For a float below .2 and a valid lag, copy that earlier
command in the same script. Otherwise retain the integer.
Target the actual conflict or control bit with the correct
display reversal **before** report noise. Score all 9,216
decisions equally. Also give exact scripts and last twelve.
The operational target is .95. A useful lead over no growth
is .0625, one avoided mistaken warning per sixteen edits.
Keep [harm, sham and interval rules](../conduit/plan.md).

Use a D01 integer program with a binary output and no
precomputed script answers. Fit only the sign by majority
of agreements against the observations from scratch, direct
on ties. Freeze all program bytes at 16 and refit that head
at 16 and 32. Compare fresh induction using all 32 orders.
Allow five single-thread CPU seconds and 512 MiB separately
for a buyer and for a fit including the head. Misses score
zero. The true order fitter is a privileged diagnostic.

## What can be learned

Check deployment, possible ambiguities, blind coverage,
feedback, ordinary inference and a strong independent
challenger before training. Count actual choices and
contradictions. Keep a critical distinction between a
noisy observed response and an unobservable computation.
A finite likelihood ratio cannot certify impossibility
of a command layout. Test behavior under legal scripts.

If meaningful room remains, learn from public consequences
on smaller orders. Test transfer to the complete six-item
layout with longer chains and previously unseen repairs.
Build state updates out of per-item tests and delayed
writes, not a choice among hard-coded complete editors.
Check how often a useful edit is missing, removed or
ranked incorrectly. Separate learning the bindings from
learning the state update. Keep all schedules, strong
control programs, the fixed panel and cost meter through
at most two revisions. No confirmation on this panel.
