# Learning resource conflicts from job completion times

D09 development. Keep the expensive relationships that mattered
in the [compression pilot](../bitcost/plan.md), but test the specific
assumption that made clean conditional enumeration effective there.
In a partition, learning that A shares history with B and B with C
also resolves A against C. In a job shop, two operations can each
share a different machine with B and be independent of each other.
A reservation can constrain later work even after an unrelated
short job finishes. Its effect can also disappear off the critical
path. The new problem is to estimate **when** a conflict constrains
the final time, and learn a program using that distinction.

This is a discrete scheduling simulation, with no outside facility,
operating data or physical control. The initial rule is to serialize
every job. A public request resets the timetable, submits zero
through ten jobs in order and asks for one total completion price.
A token 8j+d−1 specifies type j in 0..23 and duration d in 1..8.
Repetition is unrestricted. One reset, one action for each job and
one terminal action. Keep durations and both job fields in the bill.
Start with the empty request and [7]. No release times. A new job
always appends reservations behind those already made on the
machines in question. No insertion into gaps, no reordering and no
other rules. No visibility of resources, starts or individual finishes.
Choose all further orders using only paid evidence and public priors.

## Paired installations and timing

For each group 481600..481607 use Python Random(g), and for each
of the 24 job types draw an ordered pair of distinct machines by
sample(range(8),2), independently with replacement between types.
Keep duplicate pairs and unused resources. Draw a bit position in
0..4 inclusive, an overhead in [10,18], a rate in [1,1.25] and
a sign by 1−2*getrandbits(1). All calendars start at zero.

* **Serial** takes time 2d per job on one resource. **Invert** changes
  the price sign. **Lane** assigns a job of type j to one of two
  independent queues by the drawn bit of j. Each takes 2d.
* **Coupled** must hold both machines simultaneously for 2d. Start
  at the later of their two release times and update both.
* **Handoff** reserves the first machine for d from its own release
  time, then the second for d after both the first step finishes
  and the second machine is free. Release the first as soon as its
  own work ends, even if the second step has yet to begin.

Total time is the largest completion across all reservations, zero
on empty. Return the sign times (overhead + rate times total time)
plus Gaussian noise with standard deviation .09, from
Random(g+300000), gauss in call order. The first law uses positive
sign and the second negative, others use the draw. The two changes
share all pairs, rates, signs and noise. Never supply this key,
law, individual releases, primitive costs, rate, noise, resource
addresses, accepted actions or scored examples as supervision.
All legal requests succeed. Reversing every pair preserves Coupled
but can change Handoff. Permuting machine identities preserves all
prices. Conditional on any allowed history the first resource of
a type is still uniform under the permutation-invariant population
prior. Keep algorithms that exploit these symmetries.

## Durability

At each installation use Random(g+800000) for 128 long goals.
Draw each length uniformly 14..20 then draw independent uniform
tokens in 0..191 in order. No short purchase can be a goal. One
hit means within .45 of the clean price, less than half a tick
at every legal rate. Measure mean absolute error, fraction with at
least 104/128 hits, first tested cap reaching that criterion,
censoring and capped traces. The minimum useful gain over the
initial rule is four additional correct decisions per 128, enough
to prevent a one-tick error on one job list per 32 quotes.

Compile exactly one ordinary D01 integer program. Use at most 24
registers, 240 nodes and the existing D01 limits. Tables for the
two assignments per type, individual fields and scalar arithmetic
only. No precomputed conflicts, schedules, pair decisions or goal
answers. Read one integer in 0..320 at terminal token 192. The
only head fits an affine price to these times with free intercept
and unit squared penalty on slope deviation from the empty reading
sign. Use fresh fits from zero at 16 and 32 with the same graph
bytes frozen at 16. Also permit new inference from all 32 at the
later cap. Keep no-growth, full control library, matched generation
and distinct conventional competitors including all stronger feasible
inverses. Meter one thread, 15 CPU seconds and 4 GiB per buyer and
per independent fit budget, retaining failures at zero. Grade and
verify separately. Use simultaneous two-sided 95% paired bounds over
all within-law equal-cap comparisons on eight independent groups,
as in [the previous screen](../pulses/screen.md). No confirmation.

## What this test can establish

Before training measure the actual collisions, conditional ambiguity,
experiment costs, true-structure readout, independent competition,
static and feedback designs. Register solvers before results. A
legitimate ceiling in either changed law at 16 or 32 vetoes superiority.
If there is headroom, test whether learned messages between job types
can construct useful hidden incidence and delayed releases. Compare
the best full reconstruction, individual-resource updates and
preserved pair dependencies on the same purchases. Training uses
prices only on small shops and incomplete combinations. Exclude all
full 24-type, eight-resource compositions, testing and transfer cases.
Keep ordinary renaming distinct from transplanting a delayed rule
to new types. No use of either independent transfer-stage source.

An exact acquisition shortcut in another problem supplies no result
here. A negative on this same source permits at most two substantive
learner revisions. In particular, a better head alone cannot be
credited with inventing a resource dependency.
