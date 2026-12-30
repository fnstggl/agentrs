# D09 • inferring a scheduling rule from A/B decisions

The [single joint proposal](../thermal/evaluate.md) improved forecast
error but failed on exact terminal decisions. Among 192 starts, 186
had eight wrong destinations and six had seven. One substitution pair
cannot reconstruct even one of those graphs. The upper bound on the
observed endpoints within the 448 offered pairs was 1,036 of 6,144.
The conventional restarts have already solved that calibration pilot.
Keep the paired learning algorithm. Move from ranking one completed
change to constructing several interacting terms before commitment.

The application is inferring which of two staffing schedules a local
allocation rule will select. This is a simulated ordinal choice
interface, with no human subjects, human preferences or external
teacher. Receiving a decision reveals neither the individual scores
nor any intermediate calculations. The question for the learner is
whether practice can teach it which partial sets of interactions can
be completed to explain how the ordering changes. Before training,
assess whether an exact posterior makes a superiority claim untenable.
Keep all evidence and legal queries available to that solver.

## Public setting

Eight anonymous teams. A schedule has five shifts. Each shift is
an arbitrary subset encoded by a mask 0..255, bit i for team i.
A request supplies two full schedules. Output is one bit, A wins
on ties, optionally inverted by the interface. A query costs two
reset plans, ten masks, 80 binary assignments and one decision.
The original rule adds the number of active teams across shifts.
Its only calibration is a single polarity bit determined afresh by
one equal-schedule request included in the evidence. No item score
or task label is observed.

* Same-shift interaction adds a signed unit when the two teams are
  both active in one shift. The replacement has six different
  unordered pairs sampled uniformly without replacement. Each sign
  is independently uniform.
* Handoff twin changes three uniformly chosen interactions to
  directed links. An independently chosen orientation determines
  who is needed in the preceding shift and who in the current one.
  No previous shift exists at the start of either schedule. Retain
  the signs and the other three simultaneous links.
* Keep the original counter, or invert its output only. Changed
  cases use normal polarity. No assumptions about stability of
  fitted bindings across a new recipient.

For groups h from 0 through 7 use Random(917502+h), sample six
lexicographically ordered team-pair indices in draw order, draw
the six signs, sample three slots and then draw orientation in
sorted slot order. Use identical initial schedules, offers,
passive continuations and judge motions across twins. The first
request compares one schedule with itself. The next seven have
equal nominal counts by permuting the forty bits. All 32 purchases
are ordinary binary choices. Contrast passive, fixed coverage and
active investigation. Freeze the same single graph at 16 and
refit only polarity at 16 and 32. Rebuilt competitors see the
entire transcript. Primary quality is exact win bits on 512 new
pairs of length ten with independent uniform masks. Score also
on equal-total plans separately. A practical improvement requires
two additional correct decisions per hundred versus no growth.
This is an internal screen. Future practice uses at most four
interactions, future held groups start at 100.

## What is identifiable

A control with one occurrence of i and j separated by a vacant shift
has the same nominal count as the two together or one directly after
the other. Comparing the latter with the control, then reversing the
order, identifies a negative, zero or positive contribution exactly.
Every distinct generated law therefore has an affordable separating
experiment against any known alternative. Neither an empirical tie
nor a label change is a new distinction. Use these isolated probes
as optional purchases for the conventional solver.

The number of complete graphs is 24,111,360 for simultaneous effects,
and 160 times as large for handoffs. The first shared query leaves
15 and 31 informative bits at the two caps. No deterministic policy
can guarantee exact reconstruction of every handoff graph even at
32. This also applies conditional on any policy random tape.
Exact reconstruction is a stricter question than expected ordering
accuracy. Keep partially identifiable units in the primary data.
Distinguish an unattainable identity guarantee from a learnable
increase in expected decisions. If the posterior-optimal admissible
action is affordable, adopt it and evaluate the resulting ceiling.

Compare a no-growth counter, fixed interactions, incremental search,
an independent exact consistency challenge including both classes,
and conventional statistical ranking. The diagnostic must test
behavior on goals after D01 execution and report any approximation
to posterior ranking separately from existence or count proofs.
Do not train for superiority on any saturated class or use unmeasured
priors as an advantage.
