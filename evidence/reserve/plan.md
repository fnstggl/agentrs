# Inferring constraints from denied reservations

D09 development only. The [arbitration study](../council/decision.md)
learned to predict individual comparisons but failed to construct
enough accurate combinations for deployment. Here there is **no**
conflict between any two different requests on the structural cases.
The first relevant error can require a group. Can a learner infer
an executable collection of sets, reuse it when the safety policy
changes and forecast decisions on unseen combinations? Compare to
ordinary matching and constraint search first. No further use of
arbitration outcomes for model selection.

## Local simulation

A workshop has ten anonymous benches and twenty-four job classes.
Each request consumes one bench for the rest of a session if accepted.
An accepted job can be freely reassigned between its eligible benches
when testing a later request. No previously accepted job may be dropped.
For each arriving job report acceptance or refusal after processing
the entire session. Refusal leaves memory unchanged. Job 0 is idle,
always refused, with no reset or other effect. Repeats are distinct
jobs of the same class. No physical devices or outside data.

* Keep assigns job i to the single bench (i−1) mod 10.
* Recode complements only that output.
* Route assigns each class one unknown bench independently.
* Reserve gives each class two distinct benches. Each class has
  a different pair. Accept only if the resulting jobs can be placed
  simultaneously **after removal of any one bench**. The placement
  may differ by removal. No actual bench is lost.
* Fill uses the same pairs, requiring one simultaneous placement
  on the ten benches without testing a removal.

Keep and Recode always use their stated code. The other cases in a
group share one fair complement bit. No observation noise. The
simulator uses ordinary matching. A testable alternative representation
stores the connected components formed by the admitted edges and
whether each component has an available spare. It need not retain
the old edges. In Reserve a cycle violates the single-loss test.
In Fill a component can have as many edges as vertices. Reassignment
can change feasibility far beyond either endpoint's last request.
Counting requests by class, or forbidding all pairwise conflicts,
cannot capture this. Bench permutations are immaterial.

## Evidence and objectives

Each session costs one reset, fourteen tokens from 0 through 24
and one terminal read yielding fourteen bits. Charge 16 actions.
All choices must be fixed before replies. Start with fourteen zeros,
then a single 1 followed by thirteen zeros. Both openings have
identical answers across the two safety policies. Buy fourteen
more sessions by the 16 freeze. Then buy sixteen more. Fit a
fresh binary head from scratch at each cap. For each of the two
program output values take the majority displayed label on all
positions mapped to that value, using identity on ties or if absent.
No other feature, label, table of answers or persistent calibration.
Score exact displayed accuracy, Q in [0,1], on all decisions of
128 fresh sessions of length 24. Report both halves. Give the same
data to all competitors. Freeze D01 bytes at 16, include cold 32
reconstruction and any later diagnostic separately. Enforce 256
instructions, 32 delayed cells and 65,536 charged entries.

Use eight paired groups g=388700..388707. Random(g) draws 24
randrange(10) bench labels, then sample(list(combinations(range(10),2)),24)
in position order for the two shared laws, then getrandbits(1).
Use Random(g+200000) for goals. Draw each token independently by
choice from range(1,25) for the first 64 words. For each remaining
word draw sample(range(1,25),7), then 24 independent choices from
that subset. Reserve recipients g+1000 with new names, remapped
bench identities, flipped output and swapped safety rule. No goal
replies, state, policy, group identity or scorer access during inference.

Run every arm single-threaded. Allow ten CPU seconds for all buying
decisions and five per complete fit including D01 generation, maximum
512 MiB peak. Score any cap failure zero. Keep setup, practice,
calibration, judgment and audit costs separately. Treat 97% as
the service target and two points over no growth as practically
useful, roughly one fewer wrong assignment every two sessions.
Use paired two-sided simultaneous 95% Hoeffding bounds over up to
100,000 exploratory comparisons. Keep all ties, failures and
unedited controls. Eight groups are feasibility data only.

## Pilot and stopping rule

Before learning, challenge the premise with legal adaptive and fixed
buyers, an independent conventional solver with full grammar, fresh
calibration, privileged witness, no-growth baseline, perfect inverse
sentinel and ambiguity checks. Distinguish an alternative that merely
fits the session log from one with different future behavior. Do not
train for superiority if a real solver reaches the quality ceiling.
Otherwise target the observed deficit through learned proposals for
joint feasibility with smaller paid practice. One initial learner
and at most two material revisions with unchanged diagnostic laws.
Never convert this development screen to confirmation.
