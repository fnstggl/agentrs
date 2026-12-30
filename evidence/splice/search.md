# From a predicted disagreement to a recurrent update

On the previously specified test-pair cases, compare a learned search
with crossed controls. Use no further training on evaluation results.
The full procedure is a diagnostic for constructing a hypothesis
from predicted future effects. It is a fresh fit to a given set of
observations. No incremental, efficiency or invention claim.

## Search

Start with one unnamed reset state. An unresolved call may go to
any already introduced state or create the next state, up to four.
Follow the paid words until they finish or block. Select the most
frequently blocking call first. Reject a candidate if the same
state must give both bits. Continue completing missing cells on
introduced states even after every paid word has a solution. The
search supplies no menu of complete programs. Limit the beam to 48
partial assignments at each number of fixed cells. Record all full
proposals reached, all cuts and any failure to synthesize. No forced
conclusion on exhaustion.

For each pair of compatible measured histories, score coalescing
their assigned states by the estimated advantage of equal over
different futures. Sum signed advantages over assigned pairs, give
zero to an unassigned pair or a split, and divide by the number
of eligible pairs. The preference applies to partial and completed
programs. For each unpaid continuation score a determined bit
by the expected advantage over a fair guess, scaled to [−1,1].
Give zero to unresolved paths. Add the average to the pair score.
At completion determine unknown decoder bits by the prescribed
cold majority rule. On both scores use the prospective forecasts
from before synthesis. Score all complete proposals. Break ties by
fewer states and then deterministic generation order. The two
terms need not be calibrated to final utility. Extra states can be
observationally redundant. This tests a specific learning hypothesis.

## Controls and readout

Keep the exact same procedure with either term removed, both terms
removed in favor of the measured training base rates, the initial
network, one pass, and two controls with targets rotated within
each training batch. The additional two-place rotation preserves
the practice shape. The one-place rotation exchanges shapes. Masks
stay with the original visible inputs, so both rotations also alter
which targets contribute to the loss. Unseen generator type does
not exclude equivalent behavior in random practice. Include a
separate learned pooled fit with shortest-first input and a distinct
blocked-call priority (the greatest number of terminal obligations
first), conventional evidence-driven state merging, constant and
last-event controls, fixed last-two-event memory and a posterior
vote diagnostic. Include the three-state and four-state priors and
their equal mixture, assigning no statistic to an empty or censored
support. This unrestricted per-word vote cannot be deployed as one
register under the frozen protocol.

Measure predictions on compatible pairs and unpaid continuation
bits at both prefixes. Include a deployment grade for every case
under 16, 32 with frozen bytes, and a diagnostic rebuild at 32.
Failures to construct a program score zero. Separately grade the
best member of each generated pool retrospectively on the same
goals and change selection alone using the rival scores. Never
send these grades to search. Count canonical outputs, behavior
duplicates and cases whose unseen performance was lost in selection.
Keep a dedicated replay, reset serialization and a dose of late
evidence changed only in diagnostic checks. All planned checks use
the same visible prefixes. Record actual work without claiming parity.
A conventional tie or defeat holds the gate.
