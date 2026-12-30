# What the missing first position really costs

This is a post-hoc unit regression on the failed shift/5103 record.
It changes no score or gate. The original screen is retired. The
diagnostic used one extra paid 12-action word. The longer separating
word below was constructed from frozen hypotheses and never purchased.

## Repair

The old inverse required every input to appear first. A more general
inverse uses the earliest offset d(a) where each input a appears in
any observation. At output time t, the newest possible unknown from
input a is tap t minus d(a), whenever t is at least d(a). A word
contains that unknown once if it has a at the corresponding position,
otherwise zero times. All later occurrences have known lower taps
within each branch. For the surviving binary operations a column is
bijective separately in each input. Thus toggling either bit flips the
output and only affects future internal states. The new unknowns enter
the current output by parity. The layer routine enumerates all assignments
to at most four new bits and retains every compatible branch. It reports
censoring when its branch limit binds. An export size failure cannot
reject an explanation of the data.

On the exact failed tape 45 occurrences of button 0 determine its first
11 taps. The last tap is unobserved because no paid word started with 0.
Under the 12-tap, two-history-bit hypothesis class, four explanations
remain, including two too large for the residual graph cap. The learner
predicted two different replies to twelve presses of button 0 before
purchase. That seventeenth response eliminated two. Both survivors fit
the enlarged tape with the same binary readout. The smaller one is
correct on all finite words by independent traversal. The other has 290
reachable states in the generated representation and makes a mistake
on action 13. Size preference could choose correctly here. It is a prior.

## Why more short words cannot resolve this pair

The two survivors have weights a = [13,11,4,12] and b = [4084,4086,4093,4085].
The latter complements every output bit. Each corresponding pair sums to
4097. For any n-action word, their pre-complement totals satisfy

    A + B = (1 + 2^12)(2^n - 1).

For n at most 12 this equals -1 modulo 2^n. Hence the n low bits
of B are precisely the complement of those of A. The output inversion
makes the observable streams identical. At n = 13 the extra term
contributes 4096 modulo 8192, flipping the thirteenth bit. The product
of the two reachable transition systems independently returns a shortest
witness of length 13. This argument is about this hypothesis pair.
It is not an impossibility result under the narrower conventional model,
which excludes large coefficients by design. The conventional baseline
already solved this case at 16. A result at 17 cannot rescue that loss.

## Reproduction

Use the decoded final.jsonl in decision.md. From evidence run

    python -m suffix_lab.diagnose suffix_lab/final.jsonl | cmp - suffix_lab/diagnosis.json
    python -m suffix_lab.ambiguity suffix_lab/final.jsonl suffix_lab/diagnosis.json | cmp - suffix_lab/barrier.json
    python -m unittest suffix_lab.test_frontier suffix_lab.test_mixed suffix_lab.test_pilot

The follow-up certificate uses the two saved structures and the one
already recorded extra answer. It compares their subsequent forecasts
without using later feedback to select a winner. The extra procedure
uses the same local readout function, without a new child isolation claim.

## Decision

Before admitting a future task to confirmation, ask whether materially
different predictions are distinguishable with the permitted interventions,
and whether direct reconstruction already saturates. Keep ambiguous tasks
as tests of uncertainty and stopping. For a future structural comparison
require an informative feasible witness before lock, distinguish prior
selection from empirical disproof, and preserve a full-strength cold
solver. Do not optimize another buyer on this source.
