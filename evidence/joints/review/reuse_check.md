# What the byte changes

This internal replay concerns [the eight-purchase diagnostic](../transfer.md). The
reader contributed to the original guard design. The checks below cover its
execution and scope and carry no approval authority.

Run from the evidence root, using the recorded NumPy environment.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest joints.review.test_reuse_check
python -B -m joints.review.reuse_check
python -B -m joints.review.guard_integration
```

Outputs correspond to [reuse_check.json](reuse_check.json) and
[guard_integration.json](guard_integration.json). The first reads the sender
and receiver archives. The second is a separate post hoc calculation.

## Replay

The transfer reader imports earlier review code for the bitset semantics,
neutral query menu, structure bank, candidate arithmetic and integer D01
interpreter. It checks the paid sender labels, recorded practice linkage,
frozen 16 and fresh 32 nominations, full projection, candidate hashes and
all 16 predicate tables for 80 sender choices. Only the first four-bit
relation survives independent input bit flips and canonicalization. The reader
reconstructs both recipient schedules, all 640 responses, state and
forecast commitments, meters, exclusion sets, and all 1,560 receiver fits.
For Flat it also computes variance reduction directly from both possible
responses. It compares D01 with assignment-set intersections on 411,840
paid and fresh predictions and fits rational heads from the paid replies.
Repeated inputs and identical programs share computations. All checks
matched. Posterior and loss hashes use the recorded operation order,
alongside independent numerical comparisons to 2e-11.

The Guard and Flat tapes each cost 320 requests over 40 recipients,
respectively 1,495 and 1,765 actions. Sender prefix charges are nested.
The 640 sender purchases through 16 are part of the 1,280 through 32.
The reader checks reported eligibility, wire size, CPU and memory caps.
It cannot certify historical timings, temporal isolation or process
boundaries. It takes the original practice logs and sender Info designs
as inputs. The experiment supplies donor associations and the rule that
one byte multiplies one prior weight by twelve. The receiver learns no
binding from the sender. For any identical supplied canonical value it
performs the same computation as a hand-supplied value.

## Realized comparisons

The live 16 senders issue the intended shape for 7/8 Mesh and 4/8 Stop
cases. At 32 the counts are 8/8 and 7/8. Every matched control emits 15.
The cyclic wrong message maps 7 to 15 and 15 to 0. Both outputs leave
the prior unchanged. The 16 opposite donors for Mesh include three
actual Mesh bytes because their Stop donors chose Mesh. The fixed
opposite predicate remains an informative wrong intervention on every
changed case.

Among 16 changed receivers Guard makes five Mesh and four Stop calls,
all correct on these draws. Gated intact at either deadline ties
guard-only on each of these receivers. Against Guard without a message,
the mean change in Q points is +1.973 on Mesh and zero on Stop.
Against Flat without a message these become −3.559 and +0.129.
Four Mesh and one Stop groups lose over two points in this latter
comparison. The distinct baseline matters.

Actual opposite messages at both deadlines lose 4.080 points on Flat
Stop 341204 and 2.993 points on Flat Plain 341200. On Guard Plain
341200 even the gated opposite loses 8.698 points, as does guard-only.
The prior wrong-call bound of 1.648 points applies to expected harm
on a changed law under a faithful, fixed opposite message and exact
fallback on identical evidence. It excludes ordinary controls,
misidentified donors, and the opportunity cost of acquisition.

With eight groups, simultaneous two-sided Hoeffding intervals using
all ordered pairs among 39 schedules and arms, five laws, Q and long Q
have radius 1.823. Every clipped interval is [−1,1].

## Finite conditional diagnostic

[guard_integration.py](guard_integration.py) enumerates the 256 reply
histories with adaptive schedules. [guard_risk.py](guard_risk.py) uses
integer likelihoods over all 18 price settings and an integer scale for
the structural prior. It splits large integers into base 2³⁰ limbs for
binary dot products. Each sum fits exactly within 42 bits. It compares
rational scores, including the shared squared-mean term, with the stated
ties-to-even rounding. All 768 decisions across neutral, Mesh and Stop
agree with the independent floating-point reconstruction.

Exactly 232 histories abstain. **On all 12 Stop calls**, neutral and
Stop priors both nominate Stop yet select the same control, index 2145,
as a strict optimum after rounding. On 12 Mesh calls the Mesh prior
changes eight winners from 455 to 1117 and two from 1042 to 1096. Two
stay at 2145. Thus a fixed gated Mesh byte equals guard-only on every
history. Every other fixed gated byte equals no message. This stronger
identity depends on the specified receiver, thresholds and integration
designs. It concerns emitted programs and refitted heads, even when
the internal probabilities and recorded costs differ.

Keeping each actual donor byte, recipient law, rates, orientations and
256 targets fixed, the reader integrates fresh paid-response noise
with integer path probabilities over 20⁸. None of the nine possible
probe words overlaps a target. It reuses the exact candidate semantics,
without constructing new D01 exports for unrealized paths. Harm is
always measured against the same Guard tape without a message.
The table gives mean Q changes in points over the eight fixed sites.

| Receiver | Mesh | Stop |
|---|---:|---:|
| Intact 16 | +1.6802 | −0.2306 |
| Intact 32 | +1.9035 | +0.2578 |
| Gated intact 16 | +0.9177 | +0.0031 |
| Gated intact 32 | +0.9407 | 0 |
| Guard-only | +0.9407 | −0.0003 |

The JSON keeps all 26 Guard arms including constants, opposite,
deletion and restoration. It records their per-group equivalences,
Q and long Q, gross expected loss and probability of loss
above two points. These calculations condition on fixed donors and
goals. They do not provide extra installations, evaluate Flat under
fresh noise, or establish transfer to new mechanism families.
