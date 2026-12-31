# Readback of contact installation and release

This internal reconstruction uses the six paid archives, their saved
challenge medoids and the four local practice checkpoints per history.
It imports no producer modules. The author contributed the conventional
factor method upstream. Its inferred tables are inputs to this check.
This readback makes no independent claim about their optimality, their
search traces or the generation of training evidence.

## Coverage

* Matched the public state and coefficient seals at batches 0, 1, 10 and
  100 against locally solved 39-dimensional regularized normal equations.
  No private coefficients are included in the receipt. Only the group
  pairing selects the history.
* Checked 240 ordered tapes and both release prefixes, including their
  prefix commitments, public answers and opening offsets. Verified the
  anchor bytes, bound each chooser to the motion rows alone, and repeated
  the literal bypass. The 192 bypasses all occurred on Keep and Code.
* For each of the other 288 prefixes simulated all 451 programs. Incidence
  masks over simultaneous proposals determine both cancellations and
  future holds. Refit each offset from its own predictions. Recomputed
  the 39 features including effects relative to both refitted singles,
  every learned, marginal, exchanged and paid score digest, all rounded
  positive counts, choices, random controls and reset identities.
* Independently lowered the selected programs into canonical D01 with
  shared nodes. Matched all 6,720 serializations, selector and equality
  sites, charge, footprint, and intervention bytes. A separate vector
  interpreter ran each distinct verified graph per tape on the paid and
  freshly regenerated longer words. It reads the previous cells for the
  entire tick and commits writes together. It covers the opcodes emitted
  here only. Duplicate bytes share the same raw execution in this review.
* Checked all 10,080 grade records, their fresh head tallies, prediction
  bytes, both lengths, frozen identities, scores and eligibility. All
  passed the recorded cost thresholds. The sums for reused computation
  and new selection match the available parts. Intervention records
  include incremental work in totals only. Their totals were checked
  against the cost of the live program. Raw clocks, provenance of
  timestamps and process isolation cannot be certified by this readback.

## Findings

Deleting the learned dependencies matched the no-link forecast, including
its head, in every case. Swapping comparisons, replay and restoration
matched the intact choices. Cut and live preserved nodes, cells and
execution charge. In 143 of 480 cuts, a reference number took one more
digit, so the raw serialization was one byte longer. The other 337
lengths matched.

The following means use all 144 noncontrol schedule and installation
pairs per deadline. The same eight groups and jobs recur across designs,
and these means are descriptive. Both controls were perfect for the
learned and marginal arms. Every noncontrol learned decision installed
two links. Its raw predictions changed on the finite goals in 144 of
144 early instances and 143 of 144 rebuilt instances.

| Release | None | Learned | Marginal | Paid | Random |
|---|---:|---:|---:|---:|---:|
| 16 | .29107 | .29972 | .29555 | .30290 | .30054 |
| Frozen at 32 | .29452 | .30032 | .29658 | .30290 | .29742 |
| Rebuilt at 32 | .41225 | .40997 | .41759 | .42828 | .41048 |

At 16 the selected estimates averaged +.01143 over no contacts. Realized
gain averaged +.00865, with 60 ties or harms. For rebuilt programs, the
estimates averaged +.00668 and realized gain was −.00228, with 73 ties or
harms. The practice credit horizon and scored jobs differ. These numbers
do not isolate estimation error from that change or selection effects.
The frozen comparison carries the earlier estimates forward without new
selection. In the JSON, paired comparisons list wins, losses and total
additional correct answers. Each eligible grade has 256 opportunities.

## Reproduction

From the evidence root, use the existing local checkpoints and public
archives. If checkpoints are absent they can be regenerated with
`python -B -m carousel.train 0 1 2 3 4 5 6 7` in the original numerical
environment. Exact floating point digests depend on that environment.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest carousel.review.test_read_contact
python -B -m carousel.review.read_contact | cmp - carousel/review/read_contact.json
```
