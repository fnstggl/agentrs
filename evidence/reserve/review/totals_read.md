# Independent check of reservation totals

From the evidence root, with the original compressed archives in place, run

```
python -B -m reserve.review.totals_read
python -B -m unittest reserve.review.test_totals_read
```

The standard-library reader took about six single-core CPU seconds. The receipt is `totals_read.json`. I worked on Rival and Atlas. This check covers aggregate arithmetic and consistency of saved evidence. It gives no independent validation of those solvers. It uses neither the reporting implementation nor the simulator. It assumes the raw paid replies, confusion matrices, split scores, fitted heads, timings and process separation. It does not rerun training, selection or the VM.

## Units and scope

* All 366 input digests and ordered 40-case panels matched. I checked tape and graph commitments, pre-answer digests, replay decisions by saved digest, reference identity, score eligibility, exact counts, charged paths, and 4,240 method-by-law summaries. Each case has 3,072 held decisions in two halves. I multiplied each half score by 1,536, checked integrality, and checked the total against the confusion matrix indexed by the fitted head. The matrix alone cannot identify which half contained an error. No eligible row was dropped. All 27,680 grade records were eligible. Comparison tolerance for real-valued fields is 2e-12.
* A law has eight groups, hence 24,576 held decisions per method. The receipt arrays `joint_hits` and `joint_gap_hits` use rows Reserve and Fill and columns 16 and 32. Gaps subtract the highest observed competing total excluding oracle and replay aliases. At 32 the Joint graph remains frozen and cold alternatives are included. Joint trailed that maximum on both laws on **all ten schedules**. Only Uniform on Reserve (+9) and Rival on Fill (+117) led at 16. These maxima are descriptive, chosen after scoring.
* Quality contrasts use reference minus comparator. The acquisition reference is Two Joint. Cuts use intact, with extra edit-minus-control contrasts. Late uses actual update. Transfer uses learned intact, with extra no-packet-minus-method harm. Adjacent XOR-one unrelated donors induce four two-group blocks for all 60 affected contrasts. Service margins are 0.9 times competitor mean seconds minus Retain mean seconds, averaging five laws inside each of eight groups. All 4,605 confidence intervals cover their **entire stated support**. No positive margin follows. The timing bounds depend on bounded costs and independent groups, which a single set of observed clocks cannot establish.
* Each 32-order tape costs 512 actions. Each buyer accounts for 20,480 actions and the capped calls in a fit include emission. Shared paths occur in multiple alternatives. Their costs cannot be added to obtain actual physical expense. The 4,000 replayed graphs agree by commitment and the replay calls met the caps. The audit table entries reuse the original judgment. They are identity checks, with no new observations or independent score samples.

## Diagnostic readback

The late updates recovered 21,803 and 21,675 hits on Reserve and Fill, versus frozen 21,378 and 19,871, and matched all 40 clean rebuilds byte for byte. The actual, idle, twin and replay histories charge 20,480, 10,240, 5,120 and zero actions respectively. All late outcomes compare heads on the actual 32. Late judge bills also retain evaluations at 16 for the applicable arms.

Over the four service requests, Retain used 30.352 CPU seconds including the common purchase. Cache used 30.189 and returned the same bytes. Retain missed the 97% target at 70 of 160 deadlines. Fresh and applicable once-only results matched 240 stored Joint references. Offline judging is separate. Ordinary caching already explains the retained decisions.

Recipient strata retain donor labels after the structural policy swap. Learned intact gained 189 and 1,594 hits over no packet. Deep intact exceeded it by 273 and 349 respectively. Learned intact harmed one of 40 recipients by 35 decisions, and the learned unrelated packet harmed six, at worst by 199. Packet provenance, binding order, selection inequalities, deletion and restoration matched the receipts. The six purchases cost 3,840 actions across recipients. Receiver fees include shared early and full fits where used. The receipt separately lists 7.191 CPU seconds of original grading and 2.381 of regrading. The recorded donor purchase clocks cover the full 32-order campaigns even though only 16 were used for the packets. The two donor methods on Two share that purchase.
