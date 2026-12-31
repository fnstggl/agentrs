# Exact span identification and a conventional buyer

This preflight uses invented inputs only. From the evidence directory, run

```sh
python -B -m unittest marking.review.test_identify
python -B -m marking.review.identify_check | cmp - marking/review/identify_check.json
```

`identify.probe(ask)` consumes one eight-integer request and one eight-bit reply at a time. It commits the prior transcript digest and next order before the callback. It completes all 32 orders with fixed pseudorandom fill after identification. The `solved` field is the order count when the decoder had a complete answer. `fit(x,y)` is a replay decoder for this particular complete policy. It checks order identity. It assumes noiseless, realizable replies. Use a separate consistent-set solver for arbitrary prefixes, including 16. No panel outcomes or generator indices are inputs.

## Finite machine and aliases

Write P for an open A, R for a qualified C. Both start at zero. First output E AND R for Sequence, E AND P AND R for Concurrent. Update simultaneously by

```text
P' = A OR (P AND NOT B)
R' = (C AND (P OR concurrent)) OR (R AND NOT D)
```

This follows by splitting suffix witnesses into new and surviving ones. A start overrides cancellation on its own line. The tested endpoint uses the old state. All 32 predicate letters can be realized because the nine roles are disjoint. All four states are reachable after two lines. For Sequence, observe R by E alone, and observe P by C and D together followed by E. For Concurrent, C alone then E observes P, and A alone then E observes R. Thus each machine needs four residual states or two bits, which can share one integer cell. The receipt gives distinguishing suffixes for all six state pairs at equal elapsed time. Zeros can pad after any distinction.

The first mandatory order discloses display sign. The second separates static and dynamic. The third line of Sequence has indicator A1 C2 E3. Its three independent projections identify the signed literals in A and C and the single E. The fourth has indicator

```text
E4 [ A1 C2 (NOT D3) OR (A2 OR (A1 AND NOT B2)) C3 ].
```

With A1, C3 and E4 true, fixing A2 and C2 false exposes NOT B2 on all remaining flags. With A1, C2 and E4 true, fixing C3 false exposes NOT D3. Every ordered pair literal is determined by its truth function.

Line two of Concurrent has indicator A1 C1 E2. This recovers E and the two positive and two negative start literals. With all other flags off, put one positive and the other proposed negative on the first line, the other positive and the first proposed negative on the second. E on the third then distinguishes the two possible pairings. After A alone, C alone with arbitrary guard flags and then E tests NOT B on line two. Interchange the roles to recover D. The simultaneous exchange of (A,B) with (C,D) preserves all behavior. It is the only dynamic alias. Concurrent can mark at line two and Sequence cannot, for any assignment.

There are 79,833,600 distinct unsigned Sequence functions and 39,916,800 unsigned Concurrent functions. Static assignments have only twelve possible functions before signing. Rewire on flag zero is exactly Keep or Invert according to polarity. The total number of signed response functions is 239,500,824. An ordered posterior must preserve these multiplicities. The receipt includes shortest witnesses found by breadth-first search on pairs of machines over all 4,096 possible lines. For assignment 0 through 8, the order beginning 17, 256 distinguishes the laws at line two. Reversing B first appears on 1, 4, 16, 256 for Sequence and 1, 20, 256 for Concurrent. Each can be padded to one legal order, 26 actions, after the two openings.

## Class and witness by covering

U is 4095. It reports the current open condition and does not change either state. For each of the eleven balanced Paley rows X, use Y its complement and submit

```text
X U X U Y U Y U
```

The checker verifies that the 22 rows including complements have six bits each, each flag pair occurs five times and each triple twice. Each four-set occurs zero or one time. Thus a required pair of positives and two excluded negatives is matched by t = 5 − 2 − 2 + λ4 rows where λ4 is the number containing all four. In particular t is one or two. Swapping which of those four flags must be positive leaves t unchanged.

Concurrent updates on a repeated fixed letter are idempotent. Its reports at positions 2 and 4 agree, as do 6 and 8. A positive at 2 certifies Concurrent and both starts on X. For Sequence, the pair at 2 and 4 is exactly 0 followed by A(X)C(X). A rise at 6 and 8 occurs exactly when both starts hold on Y, assuming no prior X witness. Indeed a rise requires C(Y). Since the first Y failed to give a report, X left no open A, so the second Y needs A(Y). Conversely, if both starts hold on Y neither holds on X. A complete eleven-order scan must therefore identify the class. Together with the openings this costs at most 338 actions. Static E is read directly in one more order after the openings by sending four binary index masks.

The adaptive buyer stops scanning on a certified row W satisfying both starts. If no direct certificate appeared, the class is Concurrent. All t good rows are complements Y with a positive report at 6. A false candidate requires the starts to split across X and Y. There are only t such complementary pairs, by applying the same count with one predicate reversed. Thus there are one to four candidates. For h candidates at most floor(h/2) can be false. Test at most that many individually by starting a fresh order with Y U. If they all fail the next is good. These extra two orders suffice in the worst case. The checker considers all 11,880 ordered start placements and 39,600 possible subsets of cross hits, even those unrestricted choices of blockers might not realize.

## Recovering the wiring

* For Sequence, Q W U reads A(Q) at line three. W Q U reads C(Q). Each positive lies among the six set bits of W and each negative among the six clear bits. Three binary index tests per literal suffice, giving twelve orders. For a positive test, set only the chosen subset of W. For a negative test, clear only the chosen subset of its complement.
* For Concurrent, Q U at reset reads A(Q)C(Q). Flip one bit of W to test its membership among the four required literals. At most five tests per side suffice to recover both members from six, followed by the pairing test above. This takes at most eleven orders.
* The first two start queries begin Q W U W for Sequence and Q U W W for Concurrent. The processor is now active in either law. Lines five and eight independently read E on arbitrary masks when lines six and seven are W. This gives all four binary index tests for E within existing orders.
* Seven unused flags remain. The nine masks in `CUTS` give distinct nine-bit signatures column i AND NOT column j for all 42 ordered pairs. They were found on artificial seven-bit directed cuts alone. The property is inherited by the first five columns after removing the D flags. Test D first and B next, in batches of three masks per order. Six orders suffice.

For the last step let W now set the two positive starts and E only. T denotes a cut mask on unused wires plus the indicated fixed settings. On Concurrent, W T1 W T2 W T3 W U reads the three complements of D at positions 3, 5 and 7 when each T has A true and C false. Exchange A and C for B. On Sequence, W W T1 W T2 W T3 W reads the complements of D at 4, 6 and 8 with A true and C false on T. For B put both starts false, D true and E true on each T. Use W T1 W T2 W T3 W U. Each T clears R and leaves P equal to the complement of B. The next W copies P into R and restores P. Read at 4, 6 and 8.

This gives 2 + 11 + 12 + 6 = 31 orders for Sequence and 2 + 11 + 2 + 11 + 6 = 32 for Concurrent. The checker additionally exercises 7,200 start and E placements per law after relabeling the two six-bit lists, all 840 joint guard placements per law on seven wires and 300 complete signed synthetic acquisitions against direct suffix matching. These reductions accompany the proof. The full 12P9 population was not directly enumerated. Admission timing, compilation and grading of actual acquisitions must be checked separately.

## Limits of inference

After openings the first two Sequence outputs and first Concurrent output have no information about the wiring. A worst-case counting bound for known mode needs at least five further Sequence purchases or four Concurrent purchases. This leaves a gap to the constructive upper bound. The strategy does not establish optimality at 16. At 32 all consistent solutions on this buyer's complete tape are behaviorally equivalent. A valid unrestricted fresh solver on the public family can therefore be perfect. A frozen method cannot exceed that quality. This ceiling is specific to a legal acquisition design and does not extend to arbitrary passive transcripts. For paired quality differences in [−1,1] the prescribed two-sided Hoeffding half-width at eight groups and 50,000 contrasts is 1.90451. Even a perfect empirical difference cannot certify superiority under that family.
