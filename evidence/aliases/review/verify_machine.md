# Independent editor state and preflight review

The graph builder is the subject of this check. The reader uses its canonical bytes, a separate typed interpreter for the emitted D01 subset and a separate abstract editor. It compares with the supplied host on invented examples and reconstructs the actual preflight from the public generator specification. Run from the evidence directory with NumPy and one CPU thread.

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest aliases.review.test_verify_machine aliases.review.test_verify_checks
python -B -m aliases.review.verify_machine | cmp - aliases/review/verify_machine.json
python -B -m aliases.review.verify_checks | cmp - aliases/review/verify_checks.json
```

## State proof

The abstract state stores four bits and either a parent per name for Subscribe or the partition of names sharing each object for Share. A self parent denotes no subscription. In Subscribe a Set writes to the author and its direct clients, then cancels only the author's listening link. A Copy updates only its destination, even when other names listen to it. Cycles cause no recursion. For Share the reader removes a destination, joins it to the source class or makes it a singleton, and renames each class by its least remaining member. A Set changes exactly that class. The register encoding of each update mask is reconstructed from these relations afresh.

Breadth-first closure from blank yields 3,320 Subscribe states, 94 Share states and 16 per independent control. The depths include 147 Subscribe states first reached after six edits. The transition audit includes those longer histories. A one-hop chain, a cycle, repeated receipt, detachments and reattachment are tested separately. In particular, after copying a blank name all four displayed marks remain blank. A later Set at the source can change the destination only with a lasting relationship. A later Set at the destination affects the source through sharing alone.

A crossing-half four-clause fixture tests the complete state transitions. The two saved context halves are checked separately against all old half values and all 152 legal individual tokens. A static dependency check locates the Boolean trigger and verifies that after cutting this value, no physical write or inspection can read a context latch. Each latch update depends only on its own old value and the token. Verify the Boolean trigger on all 4,096 inputs. For each reachable physical state and each possible trigger result, test every legal token, including both kinds of context token. Compare the new marks and update masks and the returned inspection bit. Thus the complete transition holds by induction for the tested fixture and controls. The separate packing test covers 49,152 ordered copy encodings. These checks assume the public valid-word framing. They do not assert that the integer graph itself rejects every unframed token stream or test every possible clause assignment exhaustively.

| Fixture | Registers | Nodes | Static charge |
|---|---:|---:|---:|
| Keep or Flip | 4 | 51 | 1,203 |
| Clear | 4 | 43 | 1,195 |
| Subscribe | 10 | 154 | 3,034 |
| Share | 10 | 165 | 3,173 |

The longest table has 192 entries. The worst legal goal uses 37 tokens. The longest recorded goal used 33. The fit check covers all prefix lengths zero through 32 and all possible mismatch totals, including ordinary orientation on ties.

## Recorded goals and bounds

The reader regenerated the eight group sources, 42 ordinary endings and 43 examples per edit direction per group. The preflight matched byte for byte. All 5,120 terminal replies matched with the true orientation and the inverted reference missed all of them. Repeatedly inspecting all four names after each edit verified 205,720 mark values, including 25,680 for the original representative group. The recorded goal workload was 51,430 edits, 414,220 settings and 107,590 tokens. These are clean evaluator calls. No extra meter outcomes are supplied to inference. The preflight uses privileged orientation. It does not test a noisy fitted deployment.

For each goal vector try all four possible deterministic functions of the snapshot bit, allowing even a constant answer and selection on the goal labels. The resulting minimum error totals are 117 Subscribe, 211 Share and 252 Clear out of 1,024 each. Only one Subscribe group can reach 116 correct out of 128 with this information. No Share or Clear group can. The bound concerns only the snapshot bit on these specific goals.

For the two-rule exercise the first two clauses exchange their negative flags. The setting seven isolates the first clause. After the required openings the event of reports [0,0] has likelihood 15/256 for either orientation under either rule, preserving the uniform prior. At that checkpoint use two additional readings. Either alone is uninformative. Their parity gives the optimal rule guess when both are known, correct with probability (15²+1)/16² = 904/1,024. Including a cost of 0.01 per additional reading, the optimal rewards with zero, one and two more of these readings are 0.5, 0.49 and 0.8628125. The complete four readings require three edits, 22 settings and nine tokens. For an already known unchanged state the corresponding rewards are 1, 0.99 and 0.98. This comparison concerns identification of these two specified rules only.

## Exact identification under feedback

There are 12!/(4! × 2⁴) = 1,247,400 distinct full trigger functions. A two-flag query identifies a positive pair exactly when it fires. Adding a third flag to that pair suppresses it only for the clause's own negative. This also proves distinctness. For a uniform rule, even reveal the change law and display orientation. The two opening observations give no rule information. Condition on them and the buyer's independent random tape. For each fixed rule a length-n discretionary transcript is in bijection with the n independent flip bits, including under feedback. A transcript with k flips has probability 15^(n−k)/16^n, with multiplicity choose(n,k) per rule. Even a buyer that stops early can be padded to n observations.

Each transcript permits at most one correct rule guess. Summing the largest 2^n masses across the rule and transcript pairs and dividing by the rule count bounds any exact-identification success probability. With 14 and 30 discretionary readings the bounds are about 0.5321% and 72.8544%. This statement is over the uniform prior with independent channel noise and no setup key. It does not bound goal accuracy or the results on a fixed group panel. A predictor may succeed while many rules remain possible.

The state replay took about two CPU seconds and the full preflight about five. These are local implementation checks. They supply no estimate of runtime on a different device, no learning result and no gate approval.
