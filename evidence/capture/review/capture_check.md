# Which hidden writes can be identified?

The [checker](capture_check.py) uses synthetic examples and the complete source grammar. It uses no development draws. From its directory run

```sh
python -B -m unittest test_capture_check
python -B capture_check.py | cmp - capture_check.json
```

## A blind control check

After commissioning, start twelve separate resets with +eᵢ and −eᵢ for each of the six columns. Read their first replies. They uniquely identify a signed raw control. Every legal trigger in the source is monotone, possibly decreasing, in any one coordinate when the others are fixed. The reason is that each leaf is used at most once, with subtraction reversing the order on its right argument. Hence G(0) = 0 permits a positive trigger on at most one of the two polarities per coordinate.

To mimic a signed raw signal with either global sign, the maximum before signing must be strictly negative on one polarity of its coordinate. Both triggers must have fired, since a miss on the first tick leaves a zero. Neither can then fire on the other polarity, contradicting the required nonzero reply. The demonstration uses zero tails. The last seven rows of each log can be used for other probes without affecting this test. This fixed schedule costs 14 purchases including commissioning and fits the early cap.

## A separating purchase for any specified pair of twins

The two commissioning logs leave only a single nonzero tick reached from reset. The structural laws always agree through that tick. For any **specified shared arithmetic** and shared sign, the function `distinguish` gives a separating log using at most three ticks after leading zeros. This applies to all draws allowed by the source. The broader compiler grammar permits repeated channels and other connections outside the proof.

The finite lemma renames the ordered trigger inputs of one buffer to 0, 1, 2. It checks both associations, all 16 ordered operator pairs and all 120 ordered distinct-channel payload syntaxes. The 117,649 legal rows certify strict positivity whenever the trigger fires in 174 of these 3,840 cases. Each of the remaining 3,666 has a row x with G(x) > 0 and P(x) < 0, even restricting every input to a nonzero integer. For each of those, test all 120 second payloads Q on the same negative-write rows. Only 40 of 439,920 ordered comparisons force Q(x) = 0 on every such row. Every exception pairs a maximum for P with subtraction for Q. Bit sets of row indices implement these finite intersections exactly.

* **Some negative write is possible.** Choose its row x so the other buffer either misses or has nonzero payload. If both buffers can write negatives, an exceptional ordering can always be reversed, since a subtraction cannot itself be the exceptional maximum. If only one can write negatives, the other's payload is strictly positive whenever it fires. Thus zero payload implies a miss. Submit x, x, 0. When both fire, repeating x keeps both payloads. The previous maximum is nonzero. Copy preserves it at zero by swapping. Guard replaces the value opposite a negative by zero, giving a maximum of zero. When only the negative write fires at reset, Copy has two identical negative values by the second tick. Either Guard differs already, or both Guard values are negative and the zero tick separates them.
* **Both payloads are strictly positive when triggered.** Choose a ternary row v making the first trigger positive. The lemma checks existence for all 32 trigger shapes. Submit 3v and v. Positive homogeneity scales all expressions exactly. If both triggers are positive, both old values are at least three while each trigger at v is at most three. Strict comparisons fail in Guard. Copy loads both lower values. If just one fires, Guard reloads that buffer at v and the other stays zero. Copy transfers the earlier high value into the missing buffer. Again the maxima differ.

The word can be chosen from two fixed candidate programs. Its construction does not recover unknown arithmetic or give one common separator for every candidate. The result rules out universal indistinguishability of equal-arithmetic twins. It does not imply that a given blind schedule actually asked a separating question.

## An unobservable difference for every possible history

Take two Copy programs with common trigger min(x₀, min(x₁,x₂)) on both buffers. The first payload is max(x₀,x₁). Use either min(x₀,x₁) or x₀ − x₁ as the second payload. Both buffers fire together. At a write the two relevant readings are positive, so the first payload dominates either alternative. At a miss the registers swap, preserving their maximum. By induction the visible trajectories agree under every sequence, every reset schedule and either shared output sign. Adaptive measurements cannot tell these programs apart.

The [receipt](capture_check.json) checks all 9,261 firing rows. The second payload differs on 8,232. A single input (1,3,2,0,0,0) creates states (3,1) and (3,−2), which are distinct even up to exchange. This defeats unique structural identification. Equivalent programs have identical predictive quality, so the example gives no positive lower bound on forecast error and no proof of a conventional performance ceiling.

## A delayed write with identical earlier replies

Use G₀ = max(x₀,max(x₁,x₂)), P₀ = x₀ − x₁, G₁ = min(x₃,min(x₄,x₅)) and P₁ = max(x₃,x₄). In each of two histories set the first row to (3,0,0,a,1,1) with a = 1 or 2. Append six all-zero rows. The first report is 3 and the state is (3,a). Guard holds it and Copy swaps at each zero. After six swaps both laws have the original order. Every report through tick seven is 3.

With final input (3,3,0,0,0,0), Guard overwrites the high register with zero and reveals a. Copy reports 3. With final input (0,0,0,1,1,1), Copy moves a into the first register and writes 1 into the second, revealing a. Guard reports 3. Each contrast changes only the fourth reading at the first tick. Both can share a four-log challenge after commissioning, six purchases in total. Any even number of intervening zeros gives the same distinction, so a bounded recent window cannot always determine the next reply on arbitrary streams.
