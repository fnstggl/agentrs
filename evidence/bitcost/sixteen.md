# Why 16 cannot guarantee the exact Delta function

The certificate bounds exact identification under arbitrary adaptive purchases. It gives no bound of 104 on average hits, and does not assume a particular representation. It concerns Delta alone. Compile with a C++17 compiler supporting signed 128-bit integers and 32-bit unsigned int, without fast math. For example, in the directory containing the source, run

```
g++ -O3 -std=c++17 sixteen.cpp -o /tmp/bitcost-sixteen
/tmp/bitcost-sixteen
```

See [the recorded checks](sixteen.json). A run takes several CPU seconds. The argument grants the mode, display parameters and clean responses. One can simulate noise when given this much information. The first two mandatory probes reveal nothing about the partition. There are N = 36!/(6!)⁷ = 3,708,580,189,773,818,399,040 balanced unlabeled partitions. Every two differ in whether some channel pair shares a context. The word putting 6 on the first and 4 on the second yields 12 versus 14 bits. This distinction can be extended to length 18 by repeating the last token, which adds one bit per record in both worlds.

## Fan-out

On any given word of length n, subtract n and divide by two. The resulting integer is the sum of bit lengths of absolute successive differences within each context. Each contribution lies in 0..4. Any nonempty shorter probe can be padded to ten by repeating its last record, preserving this transformed answer. The empty probe has no choices.

First relax all predecessor constraints, permitting each record to follow any earlier value or zero. Search the 16-way tree of possible values. Keep possible partial sums as bits and prune when the range, inclusive, plus four per remaining position cannot reach 35. Just 294,938 complete value words still have 35 or more relaxed answers. On each, run a second dynamic program whose state is the set of latest positions in up to six used contexts. Each new record either starts another context or replaces one latest position. This permits arbitrary assignments of the ten positions, relaxing channel equality and class capacity. None gives more than 35 answers. Conversely ten distinct channels with values [8,0,8,8,8,9,1,0,9,1] have exactly 35 attainable answers even with balance enforced.

## The first optional reply

For exact success, no reply to that first choice could have prior probability over 35¹³/N, about .03189164. The remaining 13 choices have only that many leaves available per branch. We show every such probe has an atom over ρ = .0319 under a uniform partition.

Enumerate all 115,975 canonical repetition patterns of ten channels, assigning successive fresh names in order. For q distinct names draw contexts without replacement from six copies of each of six labels. The checker accumulates exact integer multiplicities, multiplying by the available label count for a new class and by the remaining slots for its assigned class. Multiplicities sum to (36) falling q. If q≤5, even the all-distinct event exceeds ρ.

For q≥6 form the covariance matrix S of the indicators of possible most recent predecessor positions, including a null predecessor. Drop the first deterministic term. A transformed answer has variance xᵀSx with coefficients x in [−2,2], since two can be subtracted from each contribution. Seek a nonnegative diagonal D and real matrix L such that S is close to D−LLᵀ. Then

```
variance ≤ 4 (trace(D) + sum over i,j of |S[i,j] − D[i,j] + (LLᵀ)[i,j]|).
```

Floating point coordinate descent proposes D and L only. The checker rounds D to trillionths and L to millionths. It evaluates the displayed upper bound in integers, truncating exact covariances toward zero at 1e−8 and adding 1e−8 per entry. It accepts at most 81.7. To see why this suffices, add an independent uniform [−.5,.5] to the integer answer. This raises variance by 1/12. A density bounded by ρ must have variance at least 1/(12ρ²), by filling the interval nearest its mean first. Thus such a small variance forces an atom above ρ.

## Exceptional six-channel words

The variance test leaves 98 patterns, all with six distinct names. Consider the all-distinct partition A, any one specified pair merger B and any two specified disjoint pair mergers C. Their respective probabilities are about .0239533, .0199611 and .00831711. An answer shared by A and B, by two distinct B, or by A and C always has mass over ρ.

If the last channel is a singleton, A and its five possible single mergers with that channel give at most five answers since only the last contribution changes. This covers 45 patterns. On the other 53, enumerate values by whole channel, shortest lists first. For each assigned pair, compute its merger shift relative to A from the interleaved and separate costs. Reject a zero shift, a duplicated shift, or opposite shifts on disjoint pairs. The last exclusion works because disjoint shifts add. These constraints only involve already assigned channels. After 48,268,880 partial assignments no extension escapes. This completes the obstruction.

Together with [the constructive probes](triples.md), the worst-case clean exact Delta budget lies between 17 and 28 inclusive. No claim of optimality inside that interval is needed.
