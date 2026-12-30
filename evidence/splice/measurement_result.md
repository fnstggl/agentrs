# A contradiction can force a missing register

**Retire this stress set for superiority.** The conventional scalar
learner followed by a choice of compiler covers all 39 attainable
cases. Keep it. A sparse correction can cost fewer observations on
these examples but also miss a distinction. This is a method test on
known engineering fixtures. It supplies no evidence of learned proposal
improvement, frozen 16/32 durability or a D09 pass.

[Plan](measurement.md) · [Scalar learner](../lab/refutation.py) ·
[Forward competitor and tuning](forward.md) · [Measurements](paid.json) ·
[Independent replay](review/sparse_check.md)

## An edit justified by measured consequences

On a wrong bit, trace just the signed copy or literal that generated
it. The true reading at the start of the trace and the model's final
value disagree. A paid midpoint chooses a shorter interval with unequal
endpoints. They need no monotone ordering. At adjacent points there
is one falsified equation, identifying a history, a terminal and the
continuation that needs a distinct representation.

The old evidence included each test from reset at **every** terminal.
Refuting a proposed literal demonstrates history dependence. It cannot
match an existing nonconstant test, even with a sign change, because
those tests already changed on previous samples. Refuting a copy
separates it from its only possible partner. It already had evidence
against a literal. Preserving all previous witnesses and tests therefore
forces at least one new nonconstant register per successful correction.
The implementation checks this after every rebuild. The sparse run made
296 successful repairs across all cases. This does not ensure that
every needed repair will be observed.

## Outcomes

All positive lengths, exact across **every** terminal of a case. Each
column counts cases, including all stops. Calls include failed attempts
up to the cap. Each fresh scalar reply costs one reset and its input
events. Tree learning uses additional generic repeated-event challenges
developed on a different probe seed with these exposed mechanisms.

| Method | Addressed /14 | Broadcast /9 | Reverse /7 | Generic /16 | Exact /46 | Returned wrong | Calls | Events |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sparse discriminator |13|3|5|7|28|1|52505|1353284|
| All terminals at the discriminator |12|3|5|7|27|2|74922|2583069|
| Every prefix of the mistake |11|3|5|8|27|2|130752|3503346|
| Fixed 8 |5|3|3|6|17|14|93192|2744005|
| Fixed 32 |13|3|5|6|27|2|453292|16863700|
| Fixed 96 |8|3|5|7|23|1|1068372|35669067|
| Scalar trees, predictive |13|3|5|8|29|0|202318|3845055|
| Scalar trees, flat |3|3|7|16|29|0|202322|3845069|
| Vector trees, predictive |9|3|5|8|25|0|752698|13943276|
| Vector trees, flat |3|3|7|16|29|0|752698|13943276|
| Scalar trees with fallback, retrospective |13|3|7|16|39|0|202322|3845069|

The last row follows a rule chosen after inspection. Try the predictive
compiler on the inferred trees, then use the flat compiler if the first
refuses for capacity. Neither decision uses the score or real mechanism.
Composition buys no additional labels until a graph exists. The two
recorded executions use the same deterministic tree induction, so the
row counts induction once. Both trials' costs are included in the run
timing. No claim of superior efficiency. Six broadcast sizes and addressed
16 each require over 16 signed parameters. A different head would change
this limit. Each compiler alone can realize 29 cases, with 19 in common.

On the 28 cases solved by both sparse and scalar predictive trees,
the sparse rule bought 42,000 replies and 1,156,272 events. The trees
bought 117,599 and 2,162,965. This comparison excludes the sparse
miss and is conditional on success. Increased purchases can also
change which questions are asked. For example, full-vector refinement
missed addressed 12. Buying every prefix missed 12 and 13.

## Miss on generic 10

Three repairs used 470 calls and 13,047 events. All purchased replies
fit. The shortest incorrect word on terminal index 2 is 202. The
prediction is zero and the true answer one. No terminal was queried
on 202. Five registers were selected and seven suffice. Keeping all
prefixes or using conventional scalar induction solved this case with
774 or 931 calls. The independent reader also constructs a responder
accepting only 00 that escapes every sparse check. This is a failure
to expose an alias even when the hypothesis class is adequate.

[The judge](wordproof.py) explores predecessors of the last output.
A triple specifies the signed source expression, the required source
state at the prefix and the bit to compare. Reaching reset with a
mismatch yields a shortest witness, which is replayed on the actual
reloaded D01 program. Exhaustion proves equivalence. Symbolic instruction
checks link each update to the interpreter. Flat graphs use forward
state pairs. Fitting has no access to the proof or counterexamples.

## Reproduction

From the evidence directory run

```sh
python -m unittest splice.test_paid splice.test_forward splice.review.test_sparse_check
d=$(mktemp -d)
python -m splice.paid "$d" --stop 17
python -m splice.paid "$d" | cmp - splice/paid.json
python -m splice.paid_result
python -m splice.review.sparse_check | cmp - splice/review/sparse_check.json
```

The interrupted run and separate uninterrupted replay gave identical
measurements on all 506 units including the 46 capacity calculations.
Their summed CPU times in acquisition, compilation and adjudication
were 54.94 and 54.03 seconds, elapsed 55.26 and 54.28, maximum reported
RSS 52,920 and 52,088 KiB. The timings include actual executions of both
tree compilations and exclude startup, checkpoint I/O, synthetic
generation outside the unit, design and separate audits. Cost counters
count memoized queries separately from new observations. No training.
No deduction about larger tasks or independent sampling.
