# Causal log partitions

The [source](source.py) simulates the [log problem](plan.md) in a fresh in-memory SQLite database. All reports are synthetic. The acquisition port receives a complete eight-tick partition at once and returns one signed integer per tick. A new purchase starts with empty history.

## Draw order

For group g use a dedicated Python Random(8261710 + g). Each call to systems starts the stream afresh.

1. Append one draw from randrange(6) to the ordered leaf list 0 through 5. Shuffle all seven occurrences using the same stream.
2. Until one tree remains, draw the first index of a pair by randrange(current length − 1), then choose a binary operator uniformly from add, sub, min, max in that order. Replace the adjacent pair in place, preserving its left and right order.
3. List all 13 binary-tree nodes in preorder, including the root and all seven leaf occurrences. Enumerate unordered pairs as combinations of this list in order. Put a pair in the path list if the first node is a strict ancestor of the second. Put every other pair in the branch list. Use choice once on the branch list, then once on the path list. Every allowed pair within its class has equal probability.
4. Use two independent calls to choice on the ordered tuple lag, delta, sum3, min3, max3. Use the same two results on both trees, in preorder of the two selected locations. Wrap the corresponding original subtrees. Repeated operators and unobservable changes are retained.
5. Draw the shared sign as 1 − 2 × randrange(2), then the rerouted channel by randrange(1, 6). The keep and invert controls always use channel 0 with signs +1 and −1. Reroute, branch and path share the drawn sign.

For goals use an independent Python Random(8361710 + g), drawing randrange(−3, 4) in partition, tick, channel order. There are 128 partitions of 13 ticks with six readings per tick. The same inputs apply across all five mechanisms.

## Measurement and SQL

The acquisition port requires eight all-zero rows first. The second request has one row of six threes followed by seven all-zero rows. Further requests may repeat earlier inputs. Each of the 32 allowed purchases costs 48 cell settings, eight replies, 16 packed tokens and one reset. Malformed requests are rejected before charging a purchase. The evaluation helper labels accepts a nonempty list of equal-length partitions of 1–13 ticks each. The host validates integer readings in −3 through 3 and a sign of +1 or −1.

Rows are bound as SQLite parameters and identified by the pair of partition number and tick. Operator names select only fixed SQL expressions. A window emits a new common table expression after its child has been computed. Each stage passes through earlier columns, so independent branches and nested windows can use the same ordered rows. Each window partitions by the log number and orders by tick. Lag and delta use zero as the default previous value. Sum, minimum and maximum use the current row and up to two earlier rows, with no padding. The outer projection applies the sign once and orders the answers by partition and tick. No intermediate values are included in replies.

## Checks

The [tests](test_source.py) compare SQLite to a separate list evaluator. They cover all ordered pairs of window operators on both path and branch shapes with every binary operator, mixed signs and partition resets. Additional tests exercise repeated leaves, paired placement, generated groups outside the pilot, fixed openings, the purchase cap and invalid inputs. Run from the evidence directory with `python -B -m unittest rollup.test_source`.
