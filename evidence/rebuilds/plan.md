# Which experiment improves an incremental build forecast?

D09 local simulator only. The [fare study](../fares/decision.md)
showed a defect in credit assignment. Choosing a question that
helps on the same pair need not improve a later deployment. A
whole cold estimate can rescue a decision by ignoring the packet.
Also a fresh sign alone can do little with the extra 16 bills.

Here both the job graph and its local costs matter. A local edge
can change how an edit propagates through generated files, and a
new fit can change six measured job times without changing edges.
Use a simulated incremental builder, without real files or commands.
Test the value of asking a question **after running the actual
estimator and fresh fit** against predicting a local response.

## Interface and rules

An order resets all files clean. Submit 14 tokens in 0..18 with
no intermediate reports. A token 0..11 edits that source. Token
12+j requests job j, for j=0..5. Token 18 waits. Each job has
two distinct direct sources and optionally one generated input
from an earlier job. No automatic traversal. A request executes
only if the job is dirty. Execution adds that job's time to the
total, clears its dirty flag, and may notify each child. A source
edit sends a notification to each of its direct readers.

* Keep uses sources [2j,2j+1] for each job and no generated
  inputs. Reverse has the same program with opposite sign.
* Swap exchanges one direct source between two jobs. No parents.
* Stamp draws a source pair independently for each job. Each
  j>0 also reads the output of one parent in 0..j−1. Job zero
  has no parent. Each notification dirties its recipient. Every
  execution notifies all children even when a source changed twice.
* Cancel uses the same graph. Every notification still makes
  the recipient dirty. An execution notifies children only on an
  odd number of received notifications since its previous execution
  or reset. It still incurs the job cost on an even count. Thus
  a clean request never charges or propagates. This models a rule
  that triggers downstream work only when an output bit changes.

Return one integer. Each job has a constant duration in 1..3 and
each device has a fixed sign. Add jitter of −1,0,+1 to total
time with probabilities 1/16,14/16,1/16 respectively, floor at
zero, then apply the sign. Only this noisy signed total is public.
First order [18]*14, second [0,...,11,12,18]. All later words
arbitrary. Charge one reset, 14 tokens and one reading, 16 moves
per order. Freeze at 16 orders, refit at 32. All observation
strategies must forecast before each purchase. No learner access
to generator keys, installation worlds, costs, job executions,
noise draws or held-out orders.

Use numpy.random.default_rng(g) for g=1286400..1286407.
Draw integers(1,4,size=6) then sign 1−2*integers(2).
Keep and Reverse instead use +1 and −1. Draw two jobs via
choice(6,2,replace=False) then two source positions via
integers(2,size=2) for Swap. Next draw six independent
choice(12,2,replace=False), sorting each pair. Draw parents
[-1] plus [integers(j) for j in range(1,6)]. Match the
jitter across strategies and laws via default_rng([64900,g])
and integers(16,size=32), 0 means −1 and 15 means +1.
Reserve +1000 and +2000 for recipient and late diagnostics.

## Program, cost and score

A public spec [mode,direct,parent] contains Python lists and
integers. Mode 0 is the unchanged program, 1 any one legal Swap,
2 Stamp and 3 Cancel. Direct is six sorted pairs. Parent has six
entries, −1 if absent. Export one D01 graph. At each tick output
the six cumulative execution counts packed into one integer
with job j in bits 4j..4j+3. At most 28 tokens, so every paid
job count fits in four bits. Only the last output reaches a
capacity-limited readout. From zero fit the sign and six times
in 1..3 minimizing sum of absolute errors capped at eight
on paid totals, ties positive first then lexicographic times.
Refit only that readout at 32. Also run independent rebuilds
using all 32. Supply all admissible methods the same hardware,
clock rules and public history. Five CPU seconds to acquire all
32 orders and separately five for each fit including generation,
selection, compilation and readout, 512 MiB peak, one thread.
A miss gives zero. Keep deterministic audits and genuine
competition separately. Privileged answers only in diagnosis.

Score 1 minus mean absolute difference from clean signed total
capped at eight and divided by eight. Target .90. Useful gain
over no growth 1/32, a quarter time unit saved per order.
Harm limit .02. Use default_rng([64901,g]), for lengths 22 and
28 in sequence draw integers(12,size=(256,length)), then
integers(6,size=(256,length)) for the jobs, then random of that
shape. Emit an edit when random < .45, otherwise a request.
At length 28 replace positions 7..12 (zero based) by requests
12..17 in that order and repeat this at 22..27. Hold out all
512 orders per group. Keep uniform and sweep results, exact
totals, eligibility, paid data and intermediates. Eight paired
groups, simultaneous two-sided 95% bounded intervals for up to
50,000 comparisons. No confirmation or promotion on this pilot.

## Independent challenge

Use buyer(ask) returning a dict x,y,events,work. Each event
commits zero-based n, forecast, and before as the lowercase
SHA256 of compact sorted-key JSON [x,y,word] before the
call. ask(word) returns a Python signed integer. solve(x,y)
returns a public spec and JSON-compatible work. Refit and
compile through one common runner. Use only the paid prefix.
Test fixed and adaptive investigations, exact small problems,
strong pooled inference, an independent solver, random generation,
the fixed library, no growth and replay. If a conventional method
saturates, report it. Keep missed and ambiguous cases. Verify
a paid distinction, the initial collision, the actual reference
and costs before any new learning.
