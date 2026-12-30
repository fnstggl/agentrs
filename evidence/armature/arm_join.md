# A conventional inverse from single-motor positions

`arm_join.recover(paid, limit=500000)` takes only ordered pairs of pulse
lists and measured XYZ traces. Every pulse list has six entries. Every
trace starts with rest and contains the six following positions. The
first six requests repeat motor 0 through motor 5, respectively. The
return value is a list of compatible `(links, translation)` pairs and
a counter dictionary. Links run root to tip. No task key or external
tool enters the inverse. The solver uses exact integer and rational
arithmetic.

## Eliminating the hidden offsets

Let \(d_i\) be link offsets, \(S_i=\sum_{j\ge i}d_j\) and \(P_i\)
the product of rotations strictly before joint \(i\). Subtracting
the measured rest position from the tip and summing by parts gives

\[
\Delta x = \sum_i P_i(R_i-I)S_i = \sum_i P_i(R_i-I)U_i .
\]

Here \(U_i\) is \(S_i\) with its component along the joint axis set to
zero. This shows why multiple physical chains can implement exactly
the same observable motion. The formula holds for every angle history,
including reversal play.

On a repeated positive motor command only two joints move. For an
earlier axis \(a\) and later axis \(b\), the first three displacements
must satisfy

\[
y_t=(R_a^t-I)U+R_a^t(R_b^t-I)V,\qquad t=1,2,3 .
\]

The fourth position is rest and the next two repeat the first two.
First-pulse rotation and unchanging direction make these constraints
independent of play. For 30 of the 36 signed axis pairs the nine
equations have four independent columns. The solver derives a left
inverse by exact row reduction, rejects fractional or unreachable
solutions and checks all equations. On opposite parallel axes the
second displacement is \(-2(U-V)\), so a known endpoint determines
the other. All three positions are still checked.

## Reconstructing a law

Regard motor names as edges and joints as vertices of a cycle. Every
legal cycle contains a determined edge. Otherwise every edge connects
equal unsigned axes, contradicting the physical adjacency rule. Start
with the lowest numbered determined edge, directed from its physically
earlier joint, and walk through all unused edges matching signed axes
and moments. Leave opposite-axis differences symbolic until reached.
Require the cycle to close, then enumerate the compatible physical
orders. This handles a singular edge preceding the anchor in motor
numbering.

The only unknown part of each tail sum is its axial coordinate.
Adjacent unsigned axes are distinct. Hence its neighboring values
on that coordinate are known, restricting it to the intersection of
intervals of radius four. A tip-to-root dynamic program keeps one
feasible suffix for each attainable tail vector. Require nonzero
offsets, the per-component bound and a rest translation in −10 through
10. Retaining one suffix is sufficient because earlier feasibility
depends only on that vector, and future predictions depend only on
perpendicular moments and measured rest.

Mixed positive commands screen physical orders before trying the 21
legal play masks. A reversal costs the first driven pulse in the new
direction. A direction change by either motor on a joint is a reversal.
All remaining traces are screened exactly. The static shortcut is valid
when every solo displacement vanishes. A determined edge then has two
zero moments. This propagates around the cycle and proves constant
output for all motions. A single feasible constant representative is
returned if it agrees with the other observations.

## Limits and local checks

The default deterministic budget counts pair hypotheses, attempted
joins, precedence-compatible orders, trial axial and offset values,
play masks and simulated pulses. These are mixed work units. They
exclude input checking, cached matrix and order setup and other
interpreter overhead. Additional counters distinguish individual
pruning reasons. Storage stops at 4,096 accepted candidates. An
interrupted search reports `capped=1, complete=0`. Its partial set
cannot prove absence or uniqueness. The solver has no wall timeout
and reports `timeout=0`. Empty support can also reflect controls
outside the stated grammar.

The local fixtures use independent random strings and a separate
forward matrix multiplication implementation. They are solver tests,
without any campaign data. Repeated positive pulses and two mixed
positive permutations precede eight random signed requests, then
sixteen more. Each test also supplies four fresh 24-pulse traces.
At 16 and 32 all 256 fixtures retained the generating projected
signature. In 254 the signature was unique. In 69 and 156 four
alternatives differ only in the last axis, whose perpendicular tail
sum is zero. Its term vanishes and no later term uses its rotation,
so all four are behaviorally identical. The first returned model
matched all fresh fixture traces at both budgets. Peak recorded work
was 5,055, with no caps reached. This does not imply unique physical
identification or an independently verified study outcome.

Run from the directory containing these files. The inverse needs only
Python. The independent checks also use NumPy and took about 14 CPU
seconds locally.

```sh
set -o pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python arm_fixtures.py | cmp - arm_fixtures.json
python -m unittest -v test_arm_join
```
