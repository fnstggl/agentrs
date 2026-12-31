# Camera arithmetic and independent release checks

Use the evidence root and project NumPy.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest gimbal.review.test_read
python -B -m gimbal.review.read_tape | cmp - gimbal/review/read_tape.json
```

## Scope

This reader uses the plan, public records, five disjoint example
artifacts and fixed schedule definitions in buy.py. It has its own
physical simulator, calibration, D01 interpreter and grading routine.
Only the campaign groups 1101400 through 1101407 are used for the main
readback. Unit fixtures use unrelated numbers. The reader makes no new
purchases.

Each orientation is a signed triple of column axes. Composition is
signed indexing. A second implementation builds Cartesian matrices by
cross products and executes literal matrix multiplication. Tests compare
every product, orientation order and all three sensors along each axis.
For Clutch, motion uses the old latch. The key flips the latch after
the motion. A hold preserves both fields. D01 reads and writes use a
single cell for orientation plus a second cell only in Clutch. The
interpreter checks types, range, simultaneous delayed updates, charges
and output. It tests every key and sensor against every orientation and
admissible latch for each distinct graph, including unreachable states.
That gives 2,808 checks for one-cell programs and 5,616 for Clutch.
The canonical graph reconstruction uses the node pattern of disjoint
fixtures with newly derived catalog, action and sensor tables.

Across Plain, Cover and Step all 120 tapes pass. For every tape the
reader reconstructs fixed order and forecast sequences, the 32 seals on
paid prefixes and next orders, paired noise, public responses, costs,
and the reference graph. The checks cover 30,720 real readings and
69,120 moves. The two openings agree exactly on Bind, Frame and Clutch.
The timing checks use the CPU and memory values in the records. They
cannot attest to historical resource use or process isolation.

## Equivalence and witnesses

Allow arbitrary sensor positions. One command determines every rotation
matrix by reading its entries on separate resets. If replacement and
composition give the same behavior, repeating each key shows that every
matrix satisfies A squared equals A. Invertibility forces every key to be
identity. For composition rules, treat any unused switch as zero.

Call a matrix central if it commutes with every key in this device.
A central key's side flag has no effect on any history. With pairwise
commuting keys the switch flags are inert too. Otherwise take any
noncommuting pair A and B. The second motion on the word AB determines
the side bit of B XOR the switch bit of A, because AB and BA differ.
The orientation there, either AB or BA, still fails to commute with B.
The third motion on ABB therefore identifies that same XOR with an extra
switch bit of B. This determines the switch of B. Reverse A and B to
recover the other switch and both side bits. This works for every
noncentral key. For any central key Z the word AZB reveals its switch
since AZ still fails to commute with B and Z commutes with both.
The argument also covers Z equal to identity.

Consequently three commands suffice to distinguish any pair of
inequivalent clean programs with a suitable sequence and final sensor.
A hold can be dropped since it preserves orientation and latch. The
reader checks the analytical criterion against all non-hold words up
to length three. Before the last command its sensor choices can be
fixed because they have no effect on the state. A separator can be
extended to eight commands with holds. This is a pairwise observability
result with clean sensors. It gives no guarantee that a finite noisy
schedule identifies the entire device.

For example let keys 1, 2 and 3 have indices 1, 8 and 0, make all
others identity, and set every flag to zero. Give just key 3 a switch
in the second device. The two programs agree through every two-command
test. On [9, 27, 19] the third reading differs. The unit tests check
this witness, mutations to bytes, price, observations and grades,
calibration at zero variance, and the flag posterior calculations.
