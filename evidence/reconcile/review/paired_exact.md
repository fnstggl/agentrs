# Exact fresh-input accuracy of paired locks

[Reader](paired_exact.py) and [results](paired_exact.json) from the development
[intervention](../intervention.md). Run after generating the base and edit files.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m reconcile.review.paired_exact reconcile/.cache | cmp - reconcile/review/paired_exact.json
python -B -m unittest reconcile.review.test_paired_exact
```

Recover the D01 bytes with the shared compiler and verify their commitments.
Resolve the clock and latches over 18 symbolic inputs. Trace the final threshold
and break its additive score into connected components by shared source channels,
using true coordinates only for assessment. Read the actual integer tables,
including rounding. No floating likelihood reconstruction enters the score.
Each channel supplies a first and second source level and a report B, with a
dummy independent second source in direct. Enumerate all 64^k configurations of
each k-channel component. For a reported level b with unconditional numerator
n_b over 16, the unrelated joint mass of this channel configuration is n_b/256,
the linked mass (n_b + 24 I)/640, with I testing true instrument agreement.
Relative to true wiring, channels are independent under either event status.
Component histograms therefore convolve within each status. Mix equally at the
end. Integer bin sums use binary64 only up to 640^4 < 2^53 and unbounded integers
after that. Coded orientation cancels against the two certified fixture labels.

The cap of four channels would leave an explicit null. All 1,120 edit locks
and 320 comparison graphs completed with at most two channels per component.
The receipt indexes exact numerators with a shared denominator. It includes
all no-edit locks. Each 16 lock also applies at 32 with the same fitted code.
Frozen grade records agree. Means below use all 16 groups within each class.

| Arm | Range 16 | Range 32 | Peak 16 | Peak 32 |
| --- | ---: | ---: | ---: | ---: |
| Privileged | .920401 | .920401 | .907737 | .907737 |
| Point EM | .916555 | .916555 | .902634 | .905186 |
| Fixed likelihood | .918310 | .919073 | .906336 | .906786 |
| Initial | .918480 | .919281 | .906304 | .906732 |
| After 100 | .918480 | .919281 | .906284 | .906766 |
| After 1,000 | .918903 | .919423 | .906136 | .906718 |
| Single | .919029 | .919170 | .905939 | .906882 |
| Shuffled | .559976 | .565540 | .669325 | .664775 |
| Live | .918183 | .918295 | .905950 | .906835 |

Live recovers some loss of the point fit. Its only mean advantage over fixed,
0.004884 percentage points on peak at 32, comes from one win, 13 ties and two
losses. Group 1 shrinks an unnecessary edit on an already correct assignment
from 15/32 to 5/32. Live loses to fixed on the one incorrect peak assignment
at 32. On direct, live and fixed attain the same privileged value. In both
installed orientations live loses 0.003131 points at 16 on account of the
same group 0 edit and ties at 32. The two orientations share the same events.

This calculation conditions on these fitted graphs and the generator. It
does not audit training or imply a population result over other training draws.
I also wrote the earlier likelihood limits and preflight reader. The tests
check the symbolic result against D01 steps, the earlier independent point
formula, a three-channel join, a capped case and a changed graph commitment.
