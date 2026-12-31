# Reconstructing the complete insertion sweep

The independent sweep matched all 24,870 sites on 8,290 parents, including
the first exact insertion and the multiplicity at every site. It checked
302,618,160 factor substitutions plus the option of leaving a parent
unchanged. An exact current flag stops the search before enumeration.
The scan found 20,881 exact substitutions across the two schedules and
two locks. Multiple assignments or sites can compute the same function.

## Where the misses occur

The table gives correct displayed bits out of 49,152 for the two dynamic
laws together. The 32 rows are fresh inductions. Each method used the
same orders within each row. A gain or harm compares the same learned
ranking with and without the limit of 24 sites, on each installation.

| Orders | Limited learned | Full learned | Full first | Family first | Gains | Harms |
|---|---:|---:|---:|---:|---:|---:|
| Uniform 16 | 42,166 | 43,550 | 42,891 | 44,312 | 7 | 4 |
| Uniform 32 | 46,493 | 47,824 | 47,692 | 48,281 | 4 | 0 |
| Entropy 16 | 44,998 | 48,143 | 48,224 | 49,056 | 10 | 0 |
| Entropy 32 | 48,571 | 49,152 | 49,152 | 49,152 | 2 | 0 |

At Entropy 16, lifting the limit recovered 3,145 of the 4,058 missing
bits relative to Family first. All ten changes improved prediction.
There were 72 paid-perfect insertions, of which only 25 were spellings
in the original family. At 32 the corresponding counts were 25 and 24.
Both complete search orders reached the ceiling there, including the
untrained order. On Uniform 16 the complete search admitted 20,427
spellings against 1,557 in the family. Fitting all paid marks can
worsen extrapolation. The remaining differences include ordering and
the grammar prior. The measurements do not isolate those effects.

## Scope and reproduction

The scanner uses the independent one-register reader in value_path.cpp.
One bit represents one order. It propagates state in time, splitting 32
orders into two groups of 16. It recomputes parent eligibility, the 80
features, all exact matches, and the entire vector of factor errors at
every previously offered site. It checked 16,263 earlier offers with
multiplicity across policies and verified their ties, losses, hashes and
retained decisions. For each live prediction it loaded the corresponding
1,000-installation weight file, checked its digest, recomputed all scores
using PyTorch matrix operations and verified the saved score digest and
24-site prefix. Other earlier nomination orders are taken as recorded.

Filtering the exact hits to memory insertions at read or set with nine
distinct flags regenerates the narrower Concurrent or Sequence prior.
At read, the parent span precedes the inserted span in the encoding, so
the reverse spelling also occurs. At set, the inserted span precedes the
parent. The 1,672 resulting ordered assignments reproduced every dynamic
family support count and seal. No future marks enter that filter.

The reader restores compact D01 nodes, hashes canonical bytes and uses
the separate mark_math interpreter on all paid and fresh words. It also
evaluates selected codes by an explicit state recurrence. It checks
all 480 full-search grades, including fresh polarity on the frozen
program, plus the earlier live and family-first grades. It checks
observations and prices against the tapes, accepting the purchased
order choices. No full-search deadline was missed. Maximum recorded
fit CPU was 2.4591 seconds and peak was 338,836 KiB. Costs are summed
from stored components with the full sweep charged to each alternative.
This cannot authenticate timing or reconstruct model training. The
reader took about 13 CPU seconds separately. Three fixtures test direct
substitution errors, ordered ties and the static shortcut.

From the evidence directory with NumPy, PyTorch and C++17, use the
eight saved or regenerated live weight files from marking.learn and run

    mkdir -p work/.cache/marking
    g++ -std=c++17 -O3 -fPIC -shared marking/review/whole_path.cpp -o work/.cache/marking/whole_path.so
    python -B -m unittest marking.review.test_whole_read
    python -B -m marking.review.whole_read

The JSON summary groups by schedule, law and lock. Its records field
commits to the complete ordered case receipts. Here perfect refers
to all measured fresh bits. It is not a proof of equality on every word.
