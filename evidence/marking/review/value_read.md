# Independent check of practice purchases and edit labels

All 88 blocks matched the saved digests, summaries and local array bytes.
The check reproduced 8,800 distinct schedules, 11,134,748 compatible parents,
160,306 selected parents and 480,918 edit choices. The first ten blocks in
each of eight histories are training. The eleventh is validation. There were
no exact repeats among the 160,306 vectors of 80 feature counts.

| Quantity | Training | Validation |
|---|---:|---:|
| Installations | 8,000 | 800 |
| Paid orders | 256,000 | 25,600 |
| Actions | 6,656,000 | 665,600 |
| Selected parents | 145,513 | 14,793 |
| Installations below 24 eligible parents | 3,054 | 294 |
| Edits with tied minimum prefix loss | 277,281 | 28,158 |
| Parents with equal later losses across all three sites | 898 | 96 |
| Parents with one uniquely best site on later orders | 133,159 | 13,556 |

Each block quotes the price for **one installation**. Multiply by 100 per
block. An installation buys all 32 orders once. Its first half supports all
candidate fits and its second half supplies measured targets. That sharing
gives 138,985,302 scored prefix alternatives including no change for each
position, without extra orders. The generation and labeling receipts sum
to 1.97 and 59.77 CPU seconds. They cover the recorded computation regions.
The check cannot authenticate the clocks or account for outside setup and
storage. Its own replay with raw arrays took about 11 CPU seconds.

## Reconstruction

The reader imports no simulator or production editor. It draws words and
processors from the stated seeds. The latch starts off, reports its old
value gated by the output predicate, then sets on a qualifying start,
otherwise clears on cancellation. It retains its previous value in all other
cases. A simultaneous start wins. Restricting the output or start, or
adding a clear, can only remove marks. By induction the edited state is
bounded by its parent state at every tick. Therefore the actual unedited
parent covers every positive and the parent space cannot be empty here.

The C++ reader uses one bit per order and iterates along time. It tests
all 11,880 ordered four-flag spans and compatible gates, stably buckets
parents by error, keeps the first twelve and replicates the random draw
from the remaining sorted list. The fitting function receives only the
first half. It reconstructs all features, scores every factor and keeps
the first minimum. A separate function receives the frozen choices and
the remaining orders. The data check compares coverage, parent indices,
feature bytes, selected factor, fitting and baseline errors and all later
losses. Fixtures reverse display, replace later inputs and replies, test a
fully tied blank case, detect byte edits and independently search for
all starts on a short example. Four tests passed in optimized and
undefined-behavior sanitizer builds.

## Sensitivity

The strict first-minimum rule matters. In a separate diagnostic, using
the last tied minimum on the same evidence would change later losses
on 19,834 of 44,379 validation edits. It would help 11,066 and hurt
8,768, with 6,895 fewer wrong bits in aggregate. These alternatives never
replace the recorded choices.

Once all three positions have actually been fitted, taking the position
with lowest early error gives 93.66% later bit accuracy on validation,
against 94.37% for a hindsight choice among the three. This 0.72 percentage
point gap is weighted by selected parent and conditional on those three
fits. It is not a limit on a different search, an installation-weighted
comparison or a measure of deployed two-register accuracy. The review
does not check optimizer updates or deployment.

## Commands

From the evidence directory, with NumPy and C++17 available, run

    mkdir -p work/.cache/marking
    g++ -std=c++17 -O3 -fPIC -shared marking/review/value_path.cpp -o work/.cache/marking/value_path.so
    python -B -m unittest marking.review.test_value_read
    python -B -m marking.review.value_read

The final command needs only the published practice and values receipts.
The original review also passed --cache work/.cache/marking to compare the
176 local NPZ payloads and their exact record headers. That option requires
the original timing fields. Omitting it sets raw_compared to false and
preserves all other results. In the JSON, each history has a training row
followed by validation in the stated column order.
