# Independent terminal selection and retained-program ceiling

Use the evidence root and the project Python environment. Regenerate the
public training and survival snapshots first if they are absent, or set
`--states` on the terminal reader to a directory holding both regenerated
trees. Missing snapshots fail the ranking check.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
build=$(mktemp -d)
export AFTERGLOW_PROOF="$build/proof.so"
c++ -std=c++17 -O3 -fPIC -shared afterglow/review/walk_proof.cpp -o "$AFTERGLOW_PROOF"
python -B -m unittest afterglow.review.test_read_terminal
python -B -m afterglow.review.read_terminal --banks "$build" | cmp - afterglow/review/read_terminal.json
python -B -m afterglow.review.read_deploy last plain cover single active rival | cmp - afterglow/review/read_last.json
python -B -m afterglow.review.read_last_reach --banks "$build" --output "$build/scores.json.gz" | cmp - afterglow/review/read_last_summary.json
gzip -cd "$build/scores.json.gz" | cmp - <(gzip -cd afterglow/review/read_last_reach.json.gz)
```

The last comparison uses Bash process substitution. The reader checks
uncompressed bank and record digests. Gzip container details can differ
by environment. None of the scripts buy observations.

## Independent reconstruction

I took the two sets of saved sufficient statistics as inputs. The earlier
edit reader reconstructs the move preferences and parameter hashes. The
separate walk reviewer's C++ kernel replays proposals and losses including
the exact action and acceptance stream. For every path I independently
applied accepted moves from the original graph, checked the recorded
minimum visit, and retained states at 200-step intervals. This includes
the state after the 1,600th move. I checked the exact commitment for
every walk, parent, winning graph and ordered bank. Then I recomputed
the deduplication mask, paid features and signed constrained scores,
the forecasts on four synthetic orders, and three predictive risks.
Independent least-squares residuals supplied a second check of the
energy formula. I rebuilt all four ridge models, checked their parameter
hashes against the published training receipts and replayed every rank.
Only the paid observations and prespecified contexts enter the choice.

Across all five buyers the two paths per prefix give 320 dynamic banks
and 480 literal or Route bypasses. Each dynamic bank presents 109 slots,
with twelve best-visit slots first, 96 intermediate states next and the
original parent at slot 108. The lowest paid-cost path exchanges its best
slot with slot zero. Duplicate suppression retains each first occurrence.
The parent is a duplicate on every dynamic bank. Stable can explicitly
select the last slot on a numerical tie with slot zero. This exception
prevents an earlier occurrence from changing the chosen parent.

The reconstruction covers 6,144,000 walk steps and 62,118,274 logged
order evaluations before terminal rescoring. There are 18,936 distinct
dynamic programs summed within banks. Across both move priors, the learned
terminal decision selects a different slot from zero 189 times, including
187 intermediate slots. Eight groups and five paired schedules do not
give 40 independent experimental groups.

## What the retained states could deliver

The separate judge reads the verified banks only after ranking. It
deduplicates in slot order and gives every distinct candidate its own
ordinary least-squares fit on all paid replies at the grading deadline.
The two goal sets have 1,792 predictions together. The judge computes
each Q from the resulting clipped triangular scores against the
noiseless goals. Every deployed choice must match the delivered raw
features, head and grade. A second deployment pass checks the canonical
bytes and graph operations, measured costs, deadline eligibility,
identity and preservation of the 16-order graph at 32.

Each dynamic row below averages 80 instances across five schedules, two
mechanisms and eight groups. The minimum column uses the first slot,
which minimizes the constrained paid loss. The final column counts
cases where an exact match to the generator's structure is in the bank.
A perfect match of the uncalibrated goal features gives the same counts.

| Move prior | Fit → grade | Learned Q | Minimum Q | Stable Q | Best retained Q | Structure |
|---|---|---:|---:|---:|---:|---:|
| Joint | 16 → 16 | .85831 | .86815 | .86818 | .90136 | 6 |
| Joint | 16 → 32 | .85710 | .86866 | .86887 | .90225 | 6 |
| Joint | 32 → 32 | .95843 | .97565 | .97607 | .98194 | 61 |
| Uniform | 16 → 16 | .86034 | .86757 | .86834 | .90283 | 7 |
| Uniform | 16 → 32 | .85973 | .86817 | .86910 | .90250 | 7 |
| Uniform | 32 → 32 | .96216 | .97631 | .97607 | .98181 | 61 |

The learned selector trails both minimum-loss and Stable in all six
averages. For Joint 16 → 16 the best retained slot is intermediate in
74 of 80 cases. The gap between that best score and the learned score
reflects possible hindsight choices within the bank. The mean .90136
already includes full knowledge of the realized goals at selection.
Transfer to another set of goals or selecting the winner on paid
evidence alone would need a separate demonstration.

The 1,200 rows in `read_last_reach.json.gz` retain the singleton bypasses
as well. Each gives the schedule, case, path, fit size `n`, grading
`deadline`, bank digest, slot and dynamic counts, distinct count,
zero-based first maximizing slot `best`, achieved `best_q`, slot-zero
and parent Q, earliest exact structure if present, and each deployed
method's slot and Q. The summary field `new` counts a first maximum in
slots 12 through 107. Repeated choices of the same graph are allowed.

The 5,600 program records and 8,400 observed grades all cleared recorded
caps. Peak fitting plus head time was 1.211 CPU seconds and peak reported
memory was 124,132 KiB. The greatest head and Q discrepancies were
below 7.0e-15 and 6.7e-16 respectively. This check establishes arithmetic
consistency of the records. It cannot authenticate historical resource
measurements or process isolation. It shares the review walk kernel,
uses supplied training moments and leaves practice generation to its
separate review. For unselected models the judge uses the kernel's
integer simulator without emitting or timing hypothetical deployments.
The resulting maximum bounds a choice among retained models with this
head on these particular goals. It gives no bound on different search
paths or the underlying task.
