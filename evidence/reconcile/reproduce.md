# Reproducing the paired-report comparison

From the evidence directory use Python 3.12.14, NumPy 2.5.4,
CPU PyTorch 2.15.0, x86-64 Linux and C++17. Use empty temporary
directories. The nine base64 chunks of one XZ stream store
1,402 measurements and manifests, including the full acquisition
and serving inputs or their generation rules, assessments, practice
block digests and costs, forced accuracy curves, checkpoint digests,
and the original failed metering key. The [separate service stream](service.xz.b64)
stores 64 workloads. No optimizer or model states are distributed.

```sh
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
d=$(mktemp -d)
export RECONCILE_ASSIGN_LIB="$d/libassign.so"
export RECONCILE_SAMPLING_LIB="$d/reconcile_sampling.so"
export RECONCILE_REVIEW_LIB="$d/libparticle.so"
export RECONCILE_UTILITY_LIB="$d/libutility.so"
c++ -std=c++17 -O3 -fPIC -shared reconcile/assign.cpp -o "$RECONCILE_ASSIGN_LIB"
c++ -std=c++17 -O3 -fPIC -shared reconcile/sampling.cpp -o "$RECONCILE_SAMPLING_LIB"
c++ -std=c++17 -O3 -fPIC -shared reconcile/review/particle.cpp -o "$RECONCILE_REVIEW_LIB"
c++ -std=c++17 -O3 -fPIC -shared reconcile/review/utility.cpp -o "$RECONCILE_UTILITY_LIB"
python -m unittest reconcile.test_assign reconcile.test_limits reconcile.test_exchange reconcile.test_sampling reconcile.review.test_preflight reconcile.review.test_particle reconcile.review.test_coupling_check reconcile.review.test_paired_exact reconcile.review.test_value_check reconcile.review.test_utility reconcile.review.test_value_exact
python -m reconcile.limits | cmp - reconcile/limits.json
python -m reconcile.archive unpack "$d/public"
python -m reconcile.archive match "$d/public"
python -m reconcile.report | cmp - reconcile/report.json
for t in preflight population particle paired_exact value_exact value_check
do
    python -m reconcile.review.$t "$d/public" | cmp - reconcile/review/$t.json
done
python -m reconcile.service_check | cmp - reconcile/service.json
python -m reconcile.review.service_audit | cmp - reconcile/review/service_audit.json
```

Each of the 585 score arrays in report.json names buyer, task,
method, structural lock and final label cap. Fields are realized
hits, conditional expected hits, conditional regret in decisions,
maximum byte length, total local edits, and measured rounding
differences where tested. The two unrestricted references have
no deployed byte count. The vote and privileged rows are reported
once at each cap. Cost arrays are CPU and elapsed seconds summed
over the named blocks. For values, both includes shared offers,
all candidate selections and reversal checks, so do not add
the component times to it again.

To regenerate independently, keep the libraries and environment above.
Practice and forced measurements use 500 indexed blocks each. The
production run split those into disjoint ranges on separate processes.
All commands resume already completed blocks. The stopped training
prefix uses five blocks, or 100 investigations.

```sh
root="$d/new"
python -m reconcile.trial "$root"
python -m reconcile.post "$root"
python -m reconcile.practice "$root/practice" 0 500
python -m reconcile.practice "$root/practice"
python -m reconcile.train "$root" live 5
for m in live parity single shuffled
do
    python -m reconcile.train "$root" "$m"
done
python -m reconcile.edits "$root"
python -m reconcile.forced "$root" 0 2
python -m reconcile.forced "$root" 0 500
python -m reconcile.value "$root"
python -m reconcile.archive match "$root"
for t in coupling_training coupling_deploy utility
do
    python -m reconcile.review.$t "$root" | cmp - reconcile/review/$t.json
done
python -m reconcile.service "$root"
python -m reconcile.service_check match "$root" | cmp - reconcile/service.json
```

Matching compares deterministic content, excluding time and peak
memory, and skips the obsolete failed-launch key for a fresh run.
Use a compatible numerical stack for float digests and tied orderings.
The first deployment launch in cb9c2043 failed when charging tables
in a variable-arity graph. The 8fb18afc fix preceded every saved
arm. The initial report generator also miscounted expected summary
rows, omitting two diagnostic entries per group of sixteen. The
check now covers 15 × 25 + 5 × 42 rows. This changed no experiments.
The actual execution hashes can be located by subject and the
execution-to-publication map when the remote advanced concurrently.
