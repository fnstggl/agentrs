# Reproducing the retry experiments

Use the evidence directory with the existing CPU environment,
Python 3.12.14, NumPy 2.5.4, PyTorch 2.15.0 and GCC with C++17.
All words, forecasts and grades here are local synthetic research.
Use a new directory for each reconstruction. **Do not** run an
experiment in the archive extraction or in a previous output tree.

## Recover all decision records without training

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
R=$(mktemp -d)
python -m receiver.archive unpack "$R"
for part in experience adaptive programs
do
    python -m receiver.pair_data "$part" unpack "$R"
done
for part in risk direct offers terminal
do
    python -m receiver.cost_data "$part" unpack "$R"
done
for part in late carry serve
do
    python -m receiver.extra_data "$part" unpack "$R"
done
python -m receiver.curve_data unpack "$R"
python -m receiver.marginal_report | cmp - receiver/marginal_report.json
python -m receiver.paired_report | cmp - receiver/paired_report.json
python -m receiver.structure | cmp - receiver/structure.json
python -m receiver.review.late_check "$R" | cmp - receiver/review/late_check.json
python -m receiver.review.service_check "$R" | cmp - receiver/review/service_check.json
```

Each compressed JSON object is bound by a manifest of piece digests
and its complete canonical digest. Audit instructions for specific
screens and limits are linked from the [first](first.md) and
[second](decision.md) decisions. Acquisition replay of Seek and
the first proposal reconstruction also require local weight
snapshots, excluded from Git. Rebuild them using the training
commands below. The [outlook reader](review/outlook_check.md)
can reconstruct both weighting trajectories without any snapshot.

## Rebuild the complete development path

Use one thread and the compiler above. Run with error checking.
The arguments to `receiver.archive` differ from those to the
multi-part extractors. Names beginning with `cost63` denote
the corrected training. All native libraries go outside the
source tree. A long pipeline can resume on its own unchanged
directory. Reuse the same shell variables when doing so.

```sh
set -e
D=$(mktemp -d)
export RECEIVER_LIB="$D/solver.so"
export RECEIVER_DIVERSITY_LIB="$D/diversity.so"
export RECEIVER_TOGGLE_LIB="$D/toggle.so"
export RECEIVER_COMPOSE_LIB="$D/compose.so"
export RECEIVER_MASS_LIB="$D/mass.so"
export RECEIVER_APPROVAL_LIB="$D/approval.so"
export RECEIVER_BOUND_LIB="$D/carry.so"
export OUTLOOK_CHECK="$D/outlook_check.so"
for unit in review/solver review/diversity review/toggle review/approval review/outlook_check compose mass carry
do
    g++ -std=c++17 -O3 -march=native -fPIC -shared "receiver/$unit.cpp" -o "$D/${unit##*/}.so"
done
python -m receiver.provenance | cmp - receiver/provenance.json
python -m receiver.review.preflight_check | cmp - receiver/review/preflight_check.json
for b in fixed entropy
do
    for p in buy 16 32
    do
        python -m receiver.screen "$D" "$b" "$p"
    done
done
python -m receiver.archive match "$D"
python -m receiver.lessons "$D"
python -m receiver.train "$D" parity 5
for mode in live parity blind single shuffled answer
do
    python -m receiver.train "$D" "$mode"
done
python -m receiver.pair_data experience match "$D"
for b in seek toggle
do
    for p in buy 16 32
    do
        python -m receiver.inquiry "$D" "$b" "$p"
    done
done
python -m receiver.pair_data adaptive match "$D"
for b in fixed entropy seek toggle
do
    python -m receiver.construct "$D" "$b"
    for n in 16 32
    do
        python -m receiver.deploy "$D" "$b" "$n"
    done
done
python -m receiver.pair_data programs match "$D"
for p in buy 16 32
do
    python -m receiver.approval_first "$D" "$p"
done
python -m receiver.disagree "$D"
for procedure in weigh others
do
    python -m "receiver.$procedure" "$D" parity 5
    for mode in live parity shuffled
    do
        python -m "receiver.$procedure" "$D" "$mode"
    done
done
for b in fixed entropy seek toggle approval
do
    for p in pool cold16 cold32
    do
        python -m receiver.retain "$D" "$b" "$p"
    done
done
for part in risk direct offers terminal
do
    python -m receiver.cost_data "$part" match "$D"
done
python -m receiver.late "$D"
python -m receiver.random_again "$D"
python -m receiver.carry "$D"
python -m receiver.curve "$D"
python -m receiver.extra_data late match "$D"
python -m receiver.extra_data carry match "$D"
python -m receiver.curve_data match "$D"
python -m receiver.serve "$D"
python -m receiver.review.service_check "$D"
```

Use the final service checker to reconstruct the new costs and
quality under its actual clocks. A new timing run has a different
digest. On the measured runs, ordinary scorers run in fresh
processes after all corresponding decisions. An outer shell
may launch separate buyer jobs concurrently if they write to
disjoint directories. Shared libraries, fixtures and public
grammars are engineering. No human answers, external paid calls
or external verification of a gate are implied.
