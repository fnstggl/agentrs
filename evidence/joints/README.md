# Learning which assemblies fit

[Decision](decision.md) · [Protocol](plan.md) · [Pilot](pilot.md)
· [Practice](practice.md) · [Selection](induction.md) · [Acquisition](seek.md)
· [Planning](forecast.md) · [Transfer](transfer.md) · [Late evidence](late.md)
· [Service](service.md)

D09 development only. Run from the evidence directory with Python
3.12, NumPy 2.5.4 and a C++17 compiler. No downloads. Set the thread
limits before importing NumPy. Numerical commitments also depend on
eigenvectors and reduction order. Use a clean scratch copy for new
measurements. Existing clocks, actions and fits are write-once.
An interruption resumes from individual completed records in the
ignored local cache. Keep these together with the source version.
The grader and the independent readers use only released files.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p work/.cache/joints
export JOINTS_CHALLENGE_LIB="$PWD/work/.cache/joints/libchallenge.so"
export JOINTS_REVIEW_LIB="$PWD/work/.cache/joints/review.so"
g++ -std=c++17 -O3 -march=native -fPIC -shared joints/challenge.cpp -o "$JOINTS_CHALLENGE_LIB"
g++ -std=c++17 -O3 -march=native -fPIC -shared joints/review/global_review.cpp -o "$JOINTS_REVIEW_LIB"
python -m unittest joints.test_bench joints.test_synthesis joints.test_challenge joints.test_forecast
python -m unittest discover -s joints/review -p 'test_*.py'
python -m joints.summary
python -m joints.results
```

The scripts above validate the first and final tables. The independent
checks below include executable commands, measurements and scope limits.
All review is internal.

| Question | Evidence |
|---|---|
| What can be identified in principle? | [Clean and noisy limits](review/ident.md) |
| Was the conventional solver strong? | [Full search](challenge.md) and [independent replay](review/global_review.md) |
| Do the receipts match the observations and predictions? | [Pilot](review/joint_check.md) |
| Which support was learned? | [Practice](review/practice_check.md) and [choices](review/selection_check.md) |
| Was the second position actually used? | [Interventions](review/joint_learn.md) |
| Which decisions and scores changed with the buyer? | [Acquisition](review/seek_readback.md) and [prefixes](review/curve_check.md) |
| Did a simulated future help the 16-program? | [Forecast audit](review/forecast_check.md) |
| What does a one-byte predicate buy? | [Recipient audit](review/reuse_check.md) |
| Does keeping state help after new evidence or reduce work? | [Reopening and deadlines](review/final_readback.md) |

The [final score file](results.json) contains each group value, action
and clock totals, and source commitments. Rows pair by the eight group
numbers in ascending order. Competitor and control names retain their
original meanings. Use the grade files for per-word decisions and
the fit files for serialized programs. The independent grade checks
recompute both terms from measured replies.
