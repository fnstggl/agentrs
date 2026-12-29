# Can a policy learn what is worth measuring?

[Motivating failure](survival.md). Lock after practice and unit tests, before evaluation. Preparing the evaluation histories learns only anonymous operations and a prior on possible changes. No recipient results are used.

Each problem begins with eight examples. On every step the investigator generates 48 forecasts per candidate minus previously purchased rows. It may buy one outcome at a time for four rounds. The output is a single executable signed tree with a revised nonlinear operation and a fresh readout. All policies share the original protected solver. Only the ranking of observations varies.

In practice (origin 6102000, 12 histories) simulate the result of buying each remaining example from each of four states per problem. Refit, choose a program, then score on the same future 96 queries. No judge information at action time. Branches approximate the next step by freezing the beam, including at the last step where deployment actually reopens it. Train a linear softmax policy on 19 visible predictive and geometric signals to minimize relative regret under these counterfactual outcomes. One training. This method uses a supplied counterfactual training algorithm, not an autonomous discovery of that algorithm.

Evaluate histories 0 through 15 at 7107000. Within each, two new compositions use existing operation families, each with open support and restricted support. In the latter, almost all visible inputs satisfy a linear relationship that breaks on eight of the 48 offers and on independent queries. The relation has an additional term absent in practice. Compare at equal search fits, 143200 per recipient plus six diagnostic refits. Primary comparison is MSE at 12 against maximum disagreement, mean over all four problems per independent history. Require paired bootstrap lower bound above zero and lower mean than geometry, product, repeated and shuffled to promote. Report all groups and the one-purchase checkpoint. No claim of all-in savings without measuring the practice overhead.

The repeated control uses three histories four times, the same policy optimization steps and number of examples. This matches optimizer exposure only. Shuffled breaks the connection between observations and future loss within each decision. Misdirected makes decisions on pseudo-replies recycled from the initial eight labels then refits on true replies to those same questions. The extra shadow run is billed separately. No future responses determine the shadow's schedule.

Run from the repository root with Python 3.12, NumPy and PyTorch CPU. Choose an empty working directory for caches.

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    export PYTHONPATH=$PWD/evidence:$PWD/swm/src:$PWD/swm/experiments/swm3/v3
    python evidence/test_inquiry.py
    python evidence/fork_banks.py operation_cache 6102000 {0..11} > training_banks.jsonl
    python evidence/inquiry.py question_dev {0..11} > qcost.jsonl
    python evidence/fork_banks.py operation_cache 7107000 {0..15} > query_banks.jsonl
    python evidence/inquiry_panel.py question_dev {0..15} > inquiry.jsonl
    python evidence/inquiry_panel.py read inquiry.jsonl

The audit uses independent histories as units, 5000 bootstrap resamples with seed 233. The compiled operation cache and policy tensors remain local.
