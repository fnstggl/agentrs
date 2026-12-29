# Can reward train a buyer of evidence?

Development run for [C01–C05](TICKETS.md). The console, its variations and all seeds here are development material. No G1 claim. Files here use NumPy on a local CPU. No external teachers. This is the first two-move pilot. The outcome is pending at the start of the run.

## One intervention now requires two actions

In a direct console a single press shows the new settings. Only a subsequent paid sample exposes the lamp. The learner may also stop or reset. All initial observations are public. An externally supplied signed-projection reader fits a binary action table for the desired goal from the observations. The score is the fraction correct on fresh disagreement configurations after removing initial and acquired settings. With this family and reader it is exactly 0 or 1, unchanged by deleting individual disagreement cases. Reward subtracts .005 per press, .03 per sample and .02 per reset. The starting scores, later evidence and cost are recorded separately.

The strongest elementary program selects a maximizing absolute correlation between the desired lamp and a setting, flips it and measures. It should attain 100% raw and .965 net. This comparison is a sanity check. Learning a better buyer than random cannot establish autonomous invention. G1 requires an entirely separate experiment on previously unseen variants. These direct cases cannot distinguish a good two-command script from a feedback-sensitive investigator.

## Model

[Adapter](lab/adapter.py) · [GRU and derivatives](lab/core.py) · [Heads](lab/heads.py) · [Training](lab/train.py) · [Policy caller](lab/rollout.py) · [Reader](lab/reader.py)

Each visible scalar carries presence, age, type, the goal observation at that time and a target. Actions address items by incidence. A learned 32-dimensional embedding pools the mean, its elementwise square and the latest value. This square is an engineered architectural choice. It does not tell the model which variable is correlated with the goal. A shared 128-dimensional gated recurrence reads the pool, previous action embedded in the current view and remaining moves. Each legal action is scored from its embedding, a query of the state and their elementwise product. Stop and sample are ordinary choices.

Three independently initialized prediction heads report marginal probabilities of a changed setting vector, a visible high goal lamp, a scaled reward and a correct final decision. The development overfit test checks the prediction interface. The first training run sets the prediction loss coefficient to zero to isolate the pure policy gradient. Its forecasts receive no scientific credit. Numerical tests compare recurrent derivatives against central differences. A scratch NumPy implementation avoids any extra installation.

## Evaluation

For each seed 101–108 train from identical initialization with own versus randomly permuted net returns. The permutation is fresh within a batch. A shuffled episode receives another episode's entire net return at all its decisions. The true arm uses return to go. At evaluation choose the largest logit, breaking exact ties by public ordering. Use 128 fresh matched starts per history, checkpoints 0, 100, 1,000 and 10,000 investigations. Include uniformly random legal actions and the direct correlation control. Save and reload every weight checkpoint locally and publish reproducible parameter digests and binary outcomes. Assess C05 by paired final absolute accuracy over random and over shuffled rewards. Require a positive paired 95% bootstrap lower bound across training histories for both, and check net return. Also compare against the untrained start. Hold advancement if reward appears unnecessary. This development check has no confirmatory status. Keep every negative.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest test_core test_train
for seed in 101 102 103 104 105 106 107 108
do
    python -m lab.train "$seed" /tmp/lab_runs > "/tmp/lab_runs/$seed.jsonl"
done
```

The batch path uses the same host, action records, reader and judge calculation in one process for speed. Tests compare single and batch outputs including all forecasts, neighbor reversal, replay, fee arithmetic and checkpoint reload. No wall-time comparison with a separately isolated process is valid. The pilot uses only one development generator. Its source identity and variant seeds must stay out of any confirmation split.
