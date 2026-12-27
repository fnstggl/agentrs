# Failure ledger, AgentRS v2

Each entry: what was tried, what happened, at least two explanations, what separated them, what follows.

## V1. Choosing an update rule per task has almost no headroom (2026-12-27, before any training)

- **Tried:** an investigator that finds, for each real training problem, the best member of a 12-number family of stateful updates (contains SGD, momentum, AdamW, sign-like, layer-normalised rules). Before training it, the ceiling was measured: 320 rules on 42 real problems (train tables, digits, text; linear, MLP, residual), rule chosen on one set of initial weights and scored on private rows with another.
- **Result:** best rule per task against one tuned AdamW for all tasks: -0.645 against -0.623 in log loss ratio after 128 steps (median gain 0.003). At a horizon of 32 steps -0.502 against -0.448. Steps to the quality of the tuned AdamW: 1.0 to 1.4 times fewer, on 51 problems.
- **Explanation 1, the family is too small:** the free family is no better than the AdamW box for one universal rule (-0.621, -0.623), and the best of 320 on the *same* initial weights reaches only -0.706, most of which is luck of the draw.
- **Explanation 2, the problems are easy to optimise and limited by data:** supported. With 256 labelled rows ordinary learners reach 0.90 on tables where 16 rows give 1.25, worse than guessing the class shares (1.10). Differences between amounts of evidence are 10 to 30 times larger than differences between update rules.
- **Follows:** the quantity to learn is how to turn few labelled rows into a good network, not which optimizer to use. The generated object became the network itself plus its rule (`investigator.py`). The rule search stays as an engine with exact forks and as a test bed for structure search.
- **Caution:** small networks, inputs scaled to unit variance, at most 128 steps. It says nothing about large models, where update rules matter more.
