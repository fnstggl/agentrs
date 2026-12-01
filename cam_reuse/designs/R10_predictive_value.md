# R10 - learned predictive knowledge on Ornith's own representations, used to decide (pre-registered 2026-12-01)

Question (mechanism III): Path B failed with a randomly initialised learner on 128-d PCA embeddings. Do Ornith's own
contextual hidden states carry knowledge of the verified consequences of its actions that a small trained head can
read out on unfamiliar instances, and does that learned numerical knowledge make better decisions?

Data: frozen Ornith (vLLM) on 200 training instances per family (seeds 12000-12199; servicelab, workshop, mech),
every decision stored with its exact context. Features: frozen Ornith (transformers) hidden states of layers 8, 16, 24,
32 at the last response token (state-action) and at the last prompt token (state). Labels (all verified): immediate
progress, failure class, return-to-go (gamma 0.9), eventual achievement.

Prediction test: head (LayerNorm-MLP, 2 x 256) trained on 70% of instances, scored on the other 30% (instances
disjoint). Representations: each layer; all four layers (sa_multi); sa_multi compressed by PCA to 128-d (Path B's
budget); state only (s_multi); family + step fraction only (time_only). Outcomes: return-to-go R^2, progress AUC,
achievement AUC, failure-class accuracy.

Decision test: on 16 test instances per family (seeds 30000-30015), frozen Ornith samples 4 candidate calls per
decision; selectors: first sample (reference), Ornith's own most likely sample (controls for choosing among 4), the
value head's highest predicted return-to-go. Verified return / achievement paired by instance vs the first-sample
reference. The head "earns inclusion" only if value selection beats both the reference and the log-probability
selector on test instances.
