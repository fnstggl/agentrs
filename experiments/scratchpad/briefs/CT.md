# CT — history-dependent self-supervised predictive target (critical path items 2-3; PS-3). Prefix `cam live [CT]`.

Binding: briefs/COMMON.md, briefs/AMEND_COMMON.md, the operator's redirection
cam_live/docs/amendments/2026-11-28b_fundamental_intelligence_and_autonomy.md (§1, §6, §7, §8). Read first: docs/PS.md §7
(the separating test nn/context_probe.py; F1: the semantic projection is fixed by default; the real targets are solvable
from the goal + newest 3 items within 0.026 nats; PS-2 applied: lr_experiential 1e-4), docs/change_requests/PS.md PS-3,
docs/IMP.md (predict/content.py: a content head predicting the frozen-base embedding of what an action returns; info gain
uncalibrated), docs/ST.md §6.2 (realised information value ~0 on the real model).

## Problem
Nothing CAM is trained to predict needs its history, so the experiential core learns to ignore what it read; information
has no value and strategy cannot be carried by the learned components. PS showed the architecture CAN use history when a
target requires it.

## Work
1. Design and implement a GENERIC self-supervised predictive objective whose optimum requires history, trained by the
   continual learner like the other providers, e.g. (choose and justify; you may combine): contrastive predictive coding
   (InfoNCE) of future observation / result content embeddings (frozen-base, IMP's fixed target) from the belief and the
   chosen action; prediction of the content of an action's result conditioned on history (what the agent already knows
   determines what it will find / what is new); recall / consistency of earlier consequential content from the current
   belief. No task, tool or domain knowledge; nothing that tells CAM what to do.
2. Make it reach the decision machinery where it is meaningful: its prediction error / information gain as the content
   part of the realised information value and VOI (ST's information_value hook, IMP's record_content_nll) — only if the
   signal is sound (calibrated, not noise).
3. Show the four levels with the separating discipline PS used: (a) correctness (tests, gradients); (b) integration in the
   real agent / runtime path; (c) on the REAL stores (live planning runs, x0 / x1, ST long run — read-only copies) and in a
   staging run of the planning task: does the history window now matter (NLL with full window vs goal + newest 3 items
   clearly different), are content distinctions preserved (no collapse: pairwise distances / effective rank of beliefs),
   do later beliefs move when an earlier item is removed (G3-act's measure: was 3.3e-4 relative); (d) does it change
   decisions or improve anything — or an honest negative result with the diagnosis.

## Ownership
src/cam_live/predict/content.py and new predict/ modules you create (e.g. predict/cpc.py), the provider registration in
credit/providers.py only if needed (minimal, with a test), tests/predict/test_ct_*.py, tests/nn/test_ct_*.py,
docs/CT.md, docs/status/CT.json, docs/change_requests/CT.md. agent.py is owned by CB: hooks go to the master as exact diffs.
nn/ changes only via change request (PS has finished; ask the master).

GPU: you share with CB; holds <= 14 min; CPU rule. Deadline: report by ~01:00 UTC 2026-11-29.
