# CAM Numerical — results (living document; run directories under `$CAM_NUM_HOME/experiments`)

Environment for all controlled comparisons unless stated: CAM Live's ServiceLab (`cam_live/scripts/lc_env.py`,
unchanged, non-informative errors), 20 decisions per objective, every objective from an empty installation.
Evaluation: unseen worlds 0-15, all 8 features (4 train features: user login, full-text search, file uploads,
background jobs; 4 held-out: page caching, https access, public website, order history), = 128 objectives per
evaluation. Measures: objectives achieved, LC's realised discounted return (gamma 0.9), chosen-progress (the
evaluation-only oracle share of decisions that install a missing required component correctly). Training worlds
100-355 (Path B's) with the 4 train features unless stated.

## N0. How much is achievable from the visible information? (`results/n0_baselines_w0-15.json`)

| policy (worlds 0-15, 4 seeds, 512 objectives) | achieved | return | train features | held-out features |
|---|---:|---:|---:|---:|
| uniform over the 32 actions | 3.5 % | 0.079 | 3.9 % | 3.1 % |
| scripted experimenter, each objective from scratch | 74.2 % | 0.396 | 70.3 % | 78.1 % |
| scripted experimenter, remembering the world across its 8 objectives | 97.7 % | 0.692 | 95.3 % | 100 % |
| *for reference (CAM Reuse records):* frozen Ornith-1.5-9B, worlds 0-7 / 8-15 | 47 % / 47 % | 0.234 / 0.187 | | |
| Ornith + grounded facts in context, lifetime (R4) | 78 % | 0.427 | | |
| Path B ARROW (+ Ornith observational buffer), 200k steps, worlds 8-15 | 2-5 % | 0.08-0.09 | | |

On 8,000 objectives in worlds 1000-1999 the scripted references give 74.2 % and 96.5 % (uniform 4.0 %). The
scripted experimenter is an evaluation reference only: it reads nothing but the observation texts (plus the public
naming of features), never the hidden world, and it never produces training data.

**Reading.** ServiceLab's in-episode discovery problem is solvable from what the agent sees: a systematic
experimentation procedure (install the named component; on "dependency error" read its documentation and install
the listed prerequisites first; cycle through variants; find the second required component by watching the
acceptance reading) reaches 74 % on a first attempt in an unseen world, far above frozen Ornith (47 %), and 98 % when
it keeps what it found across the world's objectives, above Ornith with its grounded memory (78 %). So the room for
an experientially acquired *procedure* (strategy) is large, and Path B's failure cannot be read as evidence that only
linguistic knowledge transfer works here.

## N1. Real-trajectory long-context learning (AMAGO), representation x history x lifetime (running)

Arms (one seed each in wave 1; matched AMAGO configuration, data distribution and evaluation; the only differences
are the frozen table and the sequence model): `k1_{pca,full,parsed,random}_tf` (single-objective episodes, as Path
B), `k1_pca_ff` (history-free control), `k8_{pca,full,parsed}_tf` (lifetimes of 8 objectives in one world: memory
across objectives in the Transformer's context). Results below as they arrive.

## For the other workstreams

* (2026-12-01) ServiceLab rewards a systematic experimentation *procedure* that frozen Ornith does not follow
  (N0): a policy-RL signal on ServiceLab has ~27 points of first-attempt headroom over frozen Ornith and ~20 points
  over Ornith + memory in a lifetime.
