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
across objectives in the Transformer's context). Configuration: 64 parallel actors, ~75 replayed timesteps per new
timestep, 5,120 timesteps per update (k1: 256 sequences x 20; k8: 32 x 160), AMAGO defaults otherwise
(multi-gamma critics, filtered BC + policy gradient actor, epsilon-greedy collection), GPU shared under NVIDIA MPS.

**Wave 1, interim (0.6-0.9M environment steps, ~10-15k updates; held-out worlds 0-15, 128 objectives):**

| arm | best / latest achieved of 128 | latest return | training-world achievement (with exploration) |
|---|---:|---:|---:|
| k8 pca (Transformer, lifetime) | 19 / 11 | 0.18 | 5 % -> 19.5 % over 51k attempts |
| k8 parsed | 16 / 14 | 0.21 | 5 % -> 19 % |
| k8 full (12288-d + learned projection) | 16 / 11 | 0.16 | |
| k1 pca (Transformer) | 12 / 10 | 0.16 | |
| k1 full | 15 / 15 | 0.19 | |
| k1 parsed | 13 / 9 | 0.12 | |
| k1 random (identity-only table) | 13 / 6 | 0.12 | |
| k1 pca **history-free** (feed-forward) | 24 / 24 | 0.20 | 12.6 % -> 20.5 % |
| references | uniform 4.5 / 128, frozen Ornith ~60 / 128, scripted 95 / 128 | 0.079 / ~0.21 / 0.396 | |

Readings so far: (1) a real-trajectory learner with a proper full-episode context *does* learn from scratch, in the
training worlds and, more weakly, on unseen worlds and unfamiliar objectives (train-feature and held-out-feature
achievement are similar), unlike Path B; but after 1M steps it is far below Ornith and the scripted reference.
(2) **Representation is not the bottleneck at this stage**: PCA-128, the full 12288-d embedding with a learned
projection, the structured parse and even identity-only random vectors land in the same band. (3) **History is not
being used**: the feed-forward control is as good as or better than the Transformer, and the lifetime arms do not get
better over a world's 8 objectives (achievement by attempt index is flat). (4) Failure analysis of the evaluation
records: 39-50 % of decisions repeat an earlier action (re-installing a variant that just failed), the documentation
is almost never read (1-4 % inspect), and the policy is near-deterministic (max action probability 0.97 after ~1k
updates) — the learner has not connected "installing X (v) failed" with the action index of install(X, v).
(5) Learning curves are still rising at 1M steps with ~15k updates (AMAGO's published meta-RL runs use orders of
magnitude more updates): the next test is updates / experience at scale (wave 3), not a bigger representation.

**Semantic action heads (N1b, `amago_ext/heads.py`)**: actions scored by their representation (DRRN-style) instead of
per-index output units, to address (4). Early (92k steps) they collapse onto one action (53-68 % of decisions);
running to 2M steps.

**N2 (DreamerV3, dreamerv3-torch)**: the adapter runs end to end (smoke test), but with 13 learners sharing the GPU
it completed ~100 updates in 25 minutes; stopped (`*_aborted_contention`) to free the GPU for N5, to be rerun at the
small size when the GPU is less contended.

## For the other workstreams

* (2026-12-01) ServiceLab rewards a systematic experimentation *procedure* that frozen Ornith does not follow
  (N0): a policy-RL signal on ServiceLab has ~27 points of first-attempt headroom over frozen Ornith and ~20 points
  over Ornith + memory in a lifetime.
