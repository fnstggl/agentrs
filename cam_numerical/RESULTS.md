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

**Wave 1, final (1M environment steps, ~15k updates; held-out worlds 0-15, 128 objectives; mean of the last three
evaluations at ~0.9-1.0M steps, because single evaluations of these stochastic policies vary by +-4 objectives):**

| arm | achieved (of 128) | train features (of 64) | held-out features (of 64) | return | chosen progress |
|---|---:|---:|---:|---:|---:|
| k1 pca, **history-free** (feed-forward) | **20.3 (15.9 %)** | 9.7 | 10.7 | **0.200** | **0.121** |
| k1 full (12288-d + learned projection), Transformer | 16.7 (13.0 %) | 7.7 | 9.0 | 0.185 | 0.109 |
| k1 pca, Transformer | 14.7 (11.5 %) | 8.0 | 6.7 | 0.164 | 0.100 |
| k8 pca, Transformer, lifetime | 13.7 (10.7 %) | 7.0 | 6.7 | 0.191 | 0.091 |
| k1 parsed, Transformer | 12.0 (9.4 %) | 7.0 | 5.0 | 0.140 | 0.091 |
| k8 parsed, lifetime | 11.3 (8.9 %) | 5.0 | 6.3 | 0.199 | 0.099 |
| k8 full, lifetime | 11.0 (8.6 %) | 5.0 | 6.0 | 0.172 | 0.091 |
| k1 random (identity-only table) | 9.7 (7.6 %) | 4.7 | 5.0 | 0.135 | 0.091 |
| uniform / Path B (200k, worlds 0-7 / 8-15) | 4.5 (3.5 %) / ~2-5 % | | | 0.079 / 0.08-0.09 | 0.05 |
| frozen Ornith (CAM Reuse records, worlds 0-15) / scripted reference | ~60 (47 %) / 95 (74 %) | | | ~0.21 / 0.40 | ~0.21 / — |

**Wave 1, interim table (0.6-0.9M steps), kept for the record:**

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

**Semantic action heads (N1b, `amago_ext/heads.py`) — negative in this form.** Actions scored by their
representation (DRRN-style dot product of a state query and an action key; dueling critic) instead of per-index
output units, to address (4). With pca / parsed / full action tables in the lifetime setting they collapsed onto one
action within ~1k updates (53-68 % of decisions on a single install) and stayed at or below uniform through 276k
steps (1-4 / 128, return 0.09-0.12; the index heads were at 4-7 / 128, 0.13-0.15 by then); stopped to free the GPU
(`n1b/*_stopped_276k`). Not a verdict on semantic action representation in general — the structural problem in (4)
remains — but simply tying the output layer to frozen action features does not fix it inside AMAGO's objective.

**N2 (DreamerV3, dreamerv3-torch, unmodified)**: the adapter runs end to end; the first runs were stopped under GPU
contention (`*_aborted_contention`). Rerun at the small size (`n2/dreamer_k1_pca_S`, PCA table, single-objective
episodes, train ratio 32; ~63 environment steps/s), **interim at 102k steps / 3.2k updates:** imagined values stay
bounded — max imagined lambda-target 0.5 and critic value max 0.1 against the achievable 1.0 (Path B's ARROW
adaptation: 1.46 and 2.1), i.e. DreamerV3's continuation weighting / slow critic / twohot heads remove the
overestimation diagnosed in audit 1; but the actor has not learned yet (entropy 3.3 vs uniform 3.47), and upstream
evaluates greedily (`actor.mode()`), so the near-uniform policy's arbitrary argmax gives 0 / 128 (51 % of decisions
on one install) — not comparable to AMAGO's sampled evaluation until the actor sharpens. Running to 1M steps.

**N1c / N1d: more updates, and Ornith's real episodes as demonstrations (history-free PCA arm, matched otherwise;
mean of the last three evaluations up to ~1M steps):**

| arm | achieved (of 128) | train / held-out features (of 64) | return |
|---|---:|---:|---:|
| wave 1 (75 replayed timesteps per new one) | 20.3 | 9.7 / 10.7 | 0.200 |
| N1c: 4x updates per environment step | 19.7 | 10.7 / 9.0 | 0.193 |
| N1d: + Ornith's 512 real training-world episodes in replay (25 % of samples, R2D3-style `MixtureOfDatasets`) | 17.7 | 8.0 / 9.7 | 0.194 |

Neither 4x the gradient updates nor Ornith's demonstrations move the from-scratch learner at 1M steps. Continued to
2M steps (~235k updates), the N1c run does improve slowly: evaluations 19, 20, 22, 29, 22, 29, 28 / 128 between 1.0M
and 2.0M; **final (mean of last three): 26.3 / 128 (20.6 %), train features 15.3 / 64, held-out features 11.0 / 64,
return 0.204, chosen progress 0.138** — the best from-scratch numerical result in this workstream, still under half
of frozen Ornith's 47 % and about a quarter of the scripted reference. The lifetime Transformer with 4x updates
(`n1c/k8_pca_tf_x4`, 2M steps) ends at 12.3 / 128 (mean of last three; return 0.180) — inside wave 1's lifetime band
(11-14 / 128): extra updates do not make the lifetime context useful. The Transformer arm with
demonstrations (`n1d/k1_full_tf_demo25`) is clearly lower than without: final (last three, ~0.9-1.0M) **7.3 / 128,
return 0.103, vs 16.7 / 128, 0.185 without demonstrations** — replaying another agent's (exploration-mixed)
behaviour at a fixed 25 % hurt this off-policy learner. Reading: the
plateau is not an update-budget or data-quality artefact; with action indices as outputs and observation-only inputs,
the learner does not extract Ornith's procedure from Ornith's own trajectories either (only 21 % of those episodes
succeeded, because of the 25 % exploration mixed into Ornith's behaviour).

## N5. Numerical critic over Ornith's contextual representation

**Result, replicated (two sampling seeds).** On the held-out worlds 0-15 (all 8 features,
128 objectives per arm, every objective from an empty context, sampled at temperature 1), Ornith's candidate prior
tilted by the numerical critic (beta = 30, selected on worlds 16-31 by realised return) against Ornith's candidate
prior alone, paired by world (16 worlds; LC's cluster bootstrap and exact sign-flip test,
`scripts/paired_report.py`, `n5/final_paired_beta30_vs_beta0.json`):

| measure | Ornith prior | Ornith prior + critic | difference [95 % CI] | p | worlds better / worse |
|---|---:|---:|---:|---:|---:|
| objectives achieved | 57 / 128 (44.5 %) | **71 / 128 (55.5 %)** | **+0.109 [+0.031, +0.195]** | 0.027 | 8 / 1 |
| realised return | 0.201 | **0.230** | **+0.030 [+0.014, +0.049]** | 0.003 | 12 / 4 |
| chosen progress | 0.189 | 0.206 | +0.017 [+0.006, +0.028] | 0.008 | 12 / 4 |
| decisions used | 18.1 | 17.6 | -0.46 [-0.87, -0.08] | 0.045 | |
| *train features only* achieved / return | 0.438 / 0.204 | 0.594 / 0.236 | +0.156 (p 0.047) / +0.032 (p 0.035) | | |
| *held-out features only* achieved / return | 0.453 / 0.197 | 0.516 / 0.225 | +0.062 (n.s.) / **+0.028 (p 0.018)** | | |

That table is seed 7. **Replication with a new sampling seed (11), same worlds, beta fixed at 30 beforehand**
(`n5/final_paired_beta30_vs_beta0_s11.json`): Ornith prior 59 / 128, return 0.198; + critic 62 / 128, 0.227 —
return +0.029 [+0.017, +0.043] p 0.0005 (14 / 2 worlds), chosen progress +0.014 p 0.009, achieved +0.023 (n.s.).
**Both seeds pooled** (`n5/final_paired_beta30_vs_beta0_pooled_s7_s11.json`; 16 worlds x 16 objectives per arm):

| measure (pooled, worlds 0-15) | Ornith prior | + critic | difference [95 % CI] | p | worlds better / worse |
|---|---:|---:|---:|---:|---:|
| realised return | 0.199 | 0.229 | **+0.030 [+0.018, +0.042]** | **0.0001** | 14 / 2 |
| chosen progress | 0.188 | 0.203 | **+0.015 [+0.008, +0.024]** | **0.0008** | 13 / 3 |
| objectives achieved | 45.3 % | 51.9 % | +0.066 [+0.012, +0.133] | 0.063 | 9 / 4 |
| decisions used | 18.1 | 17.7 | -0.39 [-0.73, -0.07] | 0.043 | |
| held-out features: return / progress / achieved | 0.197 / 0.184 / 45.3 % | 0.224 / 0.201 / 50.0 % | +0.027 (p 0.007) / +0.017 (p 0.008) / +0.047 (n.s.) | | |

Selection on worlds 16-31 (held-out features, 64 objectives each): beta 0: 28 / 64, return 0.205; beta 10: 27 / 64,
0.201; beta 30: 33 / 64, 0.232.

**Reading.** A small numerical value head on Ornith's frozen contextual state, trained only on real returns from
*other* worlds (255 training worlds, train features), makes Ornith's decisions on unseen worlds reliably more
productive — return +15 % (p 0.0001 pooled, 14 of 16 worlds), more decisions that make progress, fewer decisions
used — while the gain in completed objectives is smaller and less certain than the first seed suggested (+6.6
points pooled, p 0.06; +10.9 on seed 7, +2.3 on seed 11) — knowledge acquired from experience, held in weights (the critic's), and
transferring to unfamiliar worlds; the return gain also holds on objective families the critic never saw. CAM Reuse
had no weights-only cross-world transfer for any learner. This is not extra inference compute: both arms score the
same 32 candidates with Ornith; the critic adds a two-layer MLP on hidden states Ornith already computed. Caveats: the
achievement effect needs more seeds / worlds to settle (ServiceLab's run-to-run sampling variance is large: CAM
Reuse saw 15 / 32 vs 21 / 32 for two frozen seeds); the critic's offline diagnostics were weak (value R^2 ~0.1, AUC 0.61 vs 0.59), i.e. a modest
signal that pays off only when weighted strongly; Ornith's candidate prior (44.5 %) is the matched baseline — free
generation (CAM Reuse, 47 %) differs in format, not significantly in level.

Frozen Ornith-1.5-9B scores all 32 valid tool calls at every decision (its own chat template; one prefill per
prompt, cache expanded over candidates; `ornith_scorer.py`) and exposes its last-prompt-token hidden states at
layers 12 / 20 / 28 / 32 — a representation that contains the objective and the whole episode history, unlike
every table above. Ornith puts 0.6-0.98 of its probability mass on the 32 valid calls at most decisions (almost
none at an episode's very first decision, where it would rather emit something else); the prior is normalised over
the candidates. Collection: 512 objectives on training worlds 100-355 (train features), behaviour = Ornith's
candidate prior mixed with 25 % uniform exploration, every decision also written to the common experience store
with its behaviour probabilities. Critic: Q(s, a) = V(z) + <Wz, k(e_a)>, trained on real Monte Carlo returns
(no bootstrapping); acting policy pi ~ p_Ornith * exp(beta * A). Results below when the collection finishes.

**N5a. Is the decision-relevant belief state recoverable from a representation? (`scripts/probe_belief.py`;
full collection: 9,682 decisions from 512 objectives in 255 training worlds; linear probes trained on 80 % of the
worlds, scored on the other 20 % (2,065 decisions); balanced accuracy, 0.5 = chance; the first-2,000-decision run
gave the same ordering, layer 12: 0.88 / 0.77 / 0.88 / 0.98).** Belief variables are derived only from what the
agent saw in the episode.

| representation | component installed (8) | variant known incompatible (24) | documentation read (8) | acceptance reading moved |
|---|---:|---:|---:|---:|
| Ornith context, layer 12 (objective + whole history in the prompt) | **0.949** | **0.870** | **0.943** | **0.999** |
| Ornith context, layer 20 | 0.889 | 0.771 | 0.873 | 0.984 |
| Ornith context, layers 28 / 32 | 0.848 / 0.844 | 0.734 / 0.743 | 0.847 / 0.846 | 0.966 / 0.978 |
| latest-observation embedding, 12288-d (N1 `full`) | 0.586 | 0.597 | 0.591 | 0.546 |
| latest-observation PCA-128 (Path B / N1 `pca`) | 0.631 | 0.603 | 0.610 | 0.598 |

Ornith's contextual state carries most of the episode's belief state in linearly readable form (best in the middle
layers) — exactly what the from-scratch learners had to build in their own recurrent / Transformer state and, by
the N1 failure analysis, did not (they re-installed variants that had just failed). This is direct evidence for the
"pretrained access" confound of Path B: the per-step inputs Path B and N1 received cannot contain this
information, and their learned memory did not reconstruct it at these budgets.

**N5c. The numerical critic on Ornith's state (`n5/critic_full`, 7,948 training / 1,734 validation decisions,
validation = 15 % of the training worlds).** Value fit: validation MSE 0.0353 vs 0.0393 for a constant (~10 % of the
return variance explained). Preferences, against the evaluation-only oracle label "this action installs a missing
required component correctly now" (never used for training or selection):

| scorer (validation worlds) | AUC good vs other candidates | top-1 is good |
|---|---:|---:|
| Ornith's candidate prior | 0.589 | 15.1 % |
| critic Q alone | **0.611** | 4.5 % |
| prior + 10 x advantage | 0.593 | 15.4 % |
| prior + 30 x advantage | 0.601 | 16.0 % |

The critic ranks candidates slightly better than Ornith overall but its single favourite is rarely right, and the
learned advantages are small (hundredths of a return unit), so a useful tilt of Ornith's prior needs beta ~10-30.
The planned selection grid (beta 0 / 1 / 3) was therefore replaced by 0 / 10 / 30 before any evaluation ran;
selection by realised return on worlds 16-31, final comparison on worlds 0-15 (running).

**N5b. Action-conditioned consequence model on Ornith's state (`scripts/train_consequence_model.py`).** Predict the
outcome class of an action (documentation / installed / already installed / dependency error / incompatible)
from (state, action semantics), trained on real executed transitions only; evaluated on held-out worlds against
*counterfactual* ground truth for all 32 actions (the simulator re-run from each state — evaluation only). First
pass on 2,000 decisions: every state-conditioned model overfit (held-out executed log-loss 1.1-2.1 vs 0.85 for an
action-only model), and none predicted the knowable "already installed" outcome (it almost never occurs among
Ornith's executed actions, so real-trajectory training data barely contains it — a coverage limit of learning
consequences from a competent agent's experience). **Full collection with early stopping (9,682 decisions;
2,065 held-out decisions x 32 counterfactual actions; counterfactual class mix: dependency 39 %, documentation 25 %,
incompatible 16 %, already 12 %, installed 8 %):**

| input + action semantics | executed log-loss | counterfactual log-loss | counterfactual accuracy | knowable "dependency error" | knowable "already installed" |
|---|---:|---:|---:|---:|---:|
| Ornith context, all 4 layers | 0.736 | **1.025** | **0.555** | **0.58** | 0.00 |
| Ornith context, layer 12 | 0.720 | 1.034 | 0.510 | 0.33 | 0.01 |
| latest-observation embedding (12288-d) | **0.697** | 1.061 | 0.547 | 0.53 | 0.03 |
| action only | 0.776 | 1.096 | 0.440 | 0.23 | 0.00 |

Every state-conditioned model predicts consequences better than the action-only prior, and Ornith's full
contextual state is best on the counterfactual measures, but the margins are small and **no model learns the
trivially knowable "already installed" outcome** although the probes show Ornith's state encodes what is installed
(0.95). Re-installing an installed component is rare among the actions actually taken (Ornith seldom does it; 25 %
uniform exploration does it occasionally), so a consequence model trained only on real experience does not learn
it. For model-based planning (N3) this is the central data problem: a learned model is only trustworthy for the
actions the data covers, so search over the full candidate set would need either broader (deliberately
experimental) data or uncertainty-aware restriction to well-covered actions.

## N6. Second environment: Crucible 4.0 hidden-mechanism families (running)

Crucible's numeric `MechVecEnv` (61-d observation of opaque gauges / settings, 12 continuous levers, a new hidden
mechanism every episode: structural causal models with delays / gates, agent-based markets; 96-160 ticks), wrapped
for AMAGO without changing anything (`envs/crucible_mech.py`). Evaluation set: validated tasks at a fresh
validation offset (400; Crucible's report consumed 0-11 and 100-111): 4 worlds of each of the 6 training families
(24) and of each of the 4 held-out validation families (16). Test families and the sealed sets are never touched.
Crucible's normalised score: 0 = levers left at defaults, 1 = the reference policy found by search on the true
mechanism.

| reference learner (Crucible's own, offset-400 tasks) | training families (24) | held-out validation families (16) |
|---|---:|---:|
| hold (defaults) | -0.005 | +0.001 |
| random settings | -1.744 | -0.597 |
| scripted experimenter (`probe_exploit`) | **+0.136** (success 17 %) | **+0.187** (success 19 %) |
| *Crucible report, other seeds:* model-based (120k steps) / recurrent PPO / neural process | +0.240 / -0.046 / +0.292 | — / — / +0.176 |

**AMAGO (Transformer over the whole episode, real trajectories only, `n6/amago_tf`), 2M steps, ~12k updates:**

| AMAGO on the same 40 tasks | training families (24) | held-out validation families (16) |
|---|---:|---:|
| start (untrained, sampled) | -1.28 | -0.24 |
| 0.5M steps | -0.39 | -0.43 |
| 1.0M steps | -0.13 | -0.31 |
| **final (mean of last 3 evaluations, 1.8-2.0M)** | **-0.072** (success 16.7 %) | **-0.312** (success 6.2 %) |
| best single evaluation | -0.03 (success 25 % at 2.0M) | -0.24 |

Reading: on Crucible's continuous, nonlinear, delayed mechanisms the same real-trajectory learner learns steadily
within the training families (from far below idle to just below idle, with an objective-success rate that reaches
and passes the scripted experimenter's 17 % — it succeeds more often but loses more on the tasks it fails), but
it does not transfer to held-out mechanism families (-0.31, below idle; the scripted experimenter scores +0.19
there). This matches Crucible's own findings for recurrent PPO (below idle) and supports the ServiceLab reading:
undirected numerical RL from scratch acquires family-specific competence slowly and does not yet acquire a
transferable way to experiment with an unfamiliar mechanism.

## For the other workstreams

* (2026-12-01) ServiceLab rewards a systematic experimentation *procedure* that frozen Ornith does not follow
  (N0): a policy-RL signal on ServiceLab has ~27 points of first-attempt headroom over frozen Ornith and ~20 points
  over Ornith + memory in a lifetime.
* (2026-12-01) Learners started from scratch on numerical observations (AMAGO, 1M steps) reach 8-16 % on unseen
  worlds versus Ornith's 47 % (N1); representation and memory were not the limiting factors. Do not expect a
  from-scratch numerical policy to supply better ServiceLab trajectories for policy RL soon; Ornith-centred
  combinations (N5) are the near-term source.
* (2026-12-01) **Usable now by the policy-RL workstream:** a value head on frozen Ornith's contextual state
  (`n5/critic_full/critic.pt`, `ornith_critic.OrnithCritic`; input = last-prompt-token hidden states at layers
  12 / 20 / 28 / 32 of the native ServiceLab prompt, candidates scored by action-text embedding) trained on real
  returns from training worlds raises realised return on unseen worlds by +0.030 (p 0.0001, two seeds) when used as
  a one-step improvement of Ornith's candidate prior. It is a calibrated-enough advantage signal to try as an RL
  baseline / advantage estimator or as a reward-shaping critic for Ornith's acting policy; its value fit is weak
  (R^2 ~0.1), so use it for ranking, not absolute values. Ornith's middle layers (12) carry the episode's belief
  state almost perfectly (N5a), which makes them a good input for any learned head on Ornith.
* (2026-12-01) Experience records: N5 writes every Ornith decision (with the full candidate distribution and the
  behaviour probabilities) to the common `ExperienceStore`, under
  `$CAM_NUM_HOME/experiments/n5/*/experience.sqlite`; these are usable as on- or off-policy data by the RL workstream.
