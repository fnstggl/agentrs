# CAM Numerical — numerical experiential intelligence, repository-first (branch `feat/cam-numerical`)

Status: **experimental, in progress** (started 2026-12-01). Results: `RESULTS.md`. Upstream provenance and the two
code audits: `UPSTREAM.md`. Coordination with the strategic-RL workstream: `COORDINATION.md`.

## 1. Question

Can established numerical RL / world-model implementations, given the right representation, learning signal and
amount of experience, acquire transferable strategic competence from experience — and does it add to what CAM
Reuse's linguistic consolidation already gives Ornith? CAM Reuse's Path B (ARROW) said "not at this scale"; this
workstream determines *why*, with matched controls, before building anything larger.

## 2. Relation to the other branches

Branches from `feat/cam-reuse` at `67563b43e` (the R6 head; its learning state is indexed on `backup/cam-reuse`).
CAM Reuse and CAM Live code is imported in place (`cam_reuse/src`, `cam_live/{src,scripts}` on `sys.path`), never
copied or modified. All state of this workstream is under `$CAM_NUM_HOME` (default `/workspace/cam-num`): upstream
clones, per-learner venvs, data restored from CAM Reuse's release assets (sha256-verified), experiments, logs.

## 3. Diagnosis of the Path B failure (what was confounded, what the audits found)

1. **Memory, not compression, is the first suspect.** Success on an unseen ServiceLab world needs a belief over the
   whole 20-decision episode (which variants failed, what the documentation listed, whether the acceptance reading
   moved). Path B's RSSM was trained on 16-step windows from a zero state and its actor learned in imagination from
   4-step contexts (audit 1, `UPSTREAM.md`). The ridge probe that recovered prerequisites from the 128-d PCA (CAM Reuse
   R3) tested single texts, not the episode belief.
2. **Imagined value had no anchor to reality**: no continuation weighting of imagined states, no slow critic, no value
   loss on replayed real returns — DreamerV3 has all three; their absence explains imagined returns of 1.46 / 2.1 > 1.
3. **The task is learnable from the visible information.** An observation-only scripted experimenter (evaluation
   reference, never a learner) reaches 74 % on a first attempt in unseen worlds and 97-98 % when it keeps what it
   learned across a world's objectives (8,000 objectives: 74.2 % / 96.5 %), vs frozen Ornith 47 %, Ornith with
   grounded memory 78 %, Path B ~3 %, uniform 3.5 % (`RESULTS.md` N0). Path B's failure is therefore not evidence that
   the knowledge is only acquirable linguistically.
4. Remaining confounds tested directly: representation (PCA vs full vs parsed vs identity-only vs none), history
   (Transformer vs feed-forward), experience quantity (learning curves to 1M+ steps), imagination vs real
   trajectories, pretrained access (Ornith representations; Ornith-in-context baselines).

## 4. Experimental program (prioritised; each stage gated on the previous one's evidence)

| stage | question | learner (upstream) | status |
|---|---|---|---|
| N0 | how much is achievable from visible information; reference points | uniform, scripted experimenter (evaluation only) | done |
| N1 | does a real-trajectory, long-context learner acquire transferable discovery strategy; which representation; does history / lifetime context matter; learning curve vs experience | AMAGO (unmodified) + table encoder | wave 1 done (learns, far below Ornith; representation and memory not the bottleneck); N1c (4x updates) running |
| N1b | semantic action heads (actions scored by representation) | AMAGO + `heads.py` | negative in this form (collapse) |
| N2 | does imagination add (sample efficiency, transfer) once real-trajectory learning works; a *faithful* DreamerV3 vs ARROW | dreamerv3-torch (unmodified) | adapter runs; deferred (GPU contention) |
| N3 | MuZero-style search over learned latent dynamics; equal-compute comparison | LightZero UniZero (installed, ctree built) | gated on a learner with useful values (spec section 8) |
| N4 | contextual token-level Ornith representations | Ornith hidden states (N5 uses them) | folded into N5 |
| N5 | integration with Ornith: numerical critic on Ornith's contextual state, one-step improvement of Ornith's candidate prior | `ornith_scorer.py`, `ornith_critic.py` | **positive, replicated** on unseen worlds (2 seeds pooled): return +0.030 (p 0.0001, 14 / 16 worlds), progress +0.015 (p 0.0008); achieved +6.6 pts (p 0.06) |
| N6 | a second environment family with continuous, nonlinear, probabilistic hidden mechanisms | AMAGO on Crucible 4.0 `MechVecEnv` | done: learns within training families (-1.28 -> -0.07, success 17 %), no transfer to held-out families (-0.31 vs scripted +0.19) |
| N7 | persistence and transfer: one learner across environments, weights-only lifetime checkpoints vs fresh | best of N1-N6 | queued |

**Working hypothesis after N0-N1 (to be tested by N5 / N3).** The from-scratch learners fail at exploration and at
binding observed consequences to actions, not at representation: ServiceLab's successful procedure is rarely
reached by undirected exploration (uniform: 3.5 %), and once reached the sparse reward must teach a 32-way action
choice per state. Ornith already explores sensibly (47 %). The AlphaGo-style division of labour — a pretrained
policy prior that proposes, a value learned from experience that evaluates, and later search that combines them —
is the natural numerical + Ornith architecture; N5 tests its first two parts with real returns only.

Evaluation everywhere: CAM Reuse's unseen worlds 0-15 (Path B and frozen Ornith have records there), all 8 features
(4 trained, 4 held-out), LC's measures (achievement, realised discounted return gamma 0.9, chosen-progress oracle —
evaluation only), paired by world. Training: worlds 100-355 (Path B's) with the 4 train features unless stated.

## 5. Components

* `src/cam_numerical/reps.py` — matched representation tables (`pca`, `full`, `parsed`, `random`, `none`).
* `src/cam_numerical/envs/servicelab_meta.py` — ServiceLab as a gymnasium meta-RL environment (lifetimes of k
  objective attempts in one hidden world; observation = table row ids; records with evaluation-only oracle data).
* `src/cam_numerical/amago_ext/encoders.py` — AMAGO `TstepEncoder` over a frozen table + trainable projection.
* `src/cam_numerical/baselines.py` — uniform and scripted references.
* `scripts/train_amago_servicelab.py`, `scripts/launch_n1.sh`, `scripts/run_isolated.sh` (credential-free launcher).

## 6. Durable backups

GitHub release assets on fnstggl/agentrs (`scripts/backup_state.py`, CAM Reuse's format), indexed on branch
`backup/cam-numerical`:

| release | content | size | restore check |
|---|---|---:|---|
| `ckpt-camnum-n5-ornith-critic-20261201-082323` | N5: Ornith collection with hidden states + experience store, critic, probes, consequence models, selection / final evaluation records and stores; reps v2; Ornith demonstrations | 399 MB | downloaded, sha256 OK |
| `ckpt-camnum-amago-runs-w1-n1b-n1c-n1d-n6-20261201-083446` | AMAGO runs N1, N1b, N1c k1, N1d, N6: configs, evaluation records, logs, final weights | 521 MB | uploaded parts sha256-verified |

Not backed up (regenerable from the pinned code and configs): optimizer states, per-evaluation weight histories,
replay buffers. Runs still in progress are backed up when they finish.

## 7. Running

```bash
export CAM_NUM_HOME=/workspace/cam-num
cam_numerical/scripts/run_isolated.sh amago cam_numerical/scripts/train_amago_servicelab.py \
    --rep full --k 1 --env_steps 1000000 --out $CAM_NUM_HOME/experiments/n1/k1_full_tf
cam_numerical/scripts/launch_n1.sh                                    # the whole N1 wave
(cd cam_numerical/src && python -m cam_numerical.baselines --worlds 0-15 --seeds 4)
```
