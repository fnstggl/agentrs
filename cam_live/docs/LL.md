# LL — lifetime learning: warm start, arms A-E, transfer protocol

Amendments 2026-11-29b §3E / §5 and 2026-11-29c §6 / §7. Before LL, every run and objective started from fresh
weights. `cam-live resume` refuses stopped runs, and `agent.load` into a new run fails the outcome-ledger head check.

## 1. Warm start (`credit/checkpoint.py` "warm start (LL)", `agent.CamLiveAgent.init_from`)

| mode | carried | the new run's own (fresh) |
|---|---|---|
| `lifetime` | all weights + buffers (incl. R_psi's lifetime context); optimizer states (learner groups, reward_meta); learner counters / LR schedule / slow-step trust region; meta-learner calibration (mixer, gate, selection, validity tests, placebos, u_ema, meta optimizer); agent calibration (backbone prior, execution, pooled novelty, lifetime count, LA's `la` state); credit-estimator selection; outcome scaler; imagination calibration; goal-free calibration and fast state; retention replay (anchors + the records they need, copied into the new store) | experience store, outcome ledger, prediction / experiment registries, pending outcomes, meta events and batches, predictor cache, objective fast beliefs (reset to the learned prior), PS state, RNG, run records |
| `weights` (arm E) | all weights + buffers; R_psi's lifetime context is reset | everything else: no optimizer state, calibration (LA starts from its prior), schedules, written memory, replay, fast or temporary adaptive state, ledger, records |

The rule for what stays behind: anything keyed by ids of the source run's records, ledger entries, queries,
predictions or experiments, or anything describing its objective. The tables are `LIFETIME_KEYS`, `LIFETIME_CLEAR` and
`WARM_START_CONTENTS`. A new lifetime-level statistic is added there. A learner provider with retention-replay
state can travel with it: it sets `carries_lifetime = True` and lists its records in `state_dict()["record_ids"]` or
in `lifetime_record_ids()`.

* **The lifetime survives code improvements.** When the new architecture is a superset, every matching tensor loads
  and the added modules keep their fresh initial values. A superset here means:
  * added heads, modules or options, such as EU's consequence and horizon heads or LA's state;
  * the backbone, its layout, d_sem and the core are unchanged.

  In lifetime mode, optimizer state for the added parameters starts fresh, and a new provider's state starts fresh.
  Recorded in provenance:
  * the number of tensors loaded;
  * the initialised and dropped modules (`init_from.tensors`);
  * every signature difference (`signature_notes`).

  Refused before anything is loaded, with each mismatch named:
  * a changed value of `WARM_GUARDED`: the backbone's identity or layout (name, revision, hidden, layers, vocab, tap
    or bridge layers), d_sem, or a core setting;
  * a head that is now a different module type;
  * an existing tensor whose shape changed.

  `--init-allow PATH` accepts a named difference anyway.
* **Another backbone (Ornith-1.5-9B) needs a migration, not a warm start.** Nothing neural transfers safely, for
  three reasons:
  * the core's input is the backbone's semantic features (taps x hidden = d_sem), which have another width and
    meaning;
  * the core, heads and R_psi read latents whose meaning would change with them;
  * the LoRA adapters and the latent bridge belong to one backbone.

  What a migration could keep:
  * the experience records. They keep their text, so they can be re-encoded with the new backbone and replayed, with
    the old model's predictions as distillation targets while the old backbone is still available;
  * the environment-level statistics: the outcome scaler, pooled novelty and outcome-family levels.

  What it could try: fitting a projection from the new d_sem to the old one on paired encodings of the stored items,
  so that the old core runs on projected features while it is fine-tuned. This is untested and not built. LA's
  reliability statistics describe the old model's predictions and would restart.
* Provenance (mode, source checkpoint, the sha256 of its manifest, source run, lineage of earlier warm starts) is
  written to run.json `init_from`, `learner/init_from.json`, the state of every checkpoint, and every manifest
  (`init_from`, plus `parent` = "<ckpt> (<mode> warm start)").
* A self-check at start compares every tensor, and in lifetime mode every optimizer moment, with the source. The
  result is in `init_from.json` (`tensors_at_start`, `optimizer_tensors_at_start`).

Commands (`--preflight-only` also resolves and verifies the warm-start source, and copies nothing):

    cam-live run --task T.yaml --init-from <ckpt | run dir | weights export> --init-mode lifetime|weights [--init-allow P]
    bash cam_live/tools/launch_live.sh [--accept-ephemeral-storage] --init-from RUN --init-mode lifetime TASK HOURS ...
    python -m cam_live.eval.competence run --arm C ... --init-from CKPT --init-mode weights

`cam-live run` verifies the source and refuses a backbone it was not trained with. It then makes the run's private
copy in `<run>/init` (lifetime: the complete checkpoint, plus a store holding only the retention records; weights: a
weights-only export). The original is only read. In a separated run the copy is owned by the learner uid. The
learner process applies the warm start whenever the runtime has no checkpoint of its own yet. That covers the first
start and a restart before the first commit. After that, the run resumes from its own checkpoints.

**Decision-0 inputs (LA's finding, fixed).** A weights-mode agent once got a different decision-0 prompt from a
fresh agent: same length, different hash, shifted π0. Nothing from the source run is carried into the prompt. The
cause was the tool list, which was ordered by the trainable policy head (S-6b). Acquired weights re-ranked the same
tools, and this ungated path bypassed LA's calibration: the Discord-trained policy re-ranked the workshop tools and
lowered prior quality from 0.15 to 0.05-0.10. Now:
* `agent.proposer_policy_order` defaults to false (environment order), and fresh and weights-mode prompts are
  byte-identical (tested with `competence.pair_check`). True remains an experiment (`eval.arms --policy-order`).
* `inputs_sha256` hashes the tools in the environment's order. The prompt's own tool order is kept as `prompt_tools`,
  `prompt_inputs_sha256` and `prompt_order`. The arms table reports `prompt_policy_order`, the share of re-ordered
  prompts.
* LA's to build later: a gated version, in which the order follows the policy only once LA has validated the
  reliability of the policy head.
* In lifetime mode the decision-0 prompt is identical too: the new run's own records are empty. What differs is
  selection, through the carried calibration (backbone prior, execution, LA's `la`, novelty pool) and, when the
  option is on, the policy's tool order.

## 2. Arms (`eval/arms.py`, `eval/competence.py` arms C / D, `ARM_SETS`)

A = frozen backbone; B = competence `Bp` (globally gated backbone_prior); C = `calibrated_residual` (LA); D = C +
`la.experiments` (rate 0.1); E = `--e-base` (default C) from acquired weights only, against Ef = the same arm fresh;
`--control` adds `<base>nl` = learning disabled, same tools / context / written memory.

    python -m cam_live.eval.arms run --arms A,B,C,D,E --plan SW:rle,MECH:7,PLANWEB:staging --seeds 0-2 --root R \
        --init-from CKPT [--control] [--cpu] [-- <competence run options>]
    python -m cam_live.eval.arms table R

All arms of a run share the plan, seeds, ports, k, decision budgets, PYTHONHASHSEED and blank paired computers (BB's
`--paired`). The decision-0 prompt hashes of all CAM arms of a seed must agree (`competence.pair_check`, inputs).
A seed that fails is reported unpaired and left out of the contrasts. Measures per arm and paired contrasts over
(seed, objective):
* verified achievement and value, plus competence's behaviour measures;
* prediction quality: resolved predictions by class (goal, consequence, tool success), and binary Brier against a
  running-frequency baseline;
* EU's `cq_*` / `hz_*` / `sens_*` read-outs of the chosen candidate, as recorded;
* influence: TV distance to the backbone prior, how often the argmax changed, LA's alpha / KL / experiment share;
* achievement by position in the plan.

## 3. Transfer protocol (`eval/transfer.py protocol`)

    python -m cam_live.eval.transfer protocol --train SW:rle,MECH:7,CU:record_item --test PLANWEB:staging,WEBFACT:3 \
        --seeds 0-2 --root R [--train-arm C]

Each seed's training run lives through TRAIN and saves its checkpoint. Then E (that checkpoint, weights only) and Ef
(fresh) run TEST, whose families must not occur in TRAIN. The command is refused otherwise. The report is in
`R/transfer_protocol.json`.

## 4. Measured (2026-11-29)

* Tests (CPU, tiny backbone + debug core): `tests/credit/test_ll_warm_start.py` (5) and `tests/eval/test_ll_arms.py`
  (7) pass. Regression on the working tree: tests/credit 161 passed / 9 skipped; tests/runtime 289 passed / 10
  skipped; tests/eval (+ test_bb_pairing) 60 passed / 1 skipped.
* Full size, weights mode. Attempt 4's `ckpt_00000093` (read only) into a new run: `cam-live run --task
  tasks/lab_staging.yaml --inproc --foreground --max-iterations 6 --init-from .../ckpt_00000093 --init-mode weights`.
  The signature matched with no notes, and 511 of 511 tensors were loaded. Every tensor equals the source except
  R_psi's lifetime state / steps, which are reset by design. The staged export's group hashes equal the source
  manifest's for all 5 groups. The run made 6 decisions with its own ledger (6 entries) and 2 learning updates
  (m0.0 -> m2.0). Its checkpoints carry `init_from` (weights, ckpt_00000093, manifest sha256 77cb1253...).
  Run directory: `runs/cam_live/ll/fullsize/weights`.
* Full size, lifetime mode. The same source and task with `--init-mode lifetime`:
  * 511 of 511 tensors and 1044 of 1044 optimizer moments are equal to the source;
  * the learner's model version continues (m27.3 -> m29.3) and the lifetime index continues (1);
  * the run has its own ledger (6 entries), made 6 decisions and passed the head check.

  The first attempt failed on the GPU with "RNG state must be a torch.ByteTensor", because the retention
  generator's state had been mapped to cuda. Fixed. Run directory: `runs/cam_live/ll/fullsize/lifetime`.
* Full size, superset. Attempt 4 predates EU's consequence head; the configuration enables `consequence` (heads
  +predict_consequence), lifetime mode:
  * all 511 pre-existing tensors are equal, and so are the 1044 optimizer moments;
  * the 22 consequence tensors start fresh, recorded in provenance as `initialised_fresh`;
  * 4 decisions ran.

  Run directory: `runs/cam_live/ll/fullsize/superset_lifetime`.
* Live launch dry run (nothing started): `cam-live run --task tasks/discord_100_planning.yaml --preflight-only
  --accept-ephemeral-storage --init-from runs/cam_live/live/discord-100-planning-20261128T223555Z --init-mode
  lifetime`. The run directory resolves to `ckpt_00000093`, which is verified and on the matching backbone
  (Qwen/Qwen3-4B). The live preflight items that need the running services are listed, as they are for any
  standalone preflight; the supervisor checks them at launch. `launch_live.sh` passes
  `--init-from/--init-mode` (and `--accept-ephemeral-storage`) to `cam-live run` in any order. That was checked on
  its option loop.
* Transfer protocol, CPU plumbing smoke (`--train SW:rle --test MECH:7 --seeds 0 --decisions 3 --cpu`): train ->
  checkpoint -> E (316 tensors, weights only) and Ef. Decision-0 inputs of E and Ef are identical (pair check ok).
  The E - Ef contrast was computed over 1 unit. This checks the plumbing only and says nothing about transfer.
  `runs/cam_live/ll/cpu_transfer/transfer_protocol.json`.
* All arms, CPU plumbing run: `eval.arms run --arms A,B,C,D,E --control --eu-consequence --plan MECH:7 --seeds 0
  --decisions 3 --cpu`. E starts from the CPU-trained checkpoint, which has no consequence head, so it also
  exercises the superset load.
  * Decision-0 prompt hashes of B, C, D, E, Ef and Cnl are identical (pair check ok). The harness causes no G4L-6
    divergence.
  * A made 0 decisions on CPU: the tiny random backbone cannot write a valid action. At full size A works (BB's
    runs).
  * EU's `cq_*` fields and the history-cut gain are recorded for every CAM arm.

  `runs/cam_live/ll/cpu_arms/arms.md`.
* Transfer protocol, full-size smoke: `--train SW:rle --test MECH:7 --seeds 0 --decisions 3`, arm C, about 18 min wall
  including the waits for the lock.
  * The pipeline ran end to end: training saved its checkpoint, then E (511 tensors, weights only; only R_psi's
    lifetime state / steps differ) and Ef ran on MECH, which was held out.
  * Decision-0 inputs of E and Ef are identical (pair check ok).
  * Neither arm achieved MECH: executable rate 0.67 / 0.67, goal NLL 0.724 / 0.719, TV to the prior 0.0009 / 0.0010.
  * The training objective was solved at decision 1 and made no learning update, so E's weights differ from Ef's
    initialisation only by that run. This shows plumbing only and does not measure transfer.

  `runs/cam_live/ll/full_transfer/transfer_protocol.json`. The GPU budget is then held. The real A-E / transfer run
  starts when LA's and EU's mechanisms show a beneficial signal.
