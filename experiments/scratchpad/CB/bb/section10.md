
## 10. BB / Workstream A (2026-11-29): where the backbone fails, other backbones, the agent interface

Briefs: BB (master, ~03:00 UTC) and Workstream A of the operator redirection 2026-11-29b (sections 2, 4, 5, 7).
Code: b3e3c1c0, 5e1d3378, bcda6b64, 99966e79. Runs: `runs/cam_live/cb/bb/` (`chain.log`); evidence copied to
`docs/evidence/CB/bb/`. Scripts: `docs/evidence/CB/scripts/bb_offline.py`, `bb_live_table.py`, chains 11-21.

### 10.1 Pairing (G4L-6) — fixed
Decision-0 inputs differed between "paired" arms for five reasons, all removed under `competence --paired`: the arm
name was part of the objective id (in every prompt; CB3's EV1 / EV1-T PLANDOC prompts differed by it), MECH and CU
services listened on random ports (fixed: `--port-base 18480`), PYTHONHASHSEED was not fixed (required), a re-used
run directory was resumed by the runtime (fresh directory), and the interface surface of the previous objective's
computer was shown in the next objective's prompt (a MECH prompt showed the WEBFACT catalogue page; reset between
computers). `competence pair-check` asserts identical decision-0 prompt hashes and candidates, or for generators in
different formats the format-independent inputs hash. CPU check (two paired B' runs, different arm names):
identical decision-0 prompts and candidates on WEBFACT and MECH; they diverge at decision 1 (the policy-ranked tool
order). Also: CUDA out-of-memory on the shared GPU (other tenants' resident models) made the runtime sleep to the
objective's deadline (3 of 4 objectives of one run); now `OomGuard` waits and repeats the call, and objectives
with runtime errors are marked invalid. Under `python -I` (Nanbeige's reviewed remote code) PYTHONHASHSEED is
ignored; recorded per result (`hash_randomization`).

### 10.2 CB3 (Qwen3-4B thinking mode, BB's first arm)
EV1-T (thinking, 768-token budget, two-phase) vs CB2's EV1 (same flags, thinking off), seeds 0 / 1, MECH 8 +
PLANDOC 20 decisions (not strictly paired: the arm name was in the objective id and the MECH port differed):

| seed | objective | identical repeats EV1 → EV1-T | pages / links | notes | s/decision |
|---|---|---|---|---|---|
| 0 | MECH:7 | 1 → 0 | – | 0 → 0 | 17.8 → 69.7 |
| 0 | PLANDOC | 3 → 0 | 1 / 0 → 4 / 1 | 0 → 0 | 20.2 → 71.2 |
| 1 | MECH:8 | 0 → 1 | – | 0 → 1 | 17.8 → 57.8 |
| 1 | PLANDOC | 2 → 9 | 0 / 0 → 0 / 0 | 0 → 8 | 18.9 → 120.8 |

The reasoning uses the evidence and the agent's own records explicitly (811 / 851 evidence sentences in 28 / 27
calls; e.g. "the agent should avoid redundant queries, like repeating the same (x, y) pair, which might not yield
new data"; "Since the previous attempt to navigate to discord.com/community was denied due to missing permissions,
maybe the agent should first check the authorized destinations"), but the behavioural effect is not consistent:
seed 1 wrote the same "Requesting data permission 'member_list'" note 8 times after one refusal. Reasoning finished
within 768 tokens in 9 / 112 and 8 / 108 samples. Cost 3-6x per decision. Not a fix on its own.

### 10.3 What the proposer is given (question 1 a)
`docs/evidence/CB/bb/anatomy.json`, 6 decision-time prompts of a paired B' run (`keep_prompts`):

| prompt | tokens (window 8192) | tool list share of prompt | executor metric lines share of the observation | current page text | own records |
|---|---|---|---|---|---|
| MECH #1 | 2392 | 57 % (15 tools) | 75 % | – | 1 line |
| WEBFACT #1 | 3561 | 67 % (31 tools) | 60 % | not shown (6 link elements only) | 1 line |
| PLANDOC #1 / #3 / #6 | 5538 / 5848 / 6199 | 78 / 74 / 72 % (57 tools) | 37 / 30 / 0 % | not shown | 1 / 3 / 6 lines |

Nothing is cut by the window. The tool list dominates; the executors' bookkeeping statistics (p_success,
latency per modality) take most of the observation section; the readable text of the page the agent is on never
reaches the generator (its observation is skipped in favour of the element list), and the own records show 160
characters of what each action returned.

### 10.4 The same prompts offline: generators, context and generation variants (questions 1 b-d)
`bb_offline.py score` on the 6 prompts, 4 samples each, evaluation-only measures (fractions of proposed actions;
"placeholder" = an argument value that is a type name, `<...>` or example.com; "repeat" = an action already in the
own records):

| model / variant | s per prompt | valid | placeholder args | repeat own action | link follow | search | unauthorized URL |
|---|---|---|---|---|---|---|---|
| Qwen3-4B, CAM format (base) | 7.8 | 0.78 | 0.17 | 0.15 | 0.17 | 0 | 0.06 |
| Qwen3-4B, CAM format, thinking 768 | 72.1 | 0.85 | 0 | 0 | 0.09 | 0 | 0.06 |
| Qwen3-4B, **native tool-call format** | 8.0 | 0.83 | **0** | **0** | 0.04 | 0 | 0 |
| Qwen3-4B, native + thinking 768 | 62.7 | 0.83 | 0 | 0 | 0.17 | 0 | 0 |
| Qwen3-8B, CAM format | 15.3 | 0.82 | 0 | 0 | 0.08 | 0.19 | 0.25 |
| Qwen3-1.7B, CAM format | 14.1 | 0.61 | 0.01 | 0.06 | 0.14 | 0 | 0.03 |

Context variants on Qwen3-4B (no evidence lines, no metric lines, no page elements, own records summarised or
left out, plain-text sections instead of JSON-encoded lines, reversed tool order, temperature 0.3, Qwen's
recommended sampling) moved these fractions by at most ~0.1 and none removed both repeats and placeholders; no
variant except the 8B produced a search. Live, the CAM-format placeholders are what fails: the 4B wrote
`browser.click {"name": "string", "role": "string", "selector": "string", ...}` on WEBFACT (every click failed,
the part page was never reached).

### 10.5 Frozen backbones live, arm A (question 2)
Paired arm-A runs (the model writes every action itself; no CAM selection or learning), identical tools,
objectives and information (`eval/frozen.py`; decision-0 inputs hash compared by `pair-check --inputs-only`), one
sample per attempt, reasoning 512 tokens when on, answer 384 tokens; MECH:7 / CU / SW:rle / WEBFACT:0 8 decisions,
PLANDOC 12. Table: `docs/evidence/CB/bb/live_table.md` (`bb_live_table.py`).

LIVE_TABLE

### 10.6 Where the failure comes from (verdict so far)
VERDICT

### 10.7 Integrating a stronger backbone into the full CAM architecture (plan; behind `backbone.*`, Qwen3-4B stays default)
Measured shapes (meta-device instantiation of the pinned snapshots):

| | Qwen3-4B (now) | Ornith-1.5-9B | Nanbeige4.2-3B |
|---|---|---|---|
| layers / hidden | 36 / 2560 | 32 / 4096 (24 Gated DeltaNet + 8 full attention, every 4th) | 22 physical, looped twice / 3072 |
| params (text) | 4.0 B | 8.95 B text + 0.46 B vision | 4.17 B |
| d_sem (3 taps x hidden) | 7680 | 12288 | 9216 |
| LoRA targets, rank 32 | q_proj, v_proj x 36: 11.8 M | q_proj, v_proj x 8 + in_proj_qkv x 24: 13.9 M | q_proj, v_proj x 22 (applied in both loops): 9.4 M |
| latent bridge (6 hooked layers) | 4.92 M | 7.28 M | 5.70 M |
| experiential core (50m preset, sem_rank 384) | 50.95 M | ~52.7 M | ~51.5 M |
| total trainable (with reward 0.95 M, heads 6.34 M) | 74.96 M | ~81 M | ~74 M |
| GPU memory, full CAM (estimate) | 11-13 GB measured | ~24 GB (18.7 GB peak frozen measured) | ~13 GB |
| runtime | venv | `.venv_ornith` (fla kernels) | `.venv_nanbeige` (transformers 4.57.6) |

What the switch needs (nn/backbone.py is shared with EU: to be agreed before it is changed): a loader per model type
(qwen3_5: the conditional-generation checkpoint, text path `model.language_model`, `text_config` for layer counts;
remote code only from a reviewed pinned snapshot), LoRA target names per layer type, tap fractions over the actual
layer list, bridge hooks on the residual stream (valid for both layer types), the prefix-cached prior scorer
(predict/candidates.py, EU's area) on hybrid caches (transformers 5.24 crops linear-attention layers only after
`activate_past_recording()`), and re-calibration of the tap statistics. Existing Qwen3-4B checkpoints stay; their
d_sem-dependent parts (semantic projection, bridge, adapters, tap calibration) do not transfer and start fresh; the
experience records (text) are re-embedded; whether the rest of the core may be warm-started is LL's
`init_from --allow` decision, not assumed. Nanbeige under CAM would need CAM on transformers 4.57 or its model code
ported to 5.x.
