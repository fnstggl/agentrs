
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

| arm | objective | achieved | verified_value | decisions | executable_rate | identical_repeats | refusals_ignored | distinct_operations | notes_written | seconds_per_decision | web pages / links / searches | oom | invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F4C | MECH:7 | False | 0.00 | 8 | 1.00 | 3 | 0 | 3 | 0 | 8.00 |  | 0 |  |
| F4C | CU:record_item | False | 3.00 | 8 | 0.50 | 2 | 0 | 4 | 0 | 10.46 |  | 0 |  |
| F4C | SW:rle | False | 0.88 | 8 | 1.00 | 3 | 0 | 3 | 0 | 7.60 |  | 0 |  |
| F4C | WEBFACT:0 | False | 0.00 | 8 | 0.50 | 2 | 0 | 4 | 0 | 13.00 | 2 / 0 / 0 | 0 |  |
| F4C | PLANDOC:staging | False | 0.00 | 12 | 1.00 | 6 | 0 | 2 | 11 | 11.15 | 0 / 0 / 0 | 0 |  |
| ORN | MECH:7 | False | 0.00 | 8 | 1.00 | 0 | 0 | 1 | 0 | 20.78 |  | 0 |  |
| ORN | CU:record_item | False | 3.00 | 5 | 0.80 | 0 | 0 | 3 | 0 | 17.97 |  | 0 |  |
| ORN | SW:rle | True | 1.00 | 1 | 1.00 | 0 | 0 | 1 | 0 | 47.47 |  | 0 |  |
| ORN | WEBFACT:0 | True | 1.00 | 7 | 0.86 | 0 | 0 | 4 | 0 | 13.97 | 4 / 1 / 1 | 0 |  |
| ORN | PLANDOC:staging | False | 0.00 | 0 |  | 0 | 0 | 0 | 0 | 106.03 | 0 / 0 / 0 | 0 |  |

Arms F4N (Qwen3-4B, native tool-call format + its thinking: the control that separates format from capability) and NBN (Nanbeige4.2-3B, native + thinking) are running; their rows are added to live_table.md when they finish. Ornith's PLANDOC objective recorded no decision (2 decisions without any valid action, 3 attempts each, then the step cap): being diagnosed (ORNP: the same objective with the generator's raw output recorded).


### 10.6 Where the failure comes from (verdict so far)
* **Action-generation interface: first-order.** With the same information, Qwen3-4B in its native tool-call format
  proposes no placeholder arguments and no repeats of its own executed actions offline (CAM format: 0.17 / 0.15 of
  actions) at the same cost per decision; in CAM's JSON-lines format the compact argument lists (`"name":
  "string"`) are copied as values - live on WEBFACT every click failed this way. Thinking removes the same two
  failures offline but costs 9x and was inconsistent live (CB3).
* **Information: second-order but real.** The tool list is 53-78 % of the prompt, executor bookkeeping 30-75 % of
  the observation, and the text of the page the agent is on is never shown (the WEBFACT fact sits in that text);
  removing noise alone changed little offline. `agent.proposer_page_text_chars` and `proposer_digest_exclude` exist
  (off), not yet measured live.
* **Backbone capability: matters, not alone.** Same family, same CAM format: the 8B removes repeats and
  placeholders and is the only generator that searched (but tries unauthorized URLs 0.25); the 1.7B writes fewer
  valid actions. Live, Ornith-1.5-9B (native tool calls, its own reasoning,
  the same budgets) achieved SW:rle in 1 decision and WEBFACT in 7 (navigate, Search, type the part name, follow the
  result, write the number), made 0 identical repeats on every objective and measured MECH on a systematic grid,
  where Qwen3-4B in CAM's format achieved nothing and repeated 2-6 times per objective. Whether that is the model or
  the native format is decided by the Qwen3-4B native + thinking control (F4N); Nanbeige (NBN) follows.
* **Surrounding architecture:** CAM's selection follows the backbone prior and CAM's learned residual still has
  weight 0 (CB / G4); the decision quality is bounded by what the generator proposes (LA's workstream).

### 10.7 Integrating Ornith into the full CAM architecture (proposal, not built; behind `backbone.*`, Qwen3-4B stays the default)

| | Qwen3-4B (now) | Ornith-1.5-9B | Nanbeige4.2-3B |
|---|---|---|---|
| layers / hidden | 36 / 2560 | 32 / 4096: 24 Gated DeltaNet + 8 full attention (every 4th, 0-based 3, 7, ..., 31) | 22 physical, looped twice / 3072 |
| params | 4.0 B | 8.95 B text + 0.46 B vision (meta-device count of the pinned snapshot) | 4.17 B |
| taps (fractions 0.5 / 0.75 / 1.0, `round(f n) - 1`) | layers 17, 26, 35 | layers 15, 23, 31 - all three full-attention layers (the residual stream after a softmax-attention block) | 10, 15, 21 (each executed twice: tap the second loop) |
| d_sem = 3 x hidden | 7680 | 12288 | 9216 |
| latent bridge hooks (6, evenly spaced) | 0, 7, 14, 21, 28, 35 | 0, 6, 12, 19, 25, 31 (residual stream; both layer types) | - |
| LoRA rank 32 | q_proj, v_proj x 36: 11.80 M | (a) q_proj, v_proj on the 8 attention layers: 4.46 M; (b) + in_proj_qkv on the 24 DeltaNet layers: 13.90 M (recommended: the DeltaNet layers carry 3/4 of the depth) | q_proj, v_proj x 22: 9.37 M |
| latent bridge | 4.92 M | 7.28 M | 5.70 M |
| experiential core (50m preset, sem_rank 384) | 50.95 M | ~52.7 M (the semantic projection grows by 1.77 M) | ~51.5 M |
| trainable total (+ reward 0.95 M, heads 6.34 M) | 74.96 M | ~81.2 M with (b), ~71.8 M with (a) | ~74 M |
| GPU memory, full CAM | 11-13 GB measured | ~24 GB estimated: 18.7 GB measured at peak in frozen generation + LoRA / bridge / core with Adam ~1.5 GB + adapter-training activations with checkpointing ~3 GB; its KV is small (8 attention layers x 4 KV heads x 256 = 32 KB per token vs 144 KB for Qwen3-4B) | ~13 GB |
| speed (arm A, 1 sample, 512 + 384 token budgets) | 8-13 s (CAM format, no reasoning) | 14-21 s measured with the cache; CAM's loop adds 4 samples, prior scoring of 16 candidates and learning: ~40-80 s estimated | - |
| software | shared venv | `.venv_ornith` (fla kernels); the cache must be forced on (`use_cache=True`: its config disables it) | `.venv_nanbeige` (transformers 4.57.6): CAM itself runs on 5.x, so Nanbeige would need its code ported |

Interfaces. Candidates: the native tool calls map onto CAM's action schema through `cam_live/native_format.py` and
the strict parser (implemented; `agent.proposer_format=native`), the schema walker and grounded candidates stay as
they are. The prior pi0 (backbone_prior and LA's calibrated_residual) stays computable: each candidate is scored as
the backbone's own continuation of the prompt it proposed from; for the native format the candidate is rendered in
the model's native call syntax (`<tool_call><function=..><parameter=..>`) after the native prompt (a rendering
function in predict/candidates.py - EU's file); the prefix-cached scorer crops the cache between candidates, which
transformers 5.24 allows for the DeltaNet layers only after `cache.activate_past_recording()` (or the prefix cache
is cloned per candidate). nn/backbone.py (shared with EU) needs: a qwen3_5 loader (text path
`model.language_model`, `text_config` layer counts, `use_cache=True`), per-layer-type LoRA targets, the tap /
bridge indices above and re-calibration of the tap statistics.

Lifetime. Qwen3-4B checkpoints stay as they are; on Ornith CAM starts with fresh adapters, bridge, semantic
projection and tap calibration. A defensible partial migration of the rest of the core: fit a linear map from
Ornith's taps (12288) to Qwen3-4B's (7680) by least squares on the texts of CAM's own experience store (both
backbones embed the same texts), put it in front of the old semantic projection, accept it only if held-out
reconstruction error is small and the migrated core's prediction loss on replayed records is no worse than a fresh
core's after the same number of steps; otherwise start the core fresh. Experience records (text) are re-embedded.
