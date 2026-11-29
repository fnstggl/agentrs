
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
