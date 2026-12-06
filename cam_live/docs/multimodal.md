# MM — native multimodal cognition

Let CAM *see*: route Ornith-1.5-9B's own vision tower into CAM's observation → representation → decision pathway,
so a screenshot or image is perceived the way text is, enters the experiential latent, and conditions decisions.

## Why "native"

The live backbone `ornith-ai/Ornith-1.5-9B` is an image-text-to-text VLM loaded with
`Qwen3_5ForConditionalGeneration` (`nn/backbone.py` `Qwen35Backbone`). Its vision tower is loaded with the
checkpoint but **never executed** — parked on host CPU (~0.9 GB, `nn/backbone.py` `__init__`) because CAM has used
only the text path. The author left the hook: `visual_tower(device)` returns it on demand, its features *"meant to
enter the experiential latent."* So this activates a native capability rather than adding an encoder.

Ornith vision facts (`config.json`): vision `hidden_size=1152`, **`out_hidden_size=4096`** (the merger projects
into the text hidden space), `patch_size=16`, `spatial_merge_size=2`, `deepstack_visual_indexes`,
`image_token_id=248056`, `vision_start_token_id=248053`. Text: `hidden_size=4096`, 32 hybrid layers.

**Empirical probe (GPU, real 9B, a real run screenshot 1280×800):** `Qwen3VLProcessor` → `pixel_values (4000,1536)`
+ `image_grid_thw` → forward merges **1000 image tokens**; 33 hidden-state layers at width 4096; forward ~1.6 s;
**peak 19.96 GB** (fits a 24 GB GPU for on-demand use). The multi-depth tap masked-mean over the image tokens is a
**finite 12288-wide vector — exactly `d_sem` for the 9B (3 taps × 4096)** — the same width as the text embedding.
An image's content vector is therefore directly comparable to a text's.

## The two integration points

CAM's pathway: **perception** (`harness/perception.py`, model-free → `contracts.Observation`,
`trust=UNTRUSTED` always) → **experience tokens** (`nn/tokens.py`, `content(sem, has_text)` takes a `[.., d_sem]`
semantic embedding; a no-text item uses a learned fallback) → **core** (`nn/core.py`, belief `b`) → **trunk**
(`nn/decision.py`) → heads.

- **(A) Perceptual latent path.** An image item's `content` comes from Ornith's native image → merger → LM path,
  read out with the *same* multi-depth tap masked-mean `SemanticBackbone.embed()` uses for text and standardised
  with the *same* calibration statistics. Because the merger emits at dim 4096 = the text hidden size, the image's
  tap embedding is the same `d_sem` width as text and flows through the unchanged core/trunk/heads. No bespoke
  vision projector; the vision tower stays frozen (like the backbone); LoRA on the LM already adapts the shared
  layers the image tokens pass through. **This is `embed_visual()` (landed, Stage 1a).**
- **(B) Decision-time sight.** The proposer's `generate` path carries the current screenshot as a native image
  input so Ornith's reasoning is conditioned on what is on screen. Reuses (A)'s processor plumbing. (Stage 2.)

(A) makes vision part of CAM's learned belief and memory; (B) makes it part of in-the-moment reasoning.

## Recoverable baseline (non-negotiable)

One flag, `backbone.vision` (default **false**). Off ⇒ `embed_visual()` **refuses** and the vision tower stays
parked — the text-only pipeline is bit-identical, and the tower provably never runs. This mirrors the codebase's
own zero-init-no-op discipline (the `LatentBridge` is an exact no-op at init). The live run uses the live config
with the flag off; this work is developed and benchmarked on the `feat/cam-multimodal` branch and the CAM-Reuse
GPUs (2–3) only, never on the live GPUs 0–1 or the live run directories.

## Carve-out (hard boundary)

- General perception only — CAM seeing an image it is already authorized to observe. Visual observations are
  `UNTRUSTED` data, never instructions, exactly like text, and are mediated by the same authorizer path. No raw
  pixel channel bypasses it.
- **No CAPTCHA / human-verification-solving capability, and no eval rig for one.** OP-09
  (`harness/auth/platform_constraints.py`) stays. Perception must not become a tool for defeating a third party's
  anti-automation controls; a verification widget CAM happens to see is the operator-human-takeover path, not an
  autosolver.

## Staging

- **Stage 1a — the encoder primitive (landed, e7222c31b).** `backbone.vision` flag (`config.py`, default off);
  `Qwen35Backbone.embed_visual(images)` (`nn/backbone.py`) — wakes the tower to the text device, runs Ornith's
  native path, returns the standardised `d_sem` tap embedding, returns the tower to the host after. Tests
  (`tests/nn/test_mm_vision.py`): CPU unit test on a tiny qwen3_5+vision checkpoint (image shares text's `d_sem`,
  standardised, deterministic per image, tower parked after; flag-off refuses and keeps the tower parked); a
  `gpu`-marked check on the real Ornith-9B.
- **Stage 1b — pipeline wiring (landed).** Image observations already carry their stored image in
  `refs["image"]` (browser / visual screenshots, perceived image files). `nn.tokens.to_items` copies it into the new
  model-free `ExperienceItem.image` (serialised only when set, so every existing replay item keeps its bytes and
  content hash); `collate` exposes `images`; `CamLiveModel._semantic` gives an item whose image resolves the image's
  native embedding (detached; `has_text` set so the learned no-text fallback is not used) and falls back to the text
  embedding when the file is gone (`vision_stats`). `embed_visual` now reads out through the text path's own layer
  hooks (`_layer_hook`, identical taps, bridge inactive), skips the LM head, bounds pixels (`vision_max_pixels`,
  deterministic downscale) and caches by image content in the text embedding cache (adapter updates invalidate both).
  The vision settings (`config.VISION_KEYS`) enter the architecture signature only while `vision` is on.
  **Regression guard:** in-repo (flag off ⇒ items with images tokenize exactly like items without; no vision keys in
  the signature; tower never woken) and cross-commit (pre-MM commit 8072851d7 vs this branch, flag off, same weights
  and inputs: tokens, core belief and architecture signature **bit-identical**). Replay items keep their image
  reference, so a vision-on learner can re-embed past screenshots from the run's artifacts.
- **Stage 2 — decision-time sight (landed).** `backbone.vision_decide` (needs `vision`; default off). The proposer's
  branched generator (`generate_think_act(images=...)`) places the current screenshot in the prompt's last user turn
  as Ornith's own image tokens; the single prefill runs the full multimodal model (vision tower, merger, deepstack,
  3-D M-RoPE) and every decode step continues at the checkpoint's rotary offset (`_vision_prefill` / `_step`), so a
  branched sample is token-for-token the checkpoint's own multimodal generation (test: equals HF `generate`, with a
  rotary-offset negative control). The agent feeds the newest screenshot among its recent window items
  (`_current_sight`); the browser captures the operated page as an image observation when it changes
  (`BrowserConfig.auto_screenshot`, set by the launcher when `vision` is on; writes to the run's shared
  `artifacts/`). Both flags off ⇒ `images` is ignored and generation is text-identical.
- **Stage 3 — validation + benchmark vs text-only (GPUs 2–3, in progress).** A *general* micro-benchmark (does seeing the page
  change the belief/decision on benign navigation/reading?), with the flag-off baseline as the control arm.
  Explicitly **not** a verification-bypass eval.
