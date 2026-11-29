# PS — persistent internal representations (amendment item 3). Commit prefix `cam live [PS]`.
Rules: briefs/COMMON.md + briefs/AMEND_COMMON.md. Own: src/cam_live/nn/** (except nn/gpu.py), tests/nn/**, docs/PS.md,
docs/status/PS.json, docs/change_requests/PS.md.
Known state: KF-E04 — every caller passes state=None to the experiential core (nn/core.py forward(tokens, state));
continuity is the re-encoded context (<= 256 tokens) + FastBeliefState; MODEL_ARCHITECTURE.md §10.1; the core has
persistent slots (state_every). Determine whether the current design satisfies the spec's requirements (cite them). If
not, implement a persistent learned latent state that evolves across decisions (carried, checkpointed with the learner,
trained through the continual learner without truncation artefacts — define how gradients / credit flow through it),
compatible with existing checkpoints (new state initialised and reported). Evaluate with ablations whether it improves
learning, retention and understanding of unfamiliar situations (prediction NLL over experience, retention after
interference, held-out families) — debug scale for development, full-size for the final comparison. If it does not
help, report that honestly with the diagnosis. Agent-side state threading goes to ST as an exact diff.
