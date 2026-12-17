"""GML-CRU: Generalizable Mechanism Learning on Crucible hidden-mechanism worlds (swm3 GML experiment 2/3).

Does an LLM agent with a library of verified, abstract, re-fittable mechanism schemas from earlier (training-split)
worlds learn an unfamiliar (validation-split) world faster than the identical agent without one? Modules:

  worlds        which worlds may be used (train / val; test refused), fixed exploration design, public records
  sandbox       namespace-sandboxed execution of model-written fit / predict programs (only `import math`)
  metrics       normalised prediction errors and persistence
  prompts       the prompt texts (identical for every arm but the library section)
  schemas       schema library, admission test (origin + unseen sibling), grounding, consolidation
  agent         one episode: prequential model, model calls at fixed ticks
  experimenter  EXPERIMENTER SIDE: probe, metrics, control score with crucible's private evaluator
  runner        episode / training-step orchestration
  stats         paired bootstrap and sign test
  llm           guarded Haiku client (group sub-cap) and a $0 scripted client
"""
