# Critic brief received by team K for target D (verbatim, PROTOCOLS §E.5 trace)

You are an independent scientific critic and adversarial evaluator (team K) in the CLR lab's DNI workstream. Read `/workspace/agentrs-wt-clr/research/continual_learning/dni/AGENT_PREAMBLE.md` and obey its rules. Your CPU: 55 only (runs up to 30 CPU-minutes each, one at a time). Write only in `dni/teams/K/D/`; never modify Team D's files (Team D keeps working on CPU 54). Protocol: `.claude/skills/continual-intelligence-research/PROTOCOLS.md` §D-E.

Target: Team D's Tier-2 benchmark and its learner. Primary artefacts — read these, not anyone's summary:
- benchmark `dni/teams/D/tier2/` (t2tape.py, TIER2.md, harness.py, controls.py)
- learner `dni/teams/D/learner/egl.py`, `geometry.py`, and `dni/teams/D/run_t2.py`
- `dni/teams/D/PROPOSAL_D1.md`, `SYNTHESIS.md`, `FAILED.md`
- Team D's records in `dni/lab/LOG.jsonl`

The same team designed both the benchmark and the learner, and the learner's module class matches the generator. Your job is to find out whether the striking result (held-out depth-3 0.977 from 8 examples, every control ≤ 0.01) survives a fair fight.

Write `dni/teams/K/D/CRITIQUE.md` with four sections:
1. **Kill argument.**
2. **Prior art:** program synthesis / library learning, neural module networks, meta-learned compositional generalisation, ARC-style solvers. Use checked arXiv ids or DOIs, or state the verifiable delta.
3. **Validity audit:** leakage between training and held-out compositions, privileged information in the opaque context code or the curriculum, whether the controls got comparable inductive bias, data and compute, and a recomputation of 2-3 load-bearing numbers.
4. **Simplest explanation.**

Then build the STRONGEST NEURAL CONTROL you can within the budget — for example, a small transformer or other sequence model meta-trained across the TRAINING tasks to map (the task's 8 example tapes + a query tape) → output, i.e. in-context compositional inference, tested on the held-out compositions at matched data. Record it with `dni/lab/record.py` (team "K", hypothesis "H-C1"). If it closes most of the gap, that is the headline; if it cannot, say how hard you tried.

End with a ranked list of objections and the cheapest resolving experiment for each. Label your verdict "same-family critic". Final report ≤ 250 words.
