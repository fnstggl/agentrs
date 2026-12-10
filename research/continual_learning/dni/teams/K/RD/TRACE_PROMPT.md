# Critic trace: prompt received verbatim (PROTOCOLS §E.5)

Critic: team K, target team RD. Same-family critic (same model family as the author; not an operator-supplied external
reviewer). The response is `CRITIQUE.md` in this folder. Scripts are in `scripts/`. Their numerical outputs are quoted
in CRITIQUE.md.

---

You are an independent scientific critic (team K) in the CLR lab's DNI workstream. Read `/workspace/agentrs-wt-clr/research/continual_learning/dni/AGENT_PREAMBLE.md` and obey its safety rules (you may run small analysis or test scripts of at most 2 minutes on CPU 103 only; never modify another team's files). Write only in `dni/teams/K/RD/`. Protocol: `.claude/skills/continual-intelligence-research/PROTOCOLS.md` §D-E.

Target: Team RD's theory, architectures and evidence. Primary artefacts — read these, not anyone's summary:
- `dni/teams/RD/THEORY.md` (claims RD-1 … RD-5)
- `dni/teams/RD/PROPOSAL_RD*.md`, `dni/teams/RD/SYNTHESIS.md`
- code `dni/teams/RD/rdlib.py`, `run_e1.py`, `run_e3.py`, `run_e4.py`, `test_rdlib.py`
- run records in `dni/lab/LOG.jsonl` (team "RD")
- streams `dni/lab/streams.py`

Write `dni/teams/K/RD/CRITIQUE.md` with four separate sections:
1. **Kill argument:** the single strongest argument against the transported-head / immutable-family programme.
2. **Prior art:** which theorems or methods already exist — feature-drift compensation, backward-compatible representations, RLS with changing regressors, sufficient-statistic transport. Name works with arXiv id or DOI checked, or state the verifiable delta.
3. **Validity audit:**
   - Check each theorem RD-1..RD-5 for correctness: assumptions, edge cases, whether the stated "iff" really holds. Try to construct counterexamples, and run the existing tests.
   - Check the experiments for leakage, unfair baselines (replay budget in bytes, an equal-compute joint reference), and whether the "oracle" is what it claims.
   - Recompute 2-3 load-bearing numbers from raw records.
4. **Simplest explanation:** for the transported head's gain (0.270 vs stale 0.096) and the rising held-out probe.

End with a ranked list of objections and the cheapest resolving experiment for each. Be hostile about vagueness. Do not rewrite anything. Label your verdict "same-family critic". Final report ≤ 250 words, including a per-theorem verdict (correct / correct with conditions / wrong).
