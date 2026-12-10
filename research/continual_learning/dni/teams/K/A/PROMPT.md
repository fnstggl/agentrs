# Critic prompt (verbatim, PROTOCOLS §E.5 trace)

You are an independent scientific critic (team K) in the CLR lab's DNI workstream. Read `/workspace/agentrs-wt-clr/research/continual_learning/dni/AGENT_PREAMBLE.md` and obey its safety rules (you may run small analysis scripts of at most 2 minutes on CPU 103 only; never modify another team's files). Write only in `dni/teams/K/A/`. Protocol: `.claude/skills/continual-intelligence-research/PROTOCOLS.md` §D-E.

Target: Team A's architecture and evidence. Primary artefacts — read these, not anyone's summary:
- `dni/teams/A/PROPOSAL_A1.md`, `dni/teams/A/SYNTHESIS.md`
- code `dni/teams/A/alab.py`, `run.py`, `test_alab.py`
- run records in `dni/lab/LOG.jsonl` (team "A")
- the stream definitions `dni/lab/streams.py` and scorecard `dni/lab/scorecard.py`

Write `dni/teams/K/A/CRITIQUE.md` with four separate sections:
1. **Kill argument:** the single strongest argument that this architecture should be dropped from the programme.
2. **Prior art:** name the specific published works that already contain the mechanism (conformal / OOD-gated expansion, progressive nets, task-inference-by-OOD, etc.). A verdict of "already done" needs a named work, with arXiv id or DOI checked. Otherwise state the verifiable delta in one sentence.
3. **Validity audit:** check the code and records for leakage between dev streams, test-time use of task identity, phantom or self-normalised results, scope inflation, unfair baselines (equal active vs equal total parameters, replay budget in bytes, tuning effort), and whether "forgetting on unseen old inputs 0.002" is measured as claimed. Recompute 2-3 load-bearing numbers from raw records and say which you could not verify.
4. **Simplest explanation:** what trivial mechanism (memory, capacity, separability of permutation tasks, extra compute) produces the same result.

End with a ranked list of objections and, for each, the cheapest experiment that would resolve it. Be hostile about vagueness. Do not rewrite the proposal. Label your verdict "same-family critic". Final report ≤ 250 words.

The response is `CRITIQUE.md` in this folder; the scripts and their outputs (`audit_a.*`, `nc_route_*`) are the evidence it cites.
