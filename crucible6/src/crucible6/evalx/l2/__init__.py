"""L2 evaluator (contract v4 7.2; D6-72 ruling 1: WS-N, evaluator role): prediction queries on forks of sealed worlds
near the target mechanism's gate, the discriminating filter, batched P scoring, the I metric, baseline predictors and
the isolation boundary. Built WITHOUT reference to any particular learner: a predictor is anything with
``predict(LearnerQueryBatch) -> probs [B, A, V, V, C, n_bins]`` (the PL.predict output); a fork-generating policy is
anything with ``act(t, obs, first)``.

    spec        the registered query design (horizons, plan library, cells, channels, near-gate tolerance, floor)
    gate        EVALUATOR-SIDE critical values of the target's condition at a cell; near-the-gate test
    rollout     declared evaluator policies (random, identifiability lab, supplied actor); learner observations
    queries     forks, queries, ground truth (ref.step, true params) and the discriminating filter (identify)
    isolation   LearnerQueryBatch (the only predictor input), answer checks, evaluator-private outputs
    store       the training-pool transition store format (WS-EL produces it) and a builder
    predictors  learner adapter, uniform, persistence, marginal (plain / conditional), episodic k-NN
    scoring     batched P: primary P_primary (per-entry, discriminating entries of the lab source; D6-74
                ruling 4), query-level discriminating and unfiltered P reported
    intake      I (agent-credited target-reaction energy per agent-episode, attributed by events)
    protocol    declared primary P, primary query set, gating / reported controls of P and I, decision template
    stats       hierarchical bootstrap (seeds x worlds), Holm within each metric, >= 4 of 5 per-seed rule; P and I
    sealed      sealed SAME / NOVEL-PARAM pools: split salts before training, seed salt after; verified loading
    jailed      predictor calls served by a jailed learner role (iso.launcher)

Every module except `store`, `predictors`, `stats`, `protocol` and `isolation.make_batch`'s output reads hidden params
or sealed material and is evaluator-only: its outputs (gate records, channels, truth, alternatives' bins, verdicts)
never reach a predictor or a learner-readable path.
"""
from .spec import DEFAULT_SPEC, Plan, QuerySpec, plan_library, registered_cells

__all__ = ["DEFAULT_SPEC", "Plan", "QuerySpec", "plan_library", "registered_cells"]
