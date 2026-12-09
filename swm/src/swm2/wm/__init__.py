"""swm2.wm -- predictive, evidence-backed, revisable world model for tool/API environments (Phase II prototype).

Public API (see ``archaeology/P2_predictive_wm.md`` for the integration contract)::

    wm = WorldModel(proposers=[EnumerativeProposer()])       # LLM proposers are pluggable
    pred = wm.predict(query)                                  # -> Prediction (per target: value, dist, confidence,
                                                              #    abstained, hypothesis ids, evidence ids)
    report = wm.observe(transition)                           # score, surprise events, proposals, revision
    wm.amend(transition_id, {"reward": 1.0})                  # late feedback
    wm.experiment_scores(queries, target) / wm.propose_probes(query, target)
    wm.retrieve(query) / wm.render(hyps) / wm.schema(action)
    wm.save(dir) / WorldModel.load(dir)
    WMPlugin(wm)                                              # swm2.runtime plugin: L0 observe, notes, wm_predict

No module here makes network calls. Stdlib only.
"""
from .features import EpisodeState, classify_obs, mask_text
from .hypothesis import Hypothesis, Lit, ProgramError, program, rule
from .model import Evidence, ExperimentScore, ObservationReport, WMConfig, WorldModel
from .plugin import WMPlugin
from .proposers import EnumerativeProposer, LLMProposer, ScriptedProposer
from .records import Prediction, Query, SurpriseEvent, TargetPrediction, Transition

__all__ = ["EpisodeState", "classify_obs", "mask_text", "Hypothesis", "Lit", "ProgramError", "program", "rule",
           "Evidence", "ExperimentScore", "ObservationReport", "WMConfig", "WorldModel", "EnumerativeProposer",
           "LLMProposer", "ScriptedProposer", "Prediction", "Query", "SurpriseEvent", "TargetPrediction",
           "Transition", "WMPlugin"]
