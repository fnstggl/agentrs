"""swm2.wm -- predictive, evidence-backed, revisable world model for tool/API environments (Phase II prototype).

Public API (see ``archaeology/P2_predictive_wm.md`` for the integration contract)::

    wm = WorldModel(proposers=[EnumerativeProposer()],       # LLM proposers are pluggable
                    is_read=adapter.is_read)                  # optional: the environment's read/write classifier
    pred = wm.predict(query)                                  # -> Prediction (per target: value, dist, confidence,
                                                              #    abstained, hypothesis ids, evidence ids)
    report = wm.observe(transition)                           # score, surprise events, proposals, revision
    wm.amend(transition_id, {"reward": 1.0})                  # late feedback
    wm.experiment_scores(queries, target) / wm.propose_probes(query, target)
    wm.retrieve(query) / wm.render(hyps) / wm.schema(action)
    wm.save(dir) / WorldModel.load(dir)                       # load restores calibration and re-scores everything
    wm.close()                                                # stops the program sandbox worker, if any
    WMPlugin(wm)                                              # swm2.runtime plugin: L0 observe, notes, wm_predict

Program hypotheses (LLM-written code) are validated here but run only in ``swm2.sandbox`` workers
(``swm2.wm.programs``). No module here makes network calls. Stdlib only.
"""
from .features import EpisodeState, classify_obs, mask_text
from .hypothesis import Hypothesis, Lit, ProgramError, program, rule
from .model import Evidence, ExperimentScore, ObservationReport, ReadClassifier, WMConfig, WorldModel
from .plugin import WMPlugin
from .programs import ProgramLimits, ProgramSandbox
from .proposers import EnumerativeProposer, LLMProposer, ScriptedProposer
from .records import Prediction, Query, SurpriseEvent, TargetPrediction, Transition

__all__ = ["EpisodeState", "classify_obs", "mask_text", "Hypothesis", "Lit", "ProgramError", "program", "rule",
           "Evidence", "ExperimentScore", "ObservationReport", "WMConfig", "WorldModel", "EnumerativeProposer",
           "LLMProposer", "ScriptedProposer", "Prediction", "Query", "SurpriseEvent", "TargetPrediction",
           "Transition", "WMPlugin", "ReadClassifier", "ProgramLimits", "ProgramSandbox"]
