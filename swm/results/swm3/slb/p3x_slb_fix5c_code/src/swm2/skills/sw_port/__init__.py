"""swm2.skills.sw_port -- SkillWeaver's explore -> practice -> refine loop on the AutomationBench skills path.

Learned skills collect NATURAL cross-instance L2 evidence from a development practice pool and reach execute with
NO change to the admission bar (``admission.admit``, ``record.L2_MIN_INSTANCES``, ``record.route_for`` and
``routing.route`` are used as they are).

Three evidence classes, kept apart (``evidence``):

* ``natural``           -- executor episodes without a skill on development tasks (stream and practice pool):
                           the ONLY class that counts toward L2;
* ``reattempt_outcome`` -- a stream task re-run with a candidate skill, with the protocol's outcome bit:
                           diagnostic, feeds refine, never L2;
* ``practice_judged``   -- SkillWeaver synthetic practice (builder-proposed task / arguments, builder judge):
                           discovery (coverage) and refine only; NEVER counts toward L2 and never admits anything.

Modules: ``practice`` (the loop, ``SWLoop``), ``clients`` (builder / executor split, budget knobs, run guard),
``evidence`` (classes, stores, the hash-chained evidence log), ``prompts`` / ``_vendor_prompts`` (upstream prompts,
verbatim, and their declared adaptations), ``sw_synth`` (SkillWeaver synthesizer behind a flag, and refine),
``lift`` (the unchanged ladder on natural evidence; lifting admitted_L1 skills), ``inputgate`` / ``proposer`` /
``regress`` (CUAWright ports), ``reattempt`` (candidate-skill plugin for stream re-attempts). Attribution: NOTICE.

No module here imports or calls a grader, reads hidden simulator state or sees evaluation answers.
"""
from .clients import Clients, GuardedLLM, LoggedExecutor, RunGuard, SWBudget, TaskBudgetExceeded, make_clients
from .evidence import (COUNTS_TOWARD_L2, EVIDENCE_CLASSES, NATURAL, PRACTICE, REATTEMPT, ClassedStore,
                       EvidenceClassError, SWEvidenceLog, check_l2_cases)
from .inputgate import material_gate
from .lift import ladder, propose_synthesized
from .practice import PRACTICE_HOLD, SWConfig, SWLoop
from .proposer import FillArgProposer
from .reattempt import CandidateSkillPlugin
from .regress import replay_after_update
from .sw_synth import sw_refine, sw_synthesize

__all__ = ["SWLoop", "SWConfig", "SWBudget", "RunGuard", "Clients", "GuardedLLM", "LoggedExecutor", "make_clients",
           "TaskBudgetExceeded", "NATURAL", "PRACTICE", "REATTEMPT", "EVIDENCE_CLASSES", "COUNTS_TOWARD_L2",
           "ClassedStore", "SWEvidenceLog", "EvidenceClassError", "check_l2_cases", "material_gate", "ladder",
           "propose_synthesized", "FillArgProposer", "CandidateSkillPlugin", "replay_after_update", "sw_synthesize",
           "sw_refine", "PRACTICE_HOLD"]
