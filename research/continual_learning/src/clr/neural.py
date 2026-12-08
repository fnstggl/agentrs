"""Neural continual-learning baselines (IMPL-N). Torch-CPU learners implementing clr.core.Learner, all sharing one
configurable MLP backbone (clr.neural_base.MLP). Import from here:

    from clr.neural import make, REGISTRY, FineTune, EWC, GPM, ...

Implementation modules:
  neural_base         MLP, optimisers (incl. AdamGnT), buffers, persistence, diagnostics, NeuralLearner
  neural_basic        FineTune, Frozen (random / after-task-0), FrozenRetrieval (kNN), Joint (stores all data)
  neural_replay       Replay (reservoir ER), MIR, DERpp, CLEARSup
  neural_constrained  EWC (online), SI, AGEM, GEM, OGD (grad|disp), GPM (grad|disp)
  neural_expand       PNN (oracle task id at test), Experts (task-agnostic Gaussian router)
  neural_plastic      ContinualBackprop, ReDo, ShrinkPerturb

Setting compatibility (what each learner needs to be meaningful):
  task-free (no boundaries, no ids): FineTune, Frozen-random, FrozenRetrieval, Replay, MIR, DERpp, CLEARSup,
      ContinualBackprop, ReDo, ShrinkPerturb(step); boundary-based ones via pseudo_boundary_every=N.
  boundaries: EWC, SI, AGEM, GEM, OGD, GPM, Joint, Experts, Frozen-after-t0, ShrinkPerturb(boundary).
  oracle task id at test: PNN (otherwise its newest column predicts; never report PNN outside ORACLE as PNN).
"""
from __future__ import annotations

from typing import Callable

from .core import Stream
from .neural_base import (AdamGnT, MLP, NeuralLearner, ReservoirBuffer, TaskMemory, effective_rank,
                          feature_diagnostics, set_threads, stable_rank_delta)
from .neural_basic import FineTune, Frozen, FrozenRetrieval, Joint
from .neural_constrained import AGEM, EWC, GEM, GPM, OGD, SI, gem_project, gpm_update_basis
from .neural_expand import PNN, Experts
from .neural_plastic import ContinualBackprop, ReDo, ShrinkPerturb
from .neural_replay import MIR, CLEARSup, DERpp, Replay

REGISTRY: dict[str, Callable[..., NeuralLearner]] = {
    "finetune": FineTune,
    "frozen": lambda *a, **k: Frozen(*a, train_first_task=False, **k),
    "frozen_t0": lambda *a, **k: Frozen(*a, train_first_task=True, **k),
    "frozen_knn": FrozenRetrieval,
    "joint": Joint,
    "replay": Replay,
    "mir": MIR,
    "derpp": DERpp,
    "clear_sup": CLEARSup,
    "ewc": EWC,
    "si": SI,
    "agem": AGEM,
    "gem": GEM,
    "ogd_grad": lambda *a, **k: OGD(*a, proj="grad", **k),
    "ogd_disp": lambda *a, **k: OGD(*a, proj="disp", **k),
    "ogd_both": lambda *a, **k: OGD(*a, proj="both", **k),
    "gpm_grad": lambda *a, **k: GPM(*a, proj="grad", **k),
    "gpm_disp": lambda *a, **k: GPM(*a, proj="disp", **k),
    "gpm_both": lambda *a, **k: GPM(*a, proj="both", **k),
    "pnn": PNN,
    "experts": Experts,
    "cbp": ContinualBackprop,
    "redo": ReDo,
    "snp": ShrinkPerturb,
}


def make(key: str, stream: Stream, **kw) -> NeuralLearner:
    """Build a registered learner sized for `stream` (in_dim, out_dim, kind)."""
    return REGISTRY[key](stream.in_dim, stream.out_dim, stream.kind, **kw)


__all__ = ["AGEM", "AdamGnT", "CLEARSup", "ContinualBackprop", "DERpp", "EWC", "Experts", "FineTune", "Frozen",
           "FrozenRetrieval", "GEM", "GPM", "Joint", "MIR", "MLP", "NeuralLearner", "OGD", "PNN", "REGISTRY", "ReDo",
           "Replay", "ReservoirBuffer", "SI", "ShrinkPerturb", "TaskMemory", "effective_rank", "feature_diagnostics",
           "gem_project", "gpm_update_basis", "make", "set_threads", "stable_rank_delta"]
