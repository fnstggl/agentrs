"""clr.icl — Ideal Continual Learner (Peng, Giampouras & Vidal, ICML 2023): paper-exact reproductions (paper.py),
incremental null-space learning and rank-driven representation expansion as clr Learners (learners.py), the paper's
relaxed learner (relaxed.py), encoders and ICL-specific streams. See results/icl/REPORT.md."""
from .encoders import ProductEncoder, encoder_from_config
from .learners import ICLLearner, ProjectionLearner
from .paper import (BrandISVD, DualCPCA, EvronProjection, ICLMatrixFactorization, ICLRegression, ICLRegressionSpan,
                    TolConfig, ogd_task, oja_step)
from .relaxed import RelaxedICLLearner

__all__ = ["BrandISVD", "DualCPCA", "EvronProjection", "ICLLearner", "ICLMatrixFactorization", "ICLRegression",
           "ICLRegressionSpan", "ProductEncoder", "ProjectionLearner", "RelaxedICLLearner", "TolConfig",
           "encoder_from_config", "ogd_task", "oja_step"]
