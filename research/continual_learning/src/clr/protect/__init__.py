"""RES-F Components E and F: protected computations (closure manifests, immutable banks, write masks, fail-closed
serving, fresh-process persistence) and constrained nonlinear learning (transactional projected updates).

Modules: closure (ClosureManifest, Verdict), bank (ImmutableBank, WriteMask, CommittedState, TorchCommitGuard),
guard (ProtectedComputation, verify_fresh_process, lineage ledger), demo (a read path covering every §17 element),
constrained (SiteProtector, TransactionalLearner), learners (evalx factory)."""
from .bank import CommittedState, ImmutableBank, TorchCommitGuard, WriteMask, WriteViolation  # noqa: F401
from .closure import ClosureError, ClosureManifest, Verdict  # noqa: F401
from .guard import ProtectedComputation, verify_fresh_process  # noqa: F401
