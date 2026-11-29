from types import SimpleNamespace
import collections, cam_live
assert "scratchpad/G4/ops/cam_live/src" in cam_live.__file__
from cam_live.agent import CamLiveAgent
from cam_live.predict.policy import PriorResidualCalibration
class Fake:
    _refresh_prior_calibration = CamLiveAgent._refresh_prior_calibration
f = Fake()
recs = {f"e{i}": SimpleNamespace(decision=SimpleNamespace(diagnostics={"selection": {"prior_residual": {"z_bb_chosen": 0.1, "z_cam_chosen": 0.2}}})) for i in range(1000)}
f.store = SimpleNamespace(get=lambda i: recs.get(i))
f.decider = SimpleNamespace(prior_calibration=PriorResidualCalibration())
f.counters = collections.Counter()
f.prior_pending = list(recs)            # 1000 queued backbone_prior decisions (record_result cap is 1024), none final yet
f._refresh_prior_calibration()
print("pending after one refresh with no final y:", len(f.prior_pending), "oldest kept:", f.prior_pending[0])
# the oldest one now becomes final: it can no longer enter the calibration
recs["e0"].decision.diagnostics["reward_signals"] = {"verified_progress_delta": 1.0}
n = f._refresh_prior_calibration()
print("e0 final afterwards -> observations added:", n, "calibration n =", len(f.decider.prior_calibration))
