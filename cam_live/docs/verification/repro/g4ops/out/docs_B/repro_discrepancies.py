import math, torch, cam_live
assert "scratchpad/G4/ops/cam_live/src" in cam_live.__file__
from cam_live.reward.metalearner import MetaConfig
from cam_live.reward.bootstrap import BootstrapReward

mc = MetaConfig()
print("D1 MetaConfig.utility default:", mc.utility, "(doc 9.2 line 691 says return_to_go)")
print("D2 MetaConfig.heldout_fraction:", mc.heldout_fraction, "promotion_rule:", mc.promotion_rule, "-> effective 0.0 (doc 9.2 line 689 says 25 %)")
print("D3 MetaConfig.estimator:", mc.estimator, "(doc 9.1 describes only the query-window episode)")
b = BootstrapReward(bound=4.0)
out = b(delta_v=torch.zeros(1, dtype=torch.float64), information_value=torch.ones(1, dtype=torch.float64))
print("D4 bootstrap with only IV=1 nat:", float(out.total[0]), "= 4 tanh(tanh(1)/4) =", 4 * math.tanh(math.tanh(1) / 4),
      "(doc 7.3 formula has no IV term -> would give 0)")
