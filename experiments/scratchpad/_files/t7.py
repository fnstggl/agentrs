import sys, torch
sys.path.insert(0, "cam_live/src")
from cam_live.predict import dists as D
from cam_live.predict import calibration as C
import inspect
print(inspect.getsource(C.score_predictions)[:2600])
print(D.Categorical(torch.log(torch.tensor([0.2,0.3,0.5], dtype=torch.float64))).to_record())
