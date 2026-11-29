import os, sys, tempfile
os.environ["OMP_NUM_THREADS"] = "4"
sys.path.insert(0, "/workspace/camlive/cam_live/src")
import torch
from cam_live.config import CamLiveConfig
from cam_live.nn.model import build_model
from cam_live.credit import checkpoint as C
torch.manual_seed(0)
m = build_model(CamLiveConfig.debug())
m.register_head("probe", torch.nn.Linear(m.d_model, 3))
w = C.collect_weights(m)
print({g: (len(d), sum(t.numel() for t in d.values())) for g, d in w.items()})
ts = m.trainable_state()
print(len(ts), sum(len(d) for d in w.values()), sorted(set(ts) - {n for d in w.values() for n in d})[:5])
print(m.group_hashes())
d = tempfile.mkdtemp()
st = C.capture_state(m, {})
info = C.save_checkpoint(d, st)
torch.manual_seed(1)
m2 = build_model(CamLiveConfig.debug())
try:
    C.load_weights(m2, C.load_checkpoint(d).weights, strict=True)
except C.CheckpointMismatch as e:
    print("strict mismatch as expected:", e.report.summary()[:200])
m2.register_head("probe", torch.nn.Linear(m2.d_model, 3))
rep = C.restore_state(C.load_checkpoint(d), m2, {}, strict=True, rng=False)
print("clean", rep["weights"].clean, rep["arch_signature_differences"], m2.group_hashes() == m.group_hashes())
