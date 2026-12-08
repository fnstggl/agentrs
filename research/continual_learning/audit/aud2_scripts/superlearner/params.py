import sys
sys.path.insert(0, "/workspace/agentrs-wt-clr/superlearner/src")
from superlearner.cam7.config import small, base
from superlearner.cam7.model import Cam7Model
for name, c in (("small", small()), ("base", base())):
    m = Cam7Model(c)
    print("cam7", name, sum(p.numel() for p in m.parameters()))
try:
    from superlearner.unified.config import SCALES
    from superlearner.unified.models.unified import UnifiedModel
    for k, f in SCALES.items():
        m = UnifiedModel(f())
        print("cam61", k, sum(p.numel() for p in m.parameters()))
except Exception as e:
    print("cam61 err", type(e).__name__, e)
