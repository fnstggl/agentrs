import sys
sys.path.insert(0, "cam_live/src")
from cam_live.diagnostics.memstore import MemoryStore
from cam_live.predict import labdata as L
from cam_live.contracts import GoalStatus
import numpy as np
for target in (14, 20, 26):
    store = MemoryStore()
    lts = L.collect(store, range(60), 16, base=L.lab_config(target=target), immediate=False)
    print(target, np.mean([lt.verified.status == GoalStatus.ACHIEVED for lt in lts]), np.mean([lt.verified.value for lt in lts]))
