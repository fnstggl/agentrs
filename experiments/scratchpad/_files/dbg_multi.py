import sys
sys.path.insert(0, 'cam_live/src'); sys.path.insert(0, 'cam_live/tests/runtime')
import tempfile, pathlib
import test_rt_multi as T
from cam_live.runtime.multi import *
tmp = pathlib.Path(tempfile.mkdtemp())
learner = T.RidgeLearner(); shared = SharedLearner(learner)
a, b = T._actor(tmp, "a", 11, 10000), T._actor(tmp, "b", 12, 20000)
multi = MultiActorRuntime([a, b], shared)
for i in range(400):
    rep = multi.step()
    if not rep: print('no reports at', i); break
print(multi.status())
print(a.runtime.status, a.runtime.status_reason, len(a.runtime.agent.samples), a.runtime.agent.calls, a.runtime.counters)
