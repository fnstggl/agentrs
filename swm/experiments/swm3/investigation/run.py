"""One background worker: runs named jobs from a list, skips finished ones, keeps its output. Usage: run.py JOB [JOB ...]   (jobs are defined in jobs.py)."""
import os
import sys
import time
import traceback

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

torch.set_num_threads(1)
import jobs  # noqa: E402
from swm2.investigation import meta as M  # noqa: E402

for name in sys.argv[1:]:
    if os.path.exists(os.path.join(M.RUNS, "done_" + name + ".json")):
        print("done already:", name, flush=True)
        continue
    t = time.time()
    try:
        fn, args = jobs.find(name)
        fn(**args)
        M.save("done_" + name, {"job": name, "seconds": round(time.time() - t, 1)})
        print("finished", name, round(time.time() - t), "s", flush=True)
    except Exception:
        print("FAILED", name, traceback.format_exc(), flush=True)
