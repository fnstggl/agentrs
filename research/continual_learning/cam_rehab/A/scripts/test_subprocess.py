"""Check that the learner runs in a separate process and that the evaluator protocol works across the pipe."""
import os
import sys
import time

sys.path[:0] = [os.path.join(os.path.dirname(__file__), "..", "..", "common"),
                os.path.join(os.path.dirname(__file__), "..", "..", "..", "src")]
from camrehab.envs import EnvConfig, Evaluator  # noqa: E402
from camrehab.harness import LearnerHandle  # noqa: E402

if __name__ == "__main__":
    ev = Evaluator(EnvConfig(), n_families=1, sealed_seed=3)
    t0 = time.time()
    h = LearnerHandle("subprocess", "cam_live", {"seed": 0}, cpu=int(os.environ.get("CAMREHAB_CPU", "102")))
    h.call("begin_run", {"run_id": "r1", "family": ev.labels[0]})
    ev.run_block(h, 0, 10)
    print(h.call("diagnostics")["counters"], "calls", h.n_calls, f"{time.time() - t0:.1f}s", "learner pid", h.proc.pid,
          "evaluator pid", os.getpid())
    h.close()
