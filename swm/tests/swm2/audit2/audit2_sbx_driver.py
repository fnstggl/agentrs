"""Audit round 2, item 7 driver: runs INSIDE the VM (scripts/vm/run.sh python tests/swm2/audit2/audit2_sbx_driver.py
<mode> [arg]). Starts the escaped payload through the real skill path (sandbox_exec.run_sandboxed, backend nsbox)
and prints one JSON object: the run's fields plus this process's peak RSS (MB)."""
import json
import os
import resource
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit2_sbx_payload import skill_source  # noqa: E402

from swm2.sandbox.skills import Broker, SkillLimits  # noqa: E402
from swm2.skills.sandbox_exec import run_sandboxed  # noqa: E402


def main() -> int:
    mode = sys.argv[1]
    arg = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    wall = float(os.environ.get("AUDIT2_WALL", "20"))
    executed = []

    def execute(action, args):
        executed.append(action)
        return True, "ok"
    broker = Broker(execute, allowed_actions=["granted"], max_actions=5)
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    t0 = time.monotonic()
    run = run_sandboxed({"atk": skill_source(mode, arg)}, "atk", {}, broker, backend="nsbox",
                        limits=SkillLimits(wall_s=wall))
    rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    log_bytes = len(json.dumps(run.actions, default=str))
    out = {"mode": mode, "ok": run.ok, "claimed_ok": run.claimed_ok, "exit_code": run.exit_code,
           "timed_out": run.timed_out, "error_type": run.error_type, "error": run.error[:300],
           "violations": [v[:120] for v in run.violations][:5], "n_violations": len(run.violations),
           "backend": run.backend, "elapsed_s": round(time.monotonic() - t0, 2),
           "parent_peak_rss_mb_before": round(rss0, 1), "parent_peak_rss_mb_after": round(rss1, 1),
           "broker_log_entries": len(run.actions), "broker_log_json_bytes": log_bytes,
           "executed": executed, "stderr_tail_len": len(run.stderr_tail),
           "result": run.result if mode == "probe" else (run.result if not isinstance(run.result, str) else run.result[:80])}
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
