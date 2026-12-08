"""Sanity: does the faithful CAM research copy learn anything on one informative family? (dev seeds, not a result)"""
import os, sys, time, json
sys.path[:0] = [os.path.join(os.path.dirname(__file__), "..", "..", "common"),
                os.path.join(os.path.dirname(__file__), "..", "..", "..", "src")]
import numpy as np
from camrehab.envs import EnvConfig, Evaluator
from camrehab.harness import LearnerHandle
from camrehab.metrics import prediction_metrics

if __name__ == "__main__":
    conds = sys.argv[1].split(",")
    sched = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    ev = Evaluator(EnvConfig(), n_families=1, sealed_seed=101)
    for cond in conds:
        t0 = time.time()
        h = LearnerHandle("inproc", cond, {"seed": 0, "sched_cfg": sched})
        h.call("begin_run", {"run_id": "r1", "family": ev.labels[0]})
        line = []
        for blk in range(4):
            if blk:
                ev.run_block(h, 0, 40)
            e = ev.heldout_eval(h, 0, 32)
            pm = prediction_metrics(**{k: v for k, v in ev.prediction_eval(h, 0, 48).items()})
            line.append(f"[{blk*40}] succ {e['success']:.2f} nret {e['norm_return']:.2f} top1 {pm.get('within_top1')} "
                        f"rho {pm.get('within_spearman') and round(pm['within_spearman'],2)} verAUC {pm.get('ver_auroc') and round(pm['ver_auroc'],2)}")
        d = h.call("diagnostics")
        print(cond, f"{time.time()-t0:.0f}s", " | ".join(line), (d.get("counters") or {}).get("frequent"),
              "ref rand/oracle", round(e["ref_random_success"], 2), round(e["ref_oracle_success"], 2), flush=True)
