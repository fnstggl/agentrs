"""Live attempt 5: does a CAM-on-Ornith checkpoint (OC's final agent checkpoint) warm-start the live configuration
in lifetime mode? Beyond the launcher's preflight (sha256 + backbone name), this builds the live learner's agent from
configs/ornith_live.yaml with the current code (the GPU lock held for the build only), compares the complete
architecture signature (credit.checkpoint.warm_signature_check: refused differences = problems) and performs the
lifetime warm start itself (agent.init_from), reporting what loaded, what started fresh and what was dropped.

    .venv_ornith/bin/python ornith_warm_check.py CHECKPOINT OUT.json [CONFIG]"""
import json
import os
import sys
import tempfile
import time

os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def main(ck: str, out: str, config: str) -> int:
    from cam_live.agent import CamLiveAgent
    from cam_live.config import CamLiveConfig
    from cam_live.credit.checkpoint import resolve_warm_source, warm_signature_check
    from cam_live.runtime.gpu_cycle import GpuLease
    res = {"checkpoint": os.path.abspath(ck), "config": os.path.abspath(config), "python": sys.executable,
           "code": os.environ.get("CAM_LIVE_EVAL_COMMIT", "")}
    src = resolve_warm_source(ck)
    res["source"] = {"kind": src.kind, "checkpoint_id": src.checkpoint_id, "source_run": src.source_run,
                     "store": src.store_path(), "backbone": (src.arch_signature.get("backbone") or {}).get("name")}
    lease = GpuLease(hold_s=840)
    lease.acquire()
    t0 = time.time()
    try:
        cfg = CamLiveConfig.load(config)
        cfg.device = "cuda"
        with tempfile.TemporaryDirectory(dir=os.environ.get("CAM_LIVE_HOME")) as d:
            agent = CamLiveAgent(cfg, d)
            problems, notes, heads = warm_signature_check(src.arch_signature, dict(agent.model.arch_signature()))
            res["signature"] = {"problems": problems, "notes": notes, "heads": heads}
            if not problems:
                rep = agent.init_from(ck, "lifetime")
                res["init_from"] = json.loads(json.dumps(rep, default=str))
            res["seconds"] = round(time.time() - t0, 1)
            agent.close()
    finally:
        lease.release()
    res["ok"] = not res["signature"]["problems"] and "init_from" in res
    json.dump(res, open(out, "w"), indent=1, default=str)
    print(json.dumps({k: res[k] for k in ("ok", "source", "signature")}, default=str)[:3000])
    return 0 if res["ok"] else 3


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2],
                  sys.argv[3] if len(sys.argv) > 3 else "/workspace/camlive/cam_live/configs/ornith_live.yaml"))
