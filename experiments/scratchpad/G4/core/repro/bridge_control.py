"""G4-core (bridge_control.py, derived from live_probe.py): noise floor of the bridge measurement. Original header:

G4-core: two measurements on a live run's final checkpoint with the real configuration (Qwen3-4B + 50m core),
inside the shared GPU lock, on COPIES of the run's checkpoint and learner directory (nothing of the run is written):

1. G3-act's context sensitivity (``docs/verification/repro/g3act/iv_sensitivity.py``'s ``measure``): relative change of
   the later beliefs when one decision's items are removed from the context, against the change between consecutive
   decisions; NLL change when only the newest 3 items are kept. Re-checks PS's F1 / F2 (docs/PS.md section 7) on the
   live run they were first used in (attempt 4: F1 + lr_experiential 1e-4, fresh agent).
2. The latent bridge's influence on the CB prior (``predict.candidates.action_prior_scores``, the prior of rule
   backbone_prior) at the run's final weights: for a spread of recorded decisions, the backbone's preference over the
   decision's recorded candidates read with the decision's own belief b_t, with another decision's belief b_s, and
   with no latent. The prompt is rebuilt with the agent's proposer from the decision's operations (bare descriptors)
   and its newest context items (the real prompt is not recorded): the size of the bridge's effect, not the
   decision's exact prior.

    CAM_LIVE_GPU_LOCK=... PYTHONPATH=<copy>/cam_live/src python live_probe.py --config C --checkpoint K \
        --learner-dir L --objective-from <run>/decisions.jsonl --home H --out O.json
"""
import argparse
import json
import math
import os
import shutil
import sys
import tempfile
import threading
import time

import torch


def softmax(xs):
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    s = sum(e)
    return [v / s for v in e]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--learner-dir", required=True)
    ap.add_argument("--objective-from", required=True)
    ap.add_argument("--g3act-dir", required=True)
    ap.add_argument("--home", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-n", type=int, default=40)
    ap.add_argument("--budget-s", type=float, default=300.0)
    ap.add_argument("--bridge-records", type=int, default=10)
    ap.add_argument("--dry", action="store_true", help="CPU plumbing check: debug model, no lock, no checkpoint")
    a = ap.parse_args()
    sys.path.insert(0, a.g3act_dir)
    from cam_live.agent import CamLiveAgent
    from cam_live.config import CamLiveConfig
    from cam_live.contracts import SimClock, ToolDescriptor
    from cam_live.learning_api import encode_decisions
    from cam_live.nn.gpu import gpu_lock
    from cam_live.predict.candidates import action_prior_scores
    objective = json.loads(open(a.objective_from).readline())["data"].get("objective", "")
    cfg = CamLiveConfig.debug() if a.dry else CamLiveConfig.load(a.config)
    d = cfg.to_dict()
    d["home"] = a.home
    cfg = CamLiveConfig.from_dict(d)
    rdir = tempfile.mkdtemp(prefix="g4core-live-", dir=a.home)
    adir = os.path.join(rdir, "learner")
    os.makedirs(adir)
    for f in os.listdir(a.learner_dir):
        if f in ("runtime.key", "promoted") or f.endswith(".lock"):
            continue
        p = os.path.join(a.learner_dir, f)
        (shutil.copytree if os.path.isdir(p) else shutil.copy2)(p, os.path.join(adir, f))
    res = {"checkpoint": a.checkpoint, "config": a.config}
    t_wait = time.time()
    import contextlib
    with (contextlib.nullcontext() if a.dry else gpu_lock(timeout_s=3600.0)):
        res["lock_wait_s"] = time.time() - t_wait
        t_in = time.time()
        print("gpu lock acquired", flush=True)
        wd = threading.Timer(780.0, lambda: (print("watchdog: 13 min in the lock, exiting", flush=True), os._exit(3)))
        wd.daemon = True
        wd.start()
        agent = CamLiveAgent(cfg, rdir, clock=SimClock())
        try:
            agent.meta.load_state_dict = lambda sd: None
            if not a.dry:
                agent.load(a.checkpoint)
            res["restored"] = json.loads(json.dumps(getattr(agent, "restore_report", {}), default=str))
            recs = sorted(agent.store.all(), key=lambda r: r.seq)
            res["records"] = len(recs)
            print("restored; records", len(recs), "load s", time.time() - t_in, flush=True)
            res["records"] = len(recs)
            # ---- bridge noise floor (G4-core control of live_probe.py's measurement 2) ----
            model = agent.model
            model.eval()
            bbk = model.backbone
            done = [r for r in recs if r.result is not None and r.decision is not None
                    and len(r.decision.candidates or []) >= 2]
            step = max(1, len(done) // max(1, a.bridge_records))
            pick = done[::step][:a.bridge_records]
            with torch.no_grad():
                B = encode_decisions(model, agent.store, pick, grad=False).b.float()
            gen = torch.Generator().manual_seed(0)
            br = []
            outs = [x.out.weight for x in bbk.bridge.xattn]
            saved = [w.detach().clone() for w in outs]
            for k, r in enumerate(pick):
                if time.time() - t_in > 690:
                    break
                acts = [c.action for c in r.decision.candidates]
                ops = list(dict.fromkeys(x.operation for x in acts))
                tools = [ToolDescriptor(name=o, modality=acts[[x.operation for x in acts].index(o)].modality,
                                        description="") for o in ops]
                items = agent.store.items(list(r.context_item_refs or [])[-6:])
                digest = "\n".join((it.text or "")[:400] for it in items)
                prompt = agent.proposer.prompt(tools, digest, objective, 2)
                b = B[k][None]
                noise = torch.randn(b.shape, generator=gen).to(b.device, b.dtype)
                b_eps = b + 1e-3 * b.norm() * noise / noise.norm()
                other = B[(k + len(pick) // 2) % len(pick)][None]
                sc = lambda lat: [x["prior"] for x in action_prior_scores(model, prompt, acts, latent=lat)]  # noqa
                with torch.no_grad():
                    s1, s2, se, so, s0 = sc(b), sc(b), sc(b_eps), sc(other), sc(None)
                    for w in outs:
                        w.zero_()
                    bbk.mark_adapters_updated() if hasattr(bbk, "mark_adapters_updated") else None
                    sz = sc(b)
                    for w, w0 in zip(outs, saved):
                        w.copy_(w0)
                    bbk.mark_adapters_updated() if hasattr(bbk, "mark_adapters_updated") else None
                    s1b = sc(b)
                def d(x, y):
                    px, py = softmax(x), softmax(y)
                    return {"max_abs": max(abs(u - v) for u, v in zip(x, y)),
                            "tv": 0.5 * sum(abs(u - v) for u, v in zip(px, py)),
                            "argmax_same": max(range(len(px)), key=lambda i: px[i]) == max(range(len(py)), key=lambda i: py[i])}
                row = {"seq": r.seq, "n": len(acts), "belief_rel_diff_other": float((b - other).norm() / b.norm()),
                       "repeat": d(s1, s2), "eps_1e-3": d(s1, se), "other_belief": d(s1, so), "no_latent": d(s1, s0),
                       "zeroed_out_vs_no_latent": d(sz, s0), "own_vs_zeroed_out": d(s1, sz), "restored_repeat": d(s1, s1b)}
                br.append(row)
                print(json.dumps(row), flush=True)
            res["bridge_control"] = br
            res["seconds_in_lock"] = time.time() - t_in
        finally:
            agent.close()
            del agent
            torch.cuda.empty_cache()
    json.dump(res, open(a.out, "w"), indent=1, default=str)
    shutil.rmtree(rdir, ignore_errors=True)
    print("done", a.out, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    main()
