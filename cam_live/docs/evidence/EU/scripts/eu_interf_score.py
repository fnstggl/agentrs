"""EU adapter interference, step 2: score the captured prior inputs (eu_interf_capture.py) under adapter variants with
ONE real Qwen3-4B (under the shared GPU lock, resumable, <= --max-s per hold):

  base          LoRA B = 0 (the fresh adapter: an exact no-op), no bridge input
  <tag>:lora    the variant's LoRA, no bridge input
  <tag>:bridge  base LoRA, the variant's bridge reading the captured belief b
  <tag>:both    the variant's LoRA and bridge (what the agent ran for the captured variant)

usage: eu_interf_score.py OUT.json CAP.pkl[,CAP2.pkl] TAG=semantic_adapters.safetensors[,buffers.safetensors] ...
"""
import json
import os
import pickle
import sys
import time

import torch
from safetensors.torch import load_file


def rows_of(paths):
    out = []
    for p in paths:
        with open(p, "rb") as f:
            while True:
                try:
                    out.append(pickle.load(f))
                except EOFError:
                    break
    return out


def main():
    out_path, caps, variants = sys.argv[1], sys.argv[2].split(","), sys.argv[3:]
    max_s = float(os.environ.get("EU_MAX_S", "780"))
    rows = rows_of(caps)
    done = json.load(open(out_path)) if os.path.exists(out_path) else {"rows": []}
    have = {(r["objective_id"], r["n_decision"], r["i"]) for r in done["rows"]}
    todo = [(i, r) for i, r in enumerate(rows) if (r["objective_id"], r["n_decision"], i) not in have]
    print(f"{len(rows)} captured, {len(todo)} to score", flush=True)
    if not todo:
        return
    from cam_live.config import CamLiveConfig
    from cam_live.nn.gpu import gpu_lock
    from cam_live.nn.model import build_model
    from cam_live.predict.candidates import action_prior_scores
    cfg = CamLiveConfig.load()
    cfg.device = "cuda"
    with gpu_lock(timeout_s=7200):
        t0 = time.time()
        model = build_model(cfg)
        model.eval()
        bb = model.backbone
        named = dict(model.named_parameters())
        bufs = dict(model.named_buffers())
        lora_ids = {id(p) for p in bb.lora_parameters()}
        lora_names = [n for n, p in named.items() if id(p) in lora_ids]
        bridge_names = [n for n in named if n.startswith("backbone.bridge.")]
        base = {n: named[n].detach().clone() for n in lora_names + bridge_names}
        base_buf = {n: b.detach().clone() for n, b in bufs.items() if n.startswith("backbone.bridge.")}
        var = {}
        for v in variants:
            tag, _, files = v.partition("=")
            sa_path, _, buf_path = files.partition(",")
            sa = load_file(sa_path)
            bf = load_file(buf_path) if buf_path else {}
            missing = [n for n in lora_names + bridge_names if n not in sa]
            if missing:
                raise SystemExit(f"{tag}: {len(missing)} adapter tensors missing, e.g. {missing[:3]}")
            var[tag] = ({n: sa[n] for n in lora_names}, {n: sa[n] for n in bridge_names},
                        {n: bf[n] for n in base_buf if n in bf})

        def setw(lora, bridge, bbuf):
            with torch.no_grad():
                for n in lora_names:
                    named[n].copy_(lora[n].to(named[n].device, named[n].dtype))
                for n in bridge_names:
                    named[n].copy_(bridge[n].to(named[n].device, named[n].dtype))
                for n in base_buf:
                    bufs[n].copy_(bbuf.get(n, base_buf[n]).to(bufs[n].device, bufs[n].dtype))
            bb.mark_adapters_updated()

        base_lora = {n: base[n] for n in lora_names}
        for n in lora_names:
            if n.endswith("lora_B"):
                base_lora[n] = torch.zeros_like(base[n])
        base_bridge = {n: base[n] for n in bridge_names}
        ident = lambda x: x  # noqa: E731
        print(f"model ready in {time.time() - t0:.0f} s", flush=True)
        for i, r in todo:
            if time.time() - t0 > max_s:
                print("hold budget used: rerun to continue", flush=True)
                break
            pieces = [tuple(p) for p in r["pieces"]]
            lat = r["latent"]
            res = {}

            def score(key, latent):
                sc = action_prior_scores(model, r["prompt"], pieces, latent=latent, max_tokens=r["max_tokens"],
                                         pieces_fn=ident)
                res[key] = [float(s["prior"]) for s in sc]

            setw(base_lora, base_bridge, base_buf)
            score("base", None)
            for tag, (lw, bw, bbuf) in var.items():
                setw(lw, base_bridge, base_buf)
                score(f"{tag}:lora", None)
                setw(base_lora, bw, bbuf)
                score(f"{tag}:bridge", lat)
                setw(lw, bw, bbuf)
                score(f"{tag}:both", lat)
                lat0 = r.get("latent0")
                if lat0 is not None:            # the learned bridge read with the INITIAL core's belief
                    score(f"{tag}:both_b0", lat0)
                    setw(base_lora, bw, bbuf)
                    score(f"{tag}:bridge_b0", lat0)
            done["rows"].append({"i": i, "objective_id": r["objective_id"], "family": r["family"],
                                 "n_decision": r["n_decision"], "captured": [float(s["prior"]) for s in r["scores"]],
                                 "actions": [{"operation": a.get("operation"), "arguments": a.get("arguments")}
                                             for a in r["actions"]], "scores": res})
            with open(out_path + ".tmp", "w") as f:
                json.dump(done, f)
            os.replace(out_path + ".tmp", out_path)
            print(f"row {i} {r['family']} {r['objective_id']} n={len(pieces)} t={time.time() - t0:.0f}", flush=True)
        del model, bb, named, bufs
        import gc
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
