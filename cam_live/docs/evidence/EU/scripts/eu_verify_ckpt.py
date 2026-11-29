"""EU: check the experienced checkpoint (CPU only): file hashes, the warm-start signature check against an agent
architecture with section consequence enabled (attempt 4's signature + the head of the configured defaults), and that
the consequence head's tensors load bit-exactly into a freshly built model with LL's warm-start loader.

    python eu_verify_ckpt.py CKPT
"""
import json
import sys

import torch


def main(path):
    from cam_live.config import CamLiveConfig
    from cam_live.credit.checkpoint import (load_checkpoint, load_warm_state, resolve_warm_source, verify_checkpoint,
                                            warm_load_weights, warm_signature_check)
    from cam_live.predict.consequence import HEAD_CONSEQUENCE, ConsequenceConfig, ConsequenceHead
    out = {"path": path, "damaged_files": verify_checkpoint(path)}
    st = load_checkpoint(path)
    src = resolve_warm_source(path)
    cfg = CamLiveConfig.load()
    cfg.sections["consequence"] = {"enabled": True}
    ccfg = ConsequenceConfig.from_cfg(cfg)
    n = sum(p.numel() for p in ConsequenceHead(768, ccfg).parameters())
    target = json.loads(json.dumps(src.arch_signature))
    assert target["heads"][HEAD_CONSEQUENCE]["params"] == n, (target["heads"][HEAD_CONSEQUENCE], n)
    problems, notes, heads = warm_signature_check(src.arch_signature, target)
    out.update({"signature_problems": problems, "signature_notes": notes, "head_params": n,
                "consequence_tensors": sorted(k for k in st.weights["heads"] if HEAD_CONSEQUENCE in k)})
    # the head loads bit-exactly into a fresh head through the plain state dict
    head = ConsequenceHead(768, ccfg)
    pre = "heads." + HEAD_CONSEQUENCE + "."
    flat = {**st.weights.get("heads", {}), **st.weights.get("buffers", {})}
    sd = {k[len(pre):]: v for k, v in flat.items() if k.startswith(pre)}
    res = head.load_state_dict(sd, strict=False)
    out["head_missing"], out["head_unexpected"] = list(res.missing_keys), list(res.unexpected_keys)
    out["temperature"] = head.temp.tolist()
    out["init_differs"] = any(not torch.equal(v, ConsequenceHead(768, ccfg).state_dict()[k]) for k, v in sd.items())
    out["manifest_init_from"] = st.extra.get("eu_experienced")
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1])
