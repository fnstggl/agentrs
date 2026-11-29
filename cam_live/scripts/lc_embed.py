"""LC GPU job (one hold of the shared lock): every ServiceLab text embedded with Ornith-1.5-9B exactly as CAM's
tokenizer embeds it (``_Backbone.embed``, LoRA at zero), and the backbone's own prior over the complete action set for
every objective (``predict.candidates.action_prior_scores`` with the native call syntax, the prompt built by the
native format from the objective and the tools, empty OWN RECORDS: the history-free prior).

    python lc_embed.py OUT_DIR [--worlds 0-31] [--config configs/lc_cycle.yaml]

Writes OUT_DIR/emb_cache.pt ({sha256(text): fp16 [d_sem]}, meta) and OUT_DIR/prior.json."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def parse_range(s: str):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def prior_prompt_text(feature: str) -> str:
    return (f"Get the \"{feature}\" feature of the service working: its feature check must pass. The service starts "
            f"with no component installed.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--worlds", default="0-31")
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "..", "configs", "lc_cycle.yaml"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-free-gb", type=float, default=21.0)
    ap.add_argument("--no-lock", action="store_true")
    ap.add_argument("--base", default=None, help="an earlier emb_cache.pt: only texts missing from it are embedded")
    ap.add_argument("--prior-from", default=None, help="copy prior.json from this directory instead of scoring")
    a = ap.parse_args()
    from cam_live.config import CamLiveConfig
    from cam_live.native_format import native_call_style, native_messages, native_tools
    from cam_live.nn.backbone import _sha, build_backbone
    from cam_live.nn.gpu import free_gpu_memory, gpu_lock
    from cam_live.nn.presets import NNConfig, resolve_core
    from cam_live.predict.candidates import action_prior_scores, native_prior_pieces
    import lc_env
    import lc_items

    os.makedirs(a.out, exist_ok=True)
    texts = lc_env.all_texts(parse_range(a.worlds))
    base = {}
    if a.base:
        base = torch.load(a.base, map_location="cpu", weights_only=False)["cache"]
    all_texts = texts
    texts = [t for t in texts if _sha(t) not in base]
    print(len(all_texts), "texts,", len(texts), "to embed", flush=True)
    cfg = CamLiveConfig.load(os.path.abspath(a.config))
    cfg.device = a.device
    cfg.backbone.embed_cache_items = 10 ** 7
    t0 = time.time()
    lock = gpu_lock(timeout_s=4 * 3600.0, poll_s=2.0) if (a.device == "cuda" and not a.no_lock) \
        else contextlib.nullcontext()
    with lock:
        print("lock after", round(time.time() - t0, 1), "s", flush=True)
        t_hold = time.time()
        if a.device == "cuda":
            t_mem = time.time()
            while torch.cuda.mem_get_info()[0] / 2 ** 30 < a.min_free_gb:
                if time.time() - t_mem > 240:
                    raise SystemExit(f"only {torch.cuda.mem_get_info()[0] / 2 ** 30:.1f} GB free with the lock held")
                time.sleep(5)
        bb = build_backbone(cfg.backbone, NNConfig.from_cfg(cfg), resolve_core(cfg.core).d_model,
                            torch.device(a.device), cfg.seed)
        t1 = time.time()
        for i in range(0, len(texts), 32):
            bb.embed(texts[i:i + 32])
        print("embedded", len(texts), "in", round(time.time() - t1, 1), "s", flush=True)
        cache = dict(base)
        cache.update({k: v.detach().to("cpu", torch.float16).clone() for k, v in bb._cache.items()})
        meta = {"d_sem": bb.d_sem, "n_taps": bb.n_taps, "d_latent": bb.d_latent, "info": bb.info()}
        # the backbone's prior over the complete action set, per objective
        style = native_call_style(bb.tok)
        specs = [lc_items.action_spec(op, args) for op, args in lc_env.all_actions()]
        model = type("M", (), {"backbone": bb})()
        prior = {}
        for f in ([] if a.prior_from else lc_env.FEATURE_NAMES):
            prompt = bb.tok.apply_chat_template(
                native_messages(prior_prompt_text(f), "", "No component is installed yet."),
                tools=native_tools(lc_items.tools()), tokenize=False, add_generation_prompt=True,
                enable_thinking=False)
            sc = action_prior_scores(model, prompt, specs, pieces_fn=lambda s: native_prior_pieces(s, style))
            prior[f] = {s.action_id: x for s, x in zip(specs, sc)}
            print("prior", f, round(time.time() - t1, 1), "s", flush=True)
            if time.time() - t_hold > 780:
                raise SystemExit("hold budget reached before the prior was complete")
        del bb, model
        free_gpu_memory()
    missing = [t for t in all_texts if _sha(t) not in cache]
    assert not missing, f"{len(missing)} texts not embedded"
    torch.save({"cache": cache, "meta": meta, "n_texts": len(all_texts)}, os.path.join(a.out, "emb_cache.pt"))
    if a.prior_from:
        import shutil
        shutil.copyfile(os.path.join(a.prior_from, "prior.json"), os.path.join(a.out, "prior.json"))
    else:
        json.dump({"style": style, "prompt_example": prior_prompt_text(lc_env.FEATURE_NAMES[0]), "prior": prior},
                  open(os.path.join(a.out, "prior.json"), "w"), indent=1)
    print("saved", a.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
