"""BB / Workstream A: Ornith-1.5-9B inside the COMPLETE CAM agent (backbone.loader=qwen3_5, LoRA option (b):
q_proj / v_proj of the 8 attention layers + in_proj_qkv of the 24 DeltaNet layers, latent bridge, taps, 50m core,
every head the agent registers), at full size on the GPU, before any learning run:

* parameter counts per group (CamLiveModel.count_parameters, as docs/evidence/DOC/scripts/count_params.py);
* the backbone's info (taps, their layer types, d_sem, LoRA modules) and the tap calibration statistics;
* GPU memory: after build; peak over one embedding batch, one native-format generation (4 samples), the backbone
  prior over 16 candidates in the native call syntax, and one adapter-training step (LoRA + bridge gradients
  through generation_logprob, the proposal-learning path);
* timings of those operations.

Run inside the Ornith venv (fla kernels):  .venv_ornith/bin/python ornith_cam_check.py OUT.json
Holds the shared GPU lock through runtime.gpu_cycle.GpuLease for the measurement only."""
import json
import os
import sys
import time

os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch  # noqa: E402

ORN = ["backbone.name=ornith-ai/Ornith-1.5-9B", "backbone.revision=489cb97981b8654bcfcf30ce1f94ed1b62e07b53",
       "backbone.loader=qwen3_5", 'backbone.lora_targets=["q_proj","v_proj"]',
       'backbone.lora_targets_linear=["in_proj_qkv"]', "nn.max_prompt_tokens=16384",
       "agent.proposer_format=native"]


def gb(x: float) -> float:
    return round(x / 2 ** 30, 2)


CPU = os.environ.get("ORN_CHECK_DEVICE") == "cpu"     # plumbing smoke on a tiny checkpoint only
if CPU:
    torch.cuda.reset_peak_memory_stats = lambda *a, **k: None
    torch.cuda.memory_allocated = lambda *a, **k: 0
    torch.cuda.max_memory_allocated = lambda *a, **k: 0
if os.environ.get("ORN_CHECK_MODEL"):
    ORN = [f"backbone.name={os.environ['ORN_CHECK_MODEL']}", "backbone.revision="] + ORN[2:] + [
        "backbone.lora_rank=2", "backbone.grad_checkpoint=false"]


def main(out_path: str) -> int:
    import tempfile
    from cam_live.agent import CamLiveAgent
    from cam_live.config import CamLiveConfig
    from cam_live.contracts import ActionSpec
    from cam_live.eval.oe_runner import apply_overrides
    from cam_live.native_format import native_call_style
    from cam_live.nn.model import build_model
    from cam_live.predict.candidates import action_prior_scores, native_prior_pieces
    from cam_live.runtime.gpu_cycle import GpuLease
    res = {"overrides": ORN, "python": sys.executable}
    lease = GpuLease(hold_s=840)
    if not CPU:
        lease.acquire()
    try:
        cfg = CamLiveConfig.load()
        cfg.device = "cpu" if CPU else "cuda"
        apply_overrides(cfg, ORN)
        if CPU:
            cfg.core = cfg.core.apply_scale("debug")
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        model = build_model(cfg)
        with tempfile.TemporaryDirectory(dir=os.environ.get("CAM_LIVE_HOME")) as d:
            agent = CamLiveAgent(cfg, d, model=model)
            res["build_s"] = round(time.time() - t0, 1)
            res["mem_after_build_gb"] = gb(torch.cuda.memory_allocated())
            c = model.count_parameters()
            res["count_parameters"] = {k: c[k] for k in c if isinstance(c[k], (int, float))}
            res["requires_grad_per_group"] = {g: sum(p.numel() for p in ps if p.requires_grad)
                                              for g, ps in model.param_groups().items()}
            bb = model.backbone
            res["backbone_info"] = bb.info()
            res["tap_calibration"] = {"cal_sd_mean": float(bb.cal_sd.mean()), "cal_sd_min": float(bb.cal_sd.min()),
                                      "cal_mu_abs_mean": float(bb.cal_mu.abs().mean())}
            texts = [f"observation {i}: the catalogue page lists part {i} in category {i % 4}" for i in range(32)]
            t = time.time()
            e = bb.embed(texts)
            res["embed_32_s"] = round(time.time() - t, 2)
            sims = torch.nn.functional.normalize(e, dim=-1) @ torch.nn.functional.normalize(e, dim=-1).T
            res["embed_offdiag_cos_mean"] = float((sims.sum() - sims.diag().sum()) / (32 * 31))
            user = ("OBJECTIVE: find the catalogue number of the part 'elbow joint 22 mm' on the site "
                    "http://127.0.0.1:18481/ and write it to answer.txt.")
            from cam_live.native_format import native_messages
            msgs = native_messages(user, "", "page: Parts catalogue <http://127.0.0.1:18481/>\n[e1] link \"Plumbing\"")
            prompt = bb.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            torch.cuda.reset_peak_memory_stats()
            t = time.time()
            out = bb.generate([prompt], max_new_tokens=128, temperature=0.7, num_return_sequences=4, seed=0)[0]
            res["generate_4x128_s"] = round(time.time() - t, 2)
            res["peak_generate_gb"] = gb(torch.cuda.max_memory_allocated())
            res["generate_sample"] = out[0][:300]
            style = native_call_style(bb.tok)
            acts = [ActionSpec(action_id=f"a{i}", operation="browser.navigate",
                               arguments={"url": f"http://127.0.0.1:18481/category/c{i}"}) for i in range(16)]
            torch.cuda.reset_peak_memory_stats()
            t = time.time()
            sc = action_prior_scores(model, prompt, acts, pieces_fn=lambda a: native_prior_pieces(a, style))
            res["prior_16_s"] = round(time.time() - t, 2)
            res["peak_prior_gb"] = gb(torch.cuda.max_memory_allocated())
            res["prior_head_lp_first3"] = [round(x["head_lp"], 3) for x in sc[:3]]
            # one adapter-training step: gradient of the generation log-probability w.r.t. LoRA + bridge
            torch.cuda.reset_peak_memory_stats()
            bb.train()
            t = time.time()
            lat = torch.zeros(4, bb.d_latent, device=bb.device)
            comps = ['<tool_call>\n<function=browser.navigate>\n<parameter=url>\nhttp://127.0.0.1:18481/\n'
                     '</parameter>\n</function>\n</tool_call>'] * 4
            lp = bb.generation_logprob([prompt] * 4, comps, latent=lat)
            (-lp.mean()).backward()
            res["adapter_step_4_s"] = round(time.time() - t, 2)
            res["peak_adapter_step_gb"] = gb(torch.cuda.max_memory_allocated())
            g = [p.grad for p in bb.adapter_parameters() if p.grad is not None]
            res["adapter_params_with_grad"] = int(sum(x.numel() for x in g))
            bb.eval()
            agent.close()
    finally:
        lease.release()
    json.dump(res, open(out_path, "w"), indent=1, default=str)
    print(json.dumps(res, default=str)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
