"""The two-device pipeline of a pretrained backbone (``BackboneConfig.devices`` / ``split_layer``, nn.backbone):

* CPU: the automatic split balances weight bytes; inputs are moved recursively; constant inputs are copied once per
  device while their source lives unchanged; the option is operational (not part of the architecture signature) and
  off by default; misconfigurations fail loudly;
* GPU (``-m gpu``, two CUDA devices): on a tiny random qwen3_5 checkpoint (as tests/nn/test_bb_qwen35.py) with non-zero
  LoRA and bridge, the pipeline split over cuda:0 / cuda:1 gives exactly the single-device results - logits,
  embeddings, greedy generation (plain and branched), the prefix-cached prior, log-probabilities and the gradients
  of LoRA, bridge and latent (with and without gradient checkpointing); the GPU cycle's offload / restore returns
  every tensor to its own device.
"""
from __future__ import annotations

import gc
import os

import pytest
import torch

from cam_live.config import BackboneConfig
from cam_live.nn.backbone import _DeviceMemo, _to_device, auto_split_layer, resolve_devices


def test_auto_split_balances_weight_bytes():
    # first device: 20 (embeddings, head) + 10 per layer before the split; second: 1 (norm) + 10 per layer after
    assert auto_split_layer([10] * 8, 20, 1) == 3                  # 50 vs 51
    assert auto_split_layer([10] * 8, 0, 0) == 4                   # even split
    assert auto_split_layer([10] * 4, 1000, 0) == 1                # at least one layer on each device
    assert auto_split_layer([10] * 4, 0, 1000) == 3
    # Ornith-1.5-9B's layout: 2 x 2.03 GB embeddings / head on the first device, 32 layers of ~0.39 GB
    assert auto_split_layer([393_000_000] * 32, 2 * 2_034_237_440, 8192) == 11
    with pytest.raises(ValueError):
        auto_split_layer([10], 0, 0)


def test_inputs_are_moved_recursively_and_constants_once():
    meta = torch.device("meta")
    mask, cos, sin, h = torch.ones(2, 5, dtype=torch.bool), torch.randn(5, 4), torch.randn(5, 4), torch.randn(2, 5, 4)
    memo = _DeviceMemo()
    args = _to_device((h,), meta, memo)
    kw = _to_device({"position_embeddings": (cos, sin), "attention_mask": {"full_attention": mask, "linear": None},
                     "cache": object, "use_cache": True, "ids": [mask]}, meta, memo)
    assert args[0].device == meta and kw["position_embeddings"][0].device == meta
    assert kw["attention_mask"]["full_attention"].device == meta and kw["attention_mask"]["linear"] is None
    assert kw["cache"] is object and kw["use_cache"] is True and kw["ids"][0].device == meta
    # the same constant again (the next layer): the same copy; after an in-place change: a fresh copy
    again = _to_device({"m": mask}, meta, memo)["m"]
    assert again is kw["attention_mask"]["full_attention"]
    mask.logical_not_()
    assert _to_device(mask, meta, memo) is not again
    # tensors on the target device are passed through; tensors with a graph are never memoised
    cpu = torch.device("cpu")
    assert _to_device(h, cpu, memo) is h
    w = torch.randn(3, requires_grad=True)
    assert _to_device(w, meta, memo) is not _to_device(w, meta, memo)
    # the memo does not keep copies of dead sources
    n = len(memo._d)
    del mask, again, kw
    gc.collect()
    assert len(memo._d) < n


def test_option_is_off_by_default_operational_and_checked():
    from cam_live.config import CamLiveConfig
    from cam_live.nn.backbone import TinyBackbone
    from cam_live.nn.model import _OPERATIONAL_BACKBONE_KEYS
    assert BackboneConfig().devices == () and BackboneConfig().split_layer == 0
    assert {"devices", "split_layer"} <= set(_OPERATIONAL_BACKBONE_KEYS)      # a checkpoint loads on either layout
    c = CamLiveConfig.from_dict({"backbone": {"devices": ["cuda:0", "cuda:1"], "split_layer": 12}})
    assert c.backbone.devices == ("cuda:0", "cuda:1") and c.backbone.split_layer == 12
    assert resolve_devices(()) == [] and resolve_devices(["cpu"]) == [torch.device("cpu")]
    with pytest.raises(ValueError):
        resolve_devices(["cpu", "cpu"])
    with pytest.raises(ValueError):
        resolve_devices(["cuda:0", "cuda:1", "cuda:2"])
    with pytest.raises(ValueError):
        TinyBackbone(BackboneConfig(name="tiny", devices=("cpu", "meta")))


# ------------------------------------------------------------------------------------------------ two CUDA devices
def _two_gpus() -> bool:
    return torch.cuda.is_available() and torch.cuda.device_count() >= 2


@pytest.mark.gpu
@pytest.mark.skipif(not _two_gpus(), reason="needs two CUDA devices")
@pytest.mark.parametrize("ckpt,split", [(False, 1), (True, 3)])
def test_two_device_pipeline_equals_one_device(tmp_path_factory, ckpt, split):
    import dataclasses

    snap = "hub/models--ornith-ai--Ornith-1.5-9B/snapshots/489cb97981b8654bcfcf30ce1f94ed1b62e07b53"
    found = [p for p in (os.path.join(os.environ.get("HF_HOME", ""), snap), os.path.join("/workspace/.hf_home", snap))
             if os.path.isfile(os.path.join(p, "tokenizer.json"))]
    if not found:
        pytest.skip("Ornith-1.5-9B's config and tokenizer are not present locally")
    ORNITH = found[0]
    from transformers import AutoConfig, Qwen3_5ForConditionalGeneration
    from cam_live.contracts import ActionSpec
    from cam_live.nn.backbone import build_backbone
    from cam_live.nn.presets import NNConfig
    from cam_live.predict.candidates import action_prior_scores
    d = str(tmp_path_factory.mktemp("tiny_qwen35_8"))
    cfg = AutoConfig.from_pretrained(ORNITH, local_files_only=True)
    t = cfg.text_config
    t.hidden_size, t.intermediate_size, t.num_hidden_layers = 64, 128, 8
    t.layer_types = ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 2
    t.num_attention_heads, t.num_key_value_heads, t.head_dim = 4, 2, 16
    t.linear_num_key_heads, t.linear_num_value_heads, t.linear_key_head_dim, t.linear_value_head_dim = 2, 4, 16, 16
    v = cfg.vision_config
    v.depth, v.hidden_size, v.intermediate_size, v.num_heads, v.out_hidden_size = 1, 32, 64, 2, 64
    torch.manual_seed(0)
    Qwen3_5ForConditionalGeneration(cfg).save_pretrained(d)
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt"):
        if os.path.exists(os.path.join(ORNITH, f)):
            with open(os.path.join(ORNITH, f), "rb") as src, open(os.path.join(d, f), "wb") as dst:
                dst.write(src.read())

    def run(devices):
        bc = BackboneConfig(name=d, revision="", loader="qwen3_5", lora_rank=4, lora_targets=("q_proj", "v_proj"),
                            lora_targets_linear=("in_proj_qkv",), grad_checkpoint=ckpt, max_text_tokens=64,
                            dtype="float32", devices=devices, split_layer=split if devices else 0)
        bb = build_backbone(bc, NNConfig(max_prompt_tokens=4096, bridge_layers=4, bridge_dim=16, bridge_heads=2),
                            d_latent=8, device="cuda:0", seed=0)
        g = torch.Generator().manual_seed(1)
        with torch.no_grad():                                  # non-zero adapters: LoRA and bridge both act
            for p in bb.lora_parameters():
                p.copy_((torch.randn(p.shape, generator=g) * 0.05).to(p.device))
            for x in bb.bridge.xattn:
                x.out.weight.copy_((torch.randn(x.out.weight.shape, generator=g) * 0.05).to(x.out.weight.device))
        if devices:
            assert bb.shard["split_layer"] == split and bb.devices == [torch.device("cuda", 0), torch.device("cuda", 1)]
            layers = bb._layer_list()
            for m in bb.lora_modules:                          # each adapter on its layer's device
                assert m.lora_A.device == m.base.weight.device
            assert next(layers[split - 1].parameters()).device.index == 0
            assert next(layers[split].parameters()).device.index == 1
            assert bb.device.index == 0 and bb.bridge.pos.device.index == 0
        lat = torch.randn(2, 8, generator=torch.Generator().manual_seed(3)).to(bb.device)
        P = [bb.chat_prompt("Name one tool.", thinking=False), "The quick brown fox"]
        r = {"logits": bb.next_token_logits(P, latent=lat),
             "emb": bb.embed(["alpha beta gamma", "a hex bolt in the catalogue", "rivers"]),
             "gen": bb.generate(P, latent=lat, max_new_tokens=10, temperature=0.0),
             "gta": bb.generate_think_act(P[0], latent=lat[:1], n=3, think_tokens=8, act_tokens=6, temperature=0.0)[:3],
             "gta_groups": bb.generate_think_act(P[0], latent=lat[:1], n=3, think_tokens=8, act_tokens=6,
                                                 temperature=0.7, seed=4, group=1)[:3]}
        assert r["logits"].device == bb.device and r["emb"].device == bb.device
        acts = [ActionSpec(action_id="a0", operation="http.get", arguments={"url": "http://127.0.0.1:1/m?x=0"}),
                ActionSpec(action_id="a1", operation="wait", arguments={"seconds": 1})]
        r["prior"] = action_prior_scores(type("M", (), {"backbone": bb})(), P[0], acts, latent=lat[:1])
        bb.train()
        lat2 = lat.clone().requires_grad_(True)
        lp = bb.generation_logprob(P, ["a hammer", " jumps over"], latent=lat2)
        params = bb.adapter_parameters()
        grads = torch.autograd.grad(lp.sum(), params + [lat2], allow_unused=True)
        e = bb.embed(["alpha beta gamma", "rivers"], with_grad=True)
        egrads = torch.autograd.grad(e.pow(2).sum(), bb.lora_parameters(), allow_unused=True)
        bb.eval()
        assert lp.device == bb.device and all(gr is None or gr.device == p.device for gr, p in zip(grads, params))
        r["lp"], r["grads"], r["egrads"] = lp.detach(), grads, egrads
        if devices:                    # the GPU cycle's offload / restore puts each tensor back on its own device
            from cam_live.runtime.gpu_cycle import GpuOffload
            where = {id(p): p.device for p in bb.parameters()}
            off = GpuOffload(bb)
            assert off.offload()["moved_bytes"] > 0 and all(p.device.type == "cpu" for p in bb.parameters())
            assert bb.devices == [torch.device("cpu")]
            off.restore()
            assert all(p.device == where[id(p)] for p in bb.parameters())
            _same(_cpu(r["logits"]), _cpu(bb.next_token_logits(P, latent=lat)), "logits after offload / restore")
        return {k: _cpu(x) for k, x in r.items()}

    one, two = run(()), run(("cuda:0", "cuda:1"))
    for k in one:
        _same(one[k], two[k], k)


def _cpu(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu()
    if isinstance(x, (list, tuple)):
        return type(x)(_cpu(v) for v in x)
    return x


def _same(a, b, what):
    if isinstance(a, torch.Tensor):
        assert a.shape == b.shape and torch.allclose(a, b, rtol=1e-5, atol=1e-6), (what, float((a - b).abs().max()))
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), what
        for x, y in zip(a, b):
            _same(x, y, what)
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), what
        for k in a:
            _same(a[k], b[k], f"{what}.{k}")
    elif isinstance(a, float):
        assert abs(a - b) <= 1e-4 * max(1.0, abs(a)), (what, a, b)
    else:
        assert a == b, (what, a, b)
