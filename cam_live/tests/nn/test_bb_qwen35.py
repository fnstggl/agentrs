"""BB / Workstream A: the qwen3_5 backbone path (``backbone.loader = "qwen3_5"``, nn.backbone.Qwen35Backbone) on a
tiny random checkpoint of the same architecture (Ornith-1.5-9B's config shrunk: 4 layers, 3 Gated DeltaNet + 1
softmax attention, hidden 64) with Ornith's own tokenizer files when they are present locally. CPU, float32.

* the switch: the default loader builds the Qwen3-4B path (SemanticBackbone), "qwen3_5" builds Qwen35Backbone;
* LoRA per layer type: ``lora_targets`` in the attention layer, ``lora_targets_linear`` in the DeltaNet layers;
  zero-initialised, so outputs are unchanged until trained;
* taps / d_sem / bridge from the text config; the zero-centred final norm is recomputed exactly in float32;
* generation through the hybrid cache equals uncached greedy decoding; the prefix-cached backbone prior equals the
  full-forward log-probabilities for every candidate (the DeltaNet states cannot be cropped: the prefix cache is
  copied per candidate);
* the native call rendering of a candidate for the prior.
"""
from __future__ import annotations

import dataclasses
import json
import os
import shutil

import pytest
import torch

ORNITH = "/workspace/.hf_home/hub/models--ornith-ai--Ornith-1.5-9B/snapshots/489cb97981b8654bcfcf30ce1f94ed1b62e07b53"
pytestmark = pytest.mark.skipif(not os.path.isfile(os.path.join(ORNITH, "tokenizer.json")),
                                reason="Ornith-1.5-9B's tokenizer is not present locally")


@pytest.fixture(scope="module")
def tiny_qwen35(tmp_path_factory):
    from transformers import AutoConfig, Qwen3_5ForConditionalGeneration
    d = tmp_path_factory.mktemp("tiny_qwen35")
    cfg = AutoConfig.from_pretrained(ORNITH, local_files_only=True)
    t = cfg.text_config
    t.hidden_size, t.intermediate_size, t.num_hidden_layers = 64, 128, 4
    t.layer_types = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
    t.num_attention_heads, t.num_key_value_heads, t.head_dim = 4, 2, 16
    t.linear_num_key_heads, t.linear_num_value_heads, t.linear_key_head_dim, t.linear_value_head_dim = 2, 4, 16, 16
    t.use_cache = False                                  # as the real checkpoint: generation must ask for the cache
    v = cfg.vision_config
    v.depth, v.hidden_size, v.intermediate_size, v.num_heads, v.out_hidden_size = 1, 32, 64, 2, 64
    torch.manual_seed(0)
    m = Qwen3_5ForConditionalGeneration(cfg)
    with torch.no_grad():                                # non-trivial final norm weight (zero-centred: 1 + w)
        m.model.language_model.norm.weight.normal_(0.0, 0.3)
    m.save_pretrained(str(d))
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt"):
        if os.path.exists(os.path.join(ORNITH, f)):
            shutil.copy(os.path.join(ORNITH, f), str(d))
    return str(d)


def _backbone(path, **kw):
    from cam_live.config import BackboneConfig
    from cam_live.nn.backbone import build_backbone
    from cam_live.nn.presets import NNConfig
    bc = BackboneConfig(name=path, revision="", loader="qwen3_5", lora_rank=4, lora_targets=("q_proj", "v_proj"),
                        lora_targets_linear=("in_proj_qkv",), grad_checkpoint=False, max_text_tokens=64)
    bc = dataclasses.replace(bc, **kw)
    return build_backbone(bc, NNConfig(max_prompt_tokens=4096, bridge_layers=2, bridge_dim=16, bridge_heads=2),
                          d_latent=8, device="cpu", seed=0)


def test_switch_lora_per_layer_type_taps_and_norm(tiny_qwen35):
    from cam_live.nn.backbone import LoRALinear, Qwen35Backbone
    bb = _backbone(tiny_qwen35)
    assert isinstance(bb, Qwen35Backbone) and bb.pretrained and bb.hidden == 64 and bb.n_layers == 4
    assert bb.tap_ids == [1, 2, 3] and bb.d_sem == 3 * 64
    layers = bb._layer_list()
    assert isinstance(layers[3].self_attn.q_proj, LoRALinear) and isinstance(layers[3].self_attn.v_proj, LoRALinear)
    for i in range(3):
        assert isinstance(layers[i].linear_attn.in_proj_qkv, LoRALinear)
        assert not isinstance(layers[i].linear_attn.in_proj_z, LoRALinear)
    assert len(bb.lora_modules) == 2 + 3 and len(bb.lora_parameters()) == 2 * 5
    n = sum(p.numel() for p in bb.lora_parameters())
    q, v, qkv = layers[3].self_attn.q_proj, layers[3].self_attn.v_proj, layers[0].linear_attn.in_proj_qkv
    assert n == 4 * ((q.base.in_features + q.base.out_features) + (v.base.in_features + v.base.out_features)
                     + 3 * (qkv.base.in_features + qkv.base.out_features))
    info = bb.info()
    assert info["loader"] == "qwen3_5" and info["layer_types"] == {"full_attention": 1, "linear_attention": 3}
    e = bb.embed(["the parts catalogue lists a hex bolt", "an unrelated sentence about rivers"])
    assert e.shape == (2, bb.d_sem) and torch.isfinite(e).all()


def test_qwen3_4b_path_is_the_default_switch():
    from cam_live.config import BackboneConfig
    assert BackboneConfig().loader == "causal_lm" and BackboneConfig().lora_targets_linear == ()


def test_generation_uses_the_hybrid_cache_and_matches_uncached_greedy(tiny_qwen35):
    bb = _backbone(tiny_qwen35, lora_rank=0)
    prompt = bb.chat_prompt("Name one tool.", thinking=False)
    got = bb.generate([prompt], max_new_tokens=8, temperature=0.0)[0][0]
    ids = torch.tensor([bb._prompt_ids(prompt)])
    with torch.no_grad():
        out = bb.lm.generate(ids, do_sample=False, max_new_tokens=8, use_cache=False, pad_token_id=bb.pad_id)
    row = out[0, ids.shape[1]:].tolist()
    cut = next((j for j, t in enumerate(row) if t in bb.eos_ids), len(row))
    assert got == bb._decode(row[:cut])


def test_prior_with_hybrid_cache_equals_full_forward(tiny_qwen35):
    from cam_live.contracts import ActionSpec
    from cam_live.predict.candidates import action_prior_scores, prior_pieces
    bb = _backbone(tiny_qwen35, lora_rank=0)

    class M:
        backbone = bb
    prompt = bb.chat_prompt("Measure the service.", thinking=False)
    acts = [ActionSpec(action_id=f"a{i}", operation=op, arguments=args) for i, (op, args) in enumerate(
        [("http.get", {"url": "http://127.0.0.1:1/measure?x=0&y=0"}), ("wait", {"seconds": 1}),
         ("http.get", {"url": "http://127.0.0.1:1/measure?x=1&y=0"})])]
    got = action_prior_scores(M(), prompt, acts)
    P = bb._prompt_ids(prompt)
    for a, sc in zip(acts, got):
        prefix, head, tail = prior_pieces(a)
        full = bb._encode(prefix + head + tail)
        ids = torch.tensor([P + full])
        with torch.no_grad():
            h, _ = bb._run(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
            lp = bb._token_logprob(h[0, len(P) - 1:-1], ids[0, len(P):]).to(torch.float64)
        ref = float(lp.sum())
        assert abs((sc["prefix_lp"] + sc["head_lp"] + sc["tail_lp"]) - ref) < 1e-3, (a.operation, sc, ref)


def test_native_call_rendering_for_the_prior():
    from cam_live.contracts import ActionSpec
    from cam_live.predict.candidates import native_prior_pieces
    a = ActionSpec(action_id="a", operation="browser.navigate", arguments={"url": "http://x/", "nth": 0})
    p, h, t = native_prior_pieces(a, "xml")
    assert p + h + t == ("<tool_call>\n<function=browser.navigate>\n<parameter=url>\nhttp://x/\n</parameter>\n"
                         "<parameter=nth>\n0\n</parameter>\n</function>\n</tool_call>")
    assert h.startswith("browser.navigate")
    p, h, t = native_prior_pieces(a, "json")
    assert json.loads((p + h + t).split("<tool_call>\n")[1].split("\n</tool_call>")[0]) == {
        "name": "browser.navigate", "arguments": {"url": "http://x/", "nth": 0}}


def test_full_cam_agent_on_the_qwen35_path_proposes_natively_and_reads_the_prior(tiny_qwen35, tmp_path):
    """The complete agent (core, LoRA, bridge, backbone_prior) on the tiny qwen3_5 checkpoint with the native
    proposer format: decisions are made, the prior is read in the native call syntax without errors."""
    import sys
    import tempfile
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "integration"))
    from int_helpers import DriverState, agent_config, drive, lab_config
    from cam_live.agent import CamLiveAgent
    from cam_live.contracts import SimClock
    from cam_live.diagnostics.world import LabVerifier, LabWorld, lab_task
    cfg = agent_config(seed=0, id_salt="bbq", selection_rule="backbone_prior", proposer_format="native",
                       proposer_samples=1, proposer_max_new_tokens=24, prior_max_tokens=32)
    cfg.backbone = dataclasses.replace(cfg.backbone, name=tiny_qwen35, revision="", loader="qwen3_5", lora_rank=2,
                                       lora_targets=("q_proj", "v_proj"), lora_targets_linear=("in_proj_qkv",),
                                       grad_checkpoint=False, max_text_tokens=48)
    clock = SimClock()
    a = CamLiveAgent(cfg, tempfile.mkdtemp(dir=str(tmp_path)), clock=clock)
    try:
        world = LabWorld(lab_config(300, target=30), clock)
        ver = LabVerifier(world)
        a.attach_verifier(ver)
        task = lab_task(world, "bbq_0")
        a.set_objective(task)
        assert type(a.model.backbone).__name__ == "Qwen35Backbone" and a.proposer._native_ready()
        drive(a, world, clock, ver, DriverState(), 3)
        recs = [r for r in a.store.trajectory(task.objective_id) if r.decision is not None]
        assert len(recs) == 3
        for r in recs:
            d = r.decision
            assert "prior_error" not in d.diagnostics, d.diagnostics.get("prior_error")
            assert (d.diagnostics.get("generation") or {}).get("format") == "native"
        assert a.counters["prior_errors"] == 0
    finally:
        a.close()
