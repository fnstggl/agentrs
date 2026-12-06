"""MM / native multimodal cognition (cam_live/docs/multimodal.md): ``Qwen35Backbone.embed_visual`` embeds an image
into the SAME multi-depth ``d_sem`` content space as :meth:`embed` does for text, through the checkpoint's own
(otherwise parked) vision tower.

* CPU, a tiny random qwen3_5 + vision checkpoint (Ornith's config shrunk) built with Ornith's real processor files;
* the ``backbone.vision`` flag gates the capability: off ⇒ ``embed_visual`` refuses and the tower stays parked (the
  text-only baseline is bit-identical and recoverable); on ⇒ an image yields a finite ``d_sem`` vector, two images
  differ, and the tower is returned to the host after the call;
* a ``gpu``-marked check runs the real Ornith-1.5-9B.
"""
from __future__ import annotations

import glob
import os
import shutil

import pytest
import torch


def _ornith() -> str:
    bases = ["/workspace/agentrs-cache/hf_home", "/workspace/.hf_home", os.environ.get("HF_HOME", "")]
    for base in bases:
        if not base:
            continue
        for p in glob.glob(os.path.join(base, "hub", "models--ornith-ai--Ornith-1.5-9B", "snapshots", "*")):
            if os.path.isfile(os.path.join(p, "tokenizer.json")) and \
               os.path.isfile(os.path.join(p, "preprocessor_config.json")):
                return p
    return ""


ORNITH = _ornith()
pytestmark = pytest.mark.skipif(not ORNITH, reason="Ornith-1.5-9B processor files not present locally")

PROC_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt",
              "preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json")


@pytest.fixture(scope="module")
def tiny_vlm(tmp_path_factory):
    """Ornith-1.5-9B's architecture shrunk (text: 4 layers / hidden 64; vision: depth 2 / hidden 32 / out 64), random
    weights, with Ornith's real tokenizer + image-processor files so ``AutoProcessor`` builds the native pipeline."""
    from transformers import AutoConfig, Qwen3_5ForConditionalGeneration
    d = tmp_path_factory.mktemp("tiny_vlm")
    cfg = AutoConfig.from_pretrained(ORNITH, local_files_only=True)
    t = cfg.text_config
    t.hidden_size, t.intermediate_size, t.num_hidden_layers = 64, 128, 4
    # all softmax-attention layers: the Gated-DeltaNet conv kernel (causal_conv1d) is CUDA-only, so a CPU forward
    # needs none; embed_visual's readout is independent of text layer type (DeltaNet layers are covered on GPU and
    # in test_bb_qwen35). The vision tower + merger + tap readout are what this test exercises.
    t.layer_types = ["full_attention"] * 4
    t.num_attention_heads, t.num_key_value_heads, t.head_dim = 4, 2, 16
    t.use_cache = False
    v = cfg.vision_config
    v.depth, v.hidden_size, v.intermediate_size, v.num_heads, v.out_hidden_size = 2, 32, 64, 2, 64
    torch.manual_seed(0)
    m = Qwen3_5ForConditionalGeneration(cfg)
    with torch.no_grad():                                 # a non-trivial zero-centred final norm weight
        m.model.language_model.norm.weight.normal_(0.0, 0.3)
    m.save_pretrained(str(d))
    for f in PROC_FILES:
        src = os.path.join(ORNITH, f)
        if os.path.exists(src):
            shutil.copy(src, str(d))
    return str(d)


def _backbone(path, **kw):
    import dataclasses
    from cam_live.config import BackboneConfig
    from cam_live.nn.backbone import build_backbone
    from cam_live.nn.presets import NNConfig
    bc = BackboneConfig(name=path, revision="", loader="qwen3_5", vision=True, lora_rank=4,
                        lora_targets=("q_proj", "v_proj"), lora_targets_linear=("in_proj_qkv",),
                        grad_checkpoint=False, max_text_tokens=64)
    bc = dataclasses.replace(bc, **kw)
    return build_backbone(bc, NNConfig(max_prompt_tokens=512, bridge_layers=2, bridge_dim=16, bridge_heads=2),
                          d_latent=8, device="cpu", seed=0)


def _img(w=64, h=48, seed=1):
    from PIL import Image
    g = torch.Generator().manual_seed(seed)
    arr = (torch.rand(h, w, 3, generator=g) * 255).to(torch.uint8).numpy()
    return Image.fromarray(arr, "RGB")


def test_embed_visual_shares_dsem_with_text_and_returns_the_tower(tiny_vlm):
    from cam_live.nn.backbone import Qwen35Backbone
    bb = _backbone(tiny_vlm)
    assert isinstance(bb, Qwen35Backbone)
    # the vision tower is parked on the host by __init__ until a visual call
    vis = bb.visual_tower()
    assert vis is not None and next(vis.parameters()).device.type == "cpu"

    te = bb.embed(["the form was submitted and a confirmation appeared"])
    assert te.shape == (1, bb.d_sem) and torch.isfinite(te).all()

    ie = bb.embed_visual([_img(seed=1), _img(seed=2)])
    assert ie.shape == (2, bb.d_sem), (ie.shape, bb.d_sem)      # image shares the text content width
    assert ie.dtype == torch.float32 and torch.isfinite(ie).all()
    assert float((ie[0] - ie[1]).abs().max()) > 0               # different images -> different embeddings
    assert float(ie.abs().max()) <= 20.0 + 1e-4                 # standardised into text's calibrated space

    # one image is a function of that image alone (same image -> same embedding, not of its batch neighbours)
    a = bb.embed_visual([_img(seed=1)])
    assert torch.allclose(a[0], ie[0], atol=1e-4), float((a[0] - ie[0]).abs().max())

    # the tower is returned to the host after the call (recoverable; no residual device state)
    assert next(bb.visual_tower().parameters()).device.type == "cpu"
    assert bb.embed_visual([]).shape == (0, bb.d_sem)


def test_vision_flag_off_refuses_and_keeps_the_tower_parked(tiny_vlm):
    from cam_live.config import BackboneConfig
    assert BackboneConfig().vision is False                      # default: off
    bb = _backbone(tiny_vlm, vision=False)
    with pytest.raises(RuntimeError, match="vision is off"):
        bb.embed_visual([_img()])
    assert next(bb.visual_tower().parameters()).device.type == "cpu"     # never woken
    # the text path is unaffected by the (unused) flag
    assert bb.embed(["a plain text observation"]).shape == (1, bb.d_sem)


@pytest.mark.gpu
def test_embed_visual_on_real_ornith():
    """The real Ornith-1.5-9B through CAM's own code path: a real screenshot -> a finite d_sem content vector."""
    import dataclasses
    from cam_live.config import BackboneConfig
    from cam_live.nn.backbone import Qwen35Backbone, build_backbone
    from cam_live.nn.gpu import GpuUnavailable, gpu_lock
    from cam_live.nn.presets import NNConfig
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    try:
        lock = gpu_lock(timeout_s=1800.0, min_free_gb=22.0)
        lock.__enter__()
    except GpuUnavailable as e:
        pytest.skip(str(e))
    try:
        # pin the revision (as the live config does): offline cache resolution of a repo id needs it
        bc = BackboneConfig(name="ornith-ai/Ornith-1.5-9B", revision=os.path.basename(ORNITH), loader="qwen3_5",
                            vision=True, lora_rank=8, lora_targets=("q_proj", "v_proj"),
                            lora_targets_linear=("in_proj_qkv",), grad_checkpoint=False)
        bb = build_backbone(bc, NNConfig(max_prompt_tokens=4096), d_latent=64, device="cuda", seed=0)
        assert isinstance(bb, Qwen35Backbone)
        shots = glob.glob("/workspace/agentrs/runs/cam_live/live/**/screenshots/*.png", recursive=True)
        from PIL import Image
        img = Image.open(shots[0]).convert("RGB") if shots else _img(256, 160)
        ie = bb.embed_visual([img])
        te = bb.embed(["a screenshot of a web page"])
        assert ie.shape == (1, bb.d_sem) == te.shape
        assert torch.isfinite(ie).all() and float(ie.abs().max()) <= 20.0 + 1e-4
        assert next(bb.visual_tower().parameters()).device.type == "cpu"     # parked again after the call
    finally:
        lock.__exit__(None, None, None)
