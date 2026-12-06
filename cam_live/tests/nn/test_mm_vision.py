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


# ==============================================================================================================
# Stage 1b: the pipeline (perception -> experience items -> tokens -> model) behind the flag
# ==============================================================================================================
def _png(path, seed=1, w=64, h=48):
    _img(w, h, seed).save(str(path), "PNG")
    return str(path)


def _model(path, vision: bool):
    from cam_live.config import BackboneConfig, CamLiveConfig
    from cam_live.nn.model import CamLiveModel
    cfg = CamLiveConfig.debug()
    cfg.backbone = BackboneConfig(name=path, revision="", loader="qwen3_5", vision=vision, lora_rank=4,
                                  lora_targets=("q_proj", "v_proj"), lora_targets_linear=("in_proj_qkv",),
                                  grad_checkpoint=False, max_text_tokens=48)
    return CamLiveModel(cfg)


def _contexts(tmp_path):
    from cam_live.contracts import ItemKind
    from cam_live.harness.perception import Perception
    from cam_live.nn.tokens import to_items
    per = Perception()
    a = per.image(_png(tmp_path / "a.png", 1), ref=str(tmp_path / "a.png"))
    b = per.image(_png(tmp_path / "b.png", 2), ref=str(tmp_path / "b.png"))
    doc = per.document("Members: 12\nThe invite page loaded.", uri="https://example.org/x")
    ctx1 = to_items(doc) + to_items(a) + to_items("clicked the join button", kind=ItemKind.ACTION)
    ctx2 = to_items(b) + to_items(doc)
    return [ctx1, ctx2]


def test_image_observations_carry_their_image_into_items_model_free(tmp_path):
    from cam_live.contracts import ExperienceItem
    from cam_live.harness.perception import Perception
    from cam_live.nn.tokens import ExperienceTokenizer, image_ref, to_items
    per = Perception()
    p = _png(tmp_path / "s.png")
    obs = per.image(p, ref=p)
    assert image_ref(obs) == p
    items = to_items(obs)
    assert items and all(it.image == p for it in items)
    # a page / document observation keeps its text content (no image)
    doc = per.document("hello world", uri="https://example.org/")
    assert image_ref(doc) == "" and all(it.image == "" for it in to_items(doc))
    # serialisation: an item without an image is byte-identical to the pre-MM record (no "image" key) ...
    plain = ExperienceItem(kind="observation", text="t", ts=1.0, ref="r")
    assert "image" not in plain.to_dict() and '"image"' not in plain.to_json()
    # ... and an item with one round-trips
    back = ExperienceItem.from_dict(items[0].to_dict())
    assert back.image == p and back == items[0]
    # collate exposes the references next to the texts
    tok = ExperienceTokenizer(d_model=16, d_sem=12, n_taps=3)
    batch = tok.collate([items + to_items(doc)])
    assert batch["images"][0][0] == p and batch["images"][0][-1] == ""


def test_vision_off_is_bit_identical_to_text_only(tiny_vlm, tmp_path):
    """The recoverable baseline: with the flag off, items that carry images tokenize EXACTLY like the same items
    without images; the vision tower is never woken; the architecture signature has no vision keys."""
    import dataclasses
    from cam_live.config import VISION_KEYS
    m = _model(tiny_vlm, vision=False)
    assert m.vision is False
    ctxs = _contexts(tmp_path)
    stripped = [[dataclasses.replace(it, image="") for it in c] for c in ctxs]
    assert any(it.image for c in ctxs for it in c)
    with torch.no_grad():
        x1 = m.tokenize(ctxs).x
        x2 = m.tokenize(stripped).x
    assert torch.equal(x1, x2)
    assert next(m.backbone.visual_tower().parameters()).device.type == "cpu"
    assert m.backbone.stats.get("embedded_images", 0) == 0
    bcfg = m.arch_signature()["backbone_config"]
    assert not any(k in bcfg for k in VISION_KEYS), sorted(bcfg)


def test_vision_on_feeds_native_image_content_into_the_core(tiny_vlm, tmp_path):
    import dataclasses
    from cam_live.contracts import ItemKind
    from cam_live.nn.tokens import to_items
    m_on = _model(tiny_vlm, vision=True)
    m_off = _model(tiny_vlm, vision=False)
    m_on.load_state_dict(m_off.state_dict())                  # same weights; only the flag differs
    assert m_on.vision is True
    assert m_on.arch_signature()["backbone_config"]["vision"] is True
    ctxs = _contexts(tmp_path)
    with torch.no_grad():
        on, off = m_on.tokenize(ctxs).x, m_off.tokenize(ctxs).x
    img_pos = [(0, 1), (1, 0)]                                 # the two image items
    for b, t in img_pos:
        assert float((on[b, t] - off[b, t]).abs().max()) > 1e-4, (b, t)
    # every non-image item is unchanged by the flag
    for b, t in [(0, 0), (0, 2), (1, 1)]:
        assert torch.equal(on[b, t], off[b, t]), (b, t)
    # the image item's semantic input IS the image's native embedding
    batch = m_on._to_device(m_on.exp.tokenizer.collate(ctxs, m_on.core_cfg.max_context))
    sem = m_on._semantic(batch, False)
    direct = m_on.embed_images([str(tmp_path / "a.png")])
    assert torch.allclose(sem[0, 1], direct[0])
    # cached: re-tokenizing embeds no image again
    n = m_on.backbone.stats["embedded_images"]
    with torch.no_grad():
        again = m_on.tokenize(ctxs).x
    assert m_on.backbone.stats["embedded_images"] == n and torch.equal(again, on)
    # an adapter update invalidates image embeddings like text ones
    with torch.no_grad():
        m_on.backbone.lora_modules[0].lora_B.add_(0.01)
    m_on.tokenize(ctxs)
    assert m_on.backbone.stats["embedded_images"] > n
    # an image item whose file is gone keeps its text content (counted fallback, never a failure)
    gone = [[dataclasses.replace(it, image=str(tmp_path / "missing.png")) if it.image else it for it in c]
            for c in ctxs]
    fb = m_on.vision_stats["image_fallback_text"]
    with torch.no_grad():
        xg = m_on.tokenize(gone).x
    assert m_on.vision_stats["image_fallback_text"] == fb + 2
    assert torch.equal(xg[0, 0], m_on.tokenize(ctxs).x[0, 0])
    # an image item with no text still counts as having content (not the learned no-text fallback)
    bare = [to_items("x", kind=ItemKind.OBSERVATION)]
    bare[0][0] = dataclasses.replace(bare[0][0], text="", image=str(tmp_path / "a.png"))
    b2 = m_on._to_device(m_on.exp.tokenizer.collate(bare))
    assert not bool(b2["has_text"][0, 0])
    m_on._semantic(b2, False)
    assert bool(b2["has_text"][0, 0])
    # in-memory screenshots resolve through the attached resolver
    from PIL import Image
    m_on.image_resolver = lambda ref: Image.open(str(tmp_path / "b.png")) if ref == "memory:obs_1" else None
    mem = [[dataclasses.replace(ctxs[1][0], image="memory:obs_1")]]
    with torch.no_grad():                                      # (reference after the adapter update above)
        assert torch.allclose(m_on.tokenize(mem).x[0, 0], m_on.tokenize(ctxs).x[1, 0], atol=1e-5)


def test_vision_max_pixels_bounds_image_tokens(tiny_vlm, tmp_path):
    big = _img(1024, 768, seed=5)
    free = _backbone(tiny_vlm, vision_max_pixels=0)            # 0 = no bound: the processor's own sizing
    free.embed_visual([big])
    bb = _backbone(tiny_vlm, vision_max_pixels=256 * 256)
    e = bb.embed_visual([big])
    assert e.shape == (1, bb.d_sem) and torch.isfinite(e).all()
    # 1024x768 -> ~768 merged 32x32-px tokens unbounded; bounded to 64 Kpx -> ~64 (the processor keeps its own floor)
    assert bb.stats["image_tokens"] * 5 <= free.stats["image_tokens"], (bb.stats["image_tokens"],
                                                                         free.stats["image_tokens"])
    # the same picture as bytes / as a path gives the same embedding (content-addressed, detached)
    import io
    buf = io.BytesIO()
    big.save(buf, "PNG")
    p = tmp_path / "big.png"
    p.write_bytes(buf.getvalue())
    a, b = bb.embed_visual([buf.getvalue()]), bb.embed_visual([str(p)])
    assert torch.equal(a, b) and not a.requires_grad


def test_the_agents_own_observation_items_carry_the_image(tmp_path):
    """The live agent converts observations with ``agent.observation_item`` (not ``tokens.to_items``): an image
    observation's stored image must travel there too, or CAM would never see its screenshots."""
    from cam_live.agent import observation_item
    from cam_live.harness.perception import Perception
    per = Perception()
    p = _png(tmp_path / "shot.png")
    assert observation_item(per.image(p, ref=p)).image == p
    assert observation_item(per.document("text", uri="https://example.org/")).image == ""


# ==============================================================================================================
# Stage 2: decision-time sight (the proposer's generation sees the current screenshot natively)
# ==============================================================================================================
def _chat(bb, text):
    return bb.chat_prompt(text, system="", thinking=False)


def test_decision_time_sight_matches_the_checkpoints_own_multimodal_generation(tiny_vlm, tmp_path):
    """CAM's branched generator with an image = Hugging Face's reference multimodal generation (greedy): the image
    enters as the checkpoint's own tokens, the prefill runs the full model and every decode step continues at the
    checkpoint's 3-D rotary positions. Negative control: the same decode at plain text positions diverges, so the
    comparison is sensitive to the rotary offset. The tower is parked again afterwards."""
    bb = _backbone(tiny_vlm, vision_decide=True)
    img = _img(96, 64, seed=7)
    prompt = _chat(bb, "What is on the screen? Answer briefly.")
    k = 16
    run = lambda: bb.generate_think_act(prompt, n=1, think_tokens=k, act_tokens=1, temperature=0.0,  # noqa: E731
                                        think_end="<never-a-single-token>", close="\n", images=[img])
    think, _, _, st = run()
    assert st["sight"] and st["sight"]["image_tokens"] > 0, st
    vis = bb._vision_prompt_inputs(prompt, img)
    kw = {k_: v for k_, v in vis.items() if not k_.startswith("_")}
    with torch.no_grad():
        ref = bb.lm.generate(**kw, max_new_tokens=k, do_sample=False, use_cache=True)
    bb.visual_tower("cpu")
    ref_new = ref[0, kw["input_ids"].shape[1]:].tolist()
    ref_txt = bb.tok.decode(ref_new, skip_special_tokens=True)
    assert len(ref_new) >= 6 and ref_txt.strip(), ref_new
    assert (think[0] == ref_txt) if len(ref_new) == k else think[0].startswith(ref_txt), (think[0], ref_txt)
    # negative control: decoding at text positions (rotary offset dropped) is not the model's own continuation
    rd = bb.lm.model.get_rope_index(kw["input_ids"], image_grid_thw=kw["image_grid_thw"],
                                    mm_token_type_ids=kw["mm_token_type_ids"])[1]
    assert int(rd.reshape(-1)[0]) != 0
    orig = bb._vision_prefill
    bb._vision_prefill = lambda v: orig(v)[:2] + (0,)
    try:
        wrong = run()[0][0]
    finally:
        bb._vision_prefill = orig
    assert wrong != think[0]
    assert next(bb.visual_tower().parameters()).device.type == "cpu" and bb._pos_delta is None


def test_sight_is_ignored_unless_both_flags_are_on(tiny_vlm):
    bb = _backbone(tiny_vlm, vision_decide=False)
    prompt = _chat(bb, "Describe the page.")
    a = bb.generate_think_act(prompt, n=1, think_tokens=6, act_tokens=2, temperature=0.0, images=[_img()])
    b = bb.generate_think_act(prompt, n=1, think_tokens=6, act_tokens=2, temperature=0.0)
    assert a[0] == b[0] and a[1] == b[1]
    assert a[3]["sight"] == "ignored" and b[3]["sight"] is None
    assert bb.stats.get("sight_prefills", 0) == 0


def test_the_agent_sees_its_newest_recent_screenshot(tiny_vlm, tmp_path):
    from types import SimpleNamespace
    from cam_live.agent import CamLiveAgent
    from cam_live.contracts import ExperienceItem
    m = _model(tiny_vlm, vision=True)
    m.cfg.backbone = __import__("dataclasses").replace(m.cfg.backbone, vision_decide=True)
    p1, p2 = _png(tmp_path / "1.png", 1), _png(tmp_path / "2.png", 2)
    items = [ExperienceItem(kind="observation", text="a", image=p1), ExperienceItem(kind="observation", text="b"),
             ExperienceItem(kind="observation", text="c", image=p2), ExperienceItem(kind="action", text="d")]
    fake = SimpleNamespace(model=m, SIGHT_RECENT_ITEMS=12)
    assert CamLiveAgent._current_sight(fake, items) == p2
    assert CamLiveAgent._current_sight(fake, items[:2] + [ExperienceItem(kind="x", text=str(i)) for i in range(12)]) \
        is None                                                        # too old to be the current screen
    m.cfg.backbone = __import__("dataclasses").replace(m.cfg.backbone, vision_decide=False)
    assert CamLiveAgent._current_sight(fake, items) is None


def test_browser_auto_screenshot_goes_to_the_shared_artifacts_and_skips_unchanged_pages(tmp_path):
    import asyncio
    import io
    from cam_live.harness.browser import BrowserConfig, BrowserExecutor as Browser
    from cam_live.harness.perception import Perception
    from cam_live.contracts import ActionResult, ActionSpec
    run = tmp_path / "run"
    (run / "artifacts").mkdir(parents=True)
    (run / "exec").mkdir()
    br = Browser(str(run / "exec"), config=BrowserConfig(auto_screenshot=True))
    try:
        assert br.shots_dir == str(run / "artifacts" / "screenshots")
        buf = io.BytesIO()
        _img(40, 30).save(buf, "PNG")

        class _Page:
            url = "https://example.org/"

            async def screenshot(self, **kw):
                return buf.getvalue()

        tab = type("T", (), {"page": _Page(), "last_shot_hash": "", "id": "t1", "prev_state": {"doc": "d"}})()
        sess = type("S", (), {"name": "default"})()
        per = Perception()
        page = per.page({"url": "https://example.org/", "title": "x", "text": "hello"}, mode="full")
        act = ActionSpec(action_id="act_t1", operation="browser.click", arguments={})
        res = ActionResult(action_id=act.action_id, status="ok")
        asyncio.run(br._auto_shot(sess, tab, act, res, page))
        shots = [o for o in res.observations if o.kind == "image"]
        assert len(shots) == 1 and shots[0].data["auto"] is True and shots[0].data["page_obs_id"] == page.obs_id
        path = shots[0].refs["image"]
        assert path.startswith(str(run / "artifacts" / "screenshots")) and oct(os.stat(path).st_mode & 0o777) == "0o640"
        asyncio.run(br._auto_shot(sess, tab, act, res, page))           # same page state: not captured again
        assert len([o for o in res.observations if o.kind == "image"]) == 1 and br.auto_shots["unchanged"] == 1
    finally:
        br.close()
