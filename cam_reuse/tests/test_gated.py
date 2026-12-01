"""Gated-lifetime pieces that run on CPU: feature splits, feedback-responsiveness counters, the anchor's
mixed-adapter forward (adapter_names=[anchor] equals that adapter alone; "__base__" equals the base model)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE.parent / "scripts"))

import torch


def test_splits_balanced():
    from run_gated_lifetime import split
    from cam_reuse.envs.servicelab import FEATURES
    roles = {f: {"L": 0, "V": 0, "H": 0} for f in FEATURES}
    for w in range(8):
        L, V, H = split(w)
        assert len(set(L + V + H)) == 8
        for f in L: roles[f]["L"] += 1
        for f in V: roles[f]["V"] += 1
        for f in H: roles[f]["H"] += 1
    assert all(r == {"L": 4, "V": 2, "H": 2} for r in roles.values())


def test_feedback_counters():
    import lc_env
    from cam_reuse.envs.servicelab import ServiceLabTask
    from cam_reuse.path_a.servicelab_runner import Slot, feedback_update
    t = ServiceLabTask(5, "user login")
    w = t.world
    s = Slot(task=t, lifetime="x", index=0)
    c = next(c for c in lc_env.NAMES if w.prereqs[c])                 # a component with a prerequisite
    bad = next(v for v in lc_env.VARIANTS[c] if v != w.good_variant[c])

    def act(op, args):
        idx, why = t.match({"name": op, "arguments": args})
        if idx is None:
            r = t.step_invalid(why)
            feedback_update(s, "invalid", {}, "invalid", why)
        else:
            r = t.step(t.candidates()[idx])
            feedback_update(s, op, args, r.failure_class)
        s.history.append(({"name": op, "arguments": args}, r.obs))
        return r
    assert act("install", {"component": c, "variant": bad}).failure_class == "dependency"
    assert act("install", {"component": c, "variant": w.good_variant[c]}).failure_class == "dependency"
    assert s.fb["repeat_dependency"] == 1 and s.fb["after_failure_violation"] == 1
    act("install", {"component": c, "variant": "made-up"})
    assert s.fb["invalid_unknown_variant"] == 1
    order = [x for x in lc_env.NAMES if x in w.closure([c]) and x != c]
    done = set()
    while order:
        for x in list(order):
            if all(p in done for p in w.prereqs[x]):
                act("install", {"component": x, "variant": w.good_variant[x]})
                done.add(x)
                order.remove(x)
    r = act("install", {"component": c, "variant": bad})
    assert r.failure_class == "incompatible" and s.fb["repeat_dependency"] == 1   # state changed: not a violation
    act("install", {"component": c, "variant": bad})
    assert s.fb["repeat_incompatible"] == 1
    x = next(iter(done))
    act("install", {"component": x, "variant": w.good_variant[x]})
    assert s.fb["noop"] == 1 and s.fb["violations"] == 3


def test_anchor_mixed_forward(tmp_path):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM
    from cam_reuse.path_a.consolidate import _response_logprobs
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2)
    base = LlamaForCausalLM(cfg)
    m = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], init_lora_weights=False))
    m.save_pretrained(str(tmp_path / "a"))
    with torch.no_grad():                                              # make the student differ from the anchor
        for n, p in m.named_parameters():
            if "lora_B" in n:
                p.add_(0.5)
    m.load_adapter(str(tmp_path / "a"), adapter_name="anchor")
    m.set_adapter("default")
    m.eval()
    ids, resp = [1, 5, 7, 9], [3, 4, 8]
    with torch.no_grad():
        mixed_anchor = _response_logprobs(m, ids, resp, "cpu", adapter_names=["anchor"])
        mixed_base = _response_logprobs(m, ids, resp, "cpu", adapter_names=["__base__"])
        student = _response_logprobs(m, ids, resp, "cpu")
        with m.disable_adapter():
            base_lp = _response_logprobs(m, ids, resp, "cpu")
        m.set_adapter("anchor")
        alone = _response_logprobs(m, ids, resp, "cpu")
        m.set_adapter("default")
    torch.testing.assert_close(mixed_anchor, alone)
    torch.testing.assert_close(mixed_base, base_lp)
    assert not torch.allclose(mixed_anchor, student)
    trainable = [n for n, p in m.named_parameters() if p.requires_grad]
    assert trainable and all(".default." in n for n in trainable)
