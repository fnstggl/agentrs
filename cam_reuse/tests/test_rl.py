"""LightningRL-style GRPO update on a tiny model (CPU): advantages per rollout, upstream functions load, and one
update raises the log-probability of the better rollout's response relative to the worse one's."""
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import torch


def test_rollout_advantages_grpo():
    from cam_reuse.path_a.rl import Rollout, rollout_advantages
    rs = [Rollout("a0", "A", 1.0), Rollout("a1", "A", 0.0), Rollout("b0", "B", 0.5), Rollout("b1", "B", 0.5)]
    adv = rollout_advantages(rs)
    assert adv["a0"] > 0 > adv["a1"] and abs(adv["a0"] + adv["a1"]) < 1e-5
    assert adv["b0"] == 0.0 and adv["b1"] == 0.0                 # no variance in the group: no signal


def test_policy_update_moves_toward_better_rollout():
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM
    from cam_reuse.path_a.rl import Rollout, Transition, _resp_logprobs, policy_update
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2)
    m = get_peft_model(LlamaForCausalLM(cfg), LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))
    pol = SimpleNamespace(model=m, device="cpu")
    prompt, good, bad = [1, 2, 3], [5, 6], [7, 8]
    with torch.no_grad():
        lg0 = _resp_logprobs(m, prompt, good, "cpu").sum()
        lb0 = _resp_logprobs(m, prompt, bad, "cpu").sum()

    def tr(rid, resp):
        with torch.no_grad():
            lp = _resp_logprobs(m, prompt, resp, "cpu").tolist()
        return Transition(rid, "T", prompt, resp, lp)
    rs = [Rollout("g", "T", 1.0, [tr("g", good), tr("g", good)]), Rollout("b", "T", 0.0, [tr("b", bad)])]
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=5e-2)
    for _ in range(3):
        st = policy_update(pol, rs, opt)
    assert st["trained_rollouts"] == 2 and st["grad_norm"] > 0
    with torch.no_grad():
        lg1 = _resp_logprobs(m, prompt, good, "cpu").sum()
        lb1 = _resp_logprobs(m, prompt, bad, "cpu").sum()
    assert (lg1 - lb1) > (lg0 - lb0)
