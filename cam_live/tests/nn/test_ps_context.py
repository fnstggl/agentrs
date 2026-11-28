"""PS — can the experiential core use an OLDER context item, and what stops it (operator redirection 2026-11-28b §1;
G3-act: real beliefs are ~insensitive to older items). ``nn/context_probe.py``: a target set only by a cue observed
``lag`` items before the newest, through the real prediction path (tokenizer -> core -> trunk -> features -> world
heads, the agent's world-model NLL)."""
import random

import torch

from cam_live.config import CamLiveConfig
from cam_live.nn import context_probe as cp
from cam_live.nn.model import build_model


def test_the_probe_target_needs_the_older_item():
    """The floor without the cue is the targets' marginal; the cue determines the target (the test is separating)."""
    data = [cp.make_sample(random.Random(i), 24, 16) for i in range(400)]
    ys = [y for _, y, _ in data]
    cs = [c for _, _, c in data]
    resid = [y - 2.0 * c for y, c in zip(ys, cs)]
    assert cp.marginal_nll(ys) - cp.marginal_nll(resid) > 2.0           # the cue explains almost all of it
    items, _, _ = data[0]
    assert sum(1 for it in items if it.quantities and it.quantities[0].name == "cue.reading") == 1
    assert items[-16].quantities[0].name == "cue.reading" and items[-1].quantities[0].name != "cue.reading"


def test_debug_core_learns_to_use_an_item_32_positions_back():
    """Architectural capacity at debug scale: within 300 AdamW steps at the learner's rate the held-out NLL falls
    far below the cue-free floor, and the belief's sensitivity to the cue grows by more than an order of magnitude
    (measured: 0.04 -> 1.1, NLL 0.46 against a floor of 2.11)."""
    torch.set_num_threads(4)
    r = cp.run("debug", 0, lag=32, n_items=40, steps=300, lr=3e-4, channel="value", eval_every=50, n_eval=64)
    later = [v for s, v in r["nll_curve"] if s >= 150]
    assert min(later) < r["cue_free_floor_nll"] - 0.5, r["nll_curve"]
    assert r["sensitivity_after"]["rel_belief_change_median"] > 10 * r["sensitivity_before"]["rel_belief_change_median"]


def test_semantic_projection_is_fixed_by_default_and_trainable_on_request():
    cfg = CamLiveConfig.debug()
    m = build_model(cfg)
    assert m.exp.tokenizer.freeze_semantic_projection
    from cam_live.contracts import ExperienceItem, ItemKind
    items = [ExperienceItem(kind=ItemKind.OBSERVATION, text=f"reading {i} of the gauge", ts=1000.0 + i, ref=f"r{i}")
             for i in range(5)]
    b = m.core_forward(m.tokenize([items]), None).b
    b.sum().backward()
    assert all(p.grad is None for p in m.exp.tokenizer.sem_proj.parameters())
    cfg2 = CamLiveConfig.debug()
    cfg2.sections["representation"] = {"train_semantic_projection": True}
    m2 = build_model(cfg2)
    b2 = m2.core_forward(m2.tokenize([items]), None).b
    assert torch.equal(b.detach(), b2.detach())                         # the same function; only what learns differs
    b2.sum().backward()
    assert all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in m2.exp.tokenizer.sem_proj.parameters())
