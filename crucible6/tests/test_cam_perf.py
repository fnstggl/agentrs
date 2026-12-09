"""WS-PERF: the CAM adapter's fast implementation (CamAdapter(impl="fast"): learners/cam/fastpath.py + act-time
reference sharing) is bit-identical to the reference implementation (the c6/cam-2 code path). Fixed seeds: every
action, every update's statistics (incl. sl's replay mismatch), every parameter after every update, Adam's state, FLOP
counts and the checkpoint bytes are equal. Unit tests pin the two autograd replacements against torch's own formulas
(including -0.0 handling, padding rows, repeated indices, existing gradients). CPU only (docs/CAM_PERF.md)."""
import copy
import hashlib

import jax
import numpy as np
import pytest
import torch
import torch.nn as nn

from crucible6.config import M2Config, M3Config, M4Config, WorldConfig
from crucible6.env import VecEnv
from crucible6.env.experience import EpisodeClock, split_step
from crucible6.env.pool import WorldPool
from crucible6.learners.cam import fastpath
from crucible6.learners.cam_adapter import CamAdapter
from crucible6.learners.interface import UpdateBudget

CFG = WorldConfig(height=12, width=12, n_agents=3, n_sources=3, horizon=10)
TINY = {"model": {"d": 32, "dh": 48, "layers": 1, "heads": 2, "dk": 16, "dv": 16, "mem_slots": 16, "skills": 4,
                  "ds": 8, "da": 16, "ens": 2}, "seg_len": 4, "threads": 2}


@pytest.fixture(scope="module")
def pool():
    return WorldPool.build(CFG, [21, 22], workers=2)


def make(impl, variant="CAM-baseline", seed=0, cfg=CFG, **extra):
    L = CamAdapter(variant, overrides=dict(copy.deepcopy(TINY), **extra), impl=impl)
    L.initialize(cfg, seed)
    return L


def digest(t: dict) -> str:
    h = hashlib.sha256()
    for k, v in t.items():
        h.update(k.encode())
        h.update(v.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def trace(L, env, steps, seed=0, every_ckpt=False, knock=False):
    """Object-path harness loop (act, VecEnv.step, split_step, observe, resets, update every step) recording what must
    be identical between implementations. knock: every other step one actor's transition is marked inactive (as for a
    dead agent), so the adapter's inactive-slot rollback runs."""
    obs = env.reset(jax.random.PRNGKey(seed))
    clock = EpisodeClock(env.n_worlds, env.horizon)
    n = env.n_worlds * env.n_agents
    L.reset_episode_state(np.ones(n, bool))
    out = {"actions": [], "updates": [], "ckpts": []}
    for t in range(steps):
        a = L.act(obs)
        out["actions"].append(np.asarray(a.physical_action_id).tobytes())
        nxt, r, done, info = env.step(np.asarray(a.physical_action_id))
        tr, _ = split_step(obs, a, nxt, r, done, info, clock.step(info["world_done"]))
        if knock and t % 2 == 0:
            act = np.array(tr.active, bool).reshape(-1)
            act[(t * 5) % n] = False
            tr = tr._replace(active=act.reshape(np.shape(tr.active)))
        L.observe(tr)
        L.reset_episode_state(np.asarray(done, bool).reshape(-1))
        tend = np.asarray(info["world_done"], bool)
        if tend.any():
            L.reset_trial_state(np.repeat(tend, env.n_agents))
        rep = L.update(UpdateBudget())
        if rep.performed:
            out["updates"].append((rep.metrics, rep.gradient_updates, rep.replayed_transitions, rep.training_flops,
                                   digest(L.model.state_dict())))
        if every_ckpt:
            out["ckpts"].append(hashlib.sha256(L.save_checkpoint()).hexdigest())
        obs = nxt
    out["final"] = L.save_checkpoint()
    out["counters"] = dict(L.counters)
    return out


def assert_same(a, b):
    assert a["actions"] == b["actions"]
    assert len(a["updates"]) == len(b["updates"]) >= 2
    for ua, ub in zip(a["updates"], b["updates"]):
        assert ua == ub                      # metrics (pg, vf, ent, wm, kl, clipfrac, mismatch, ...), counts, params
    assert a["ckpts"] == b["ckpts"]
    assert a["counters"] == b["counters"]
    assert a["final"] == b["final"]          # byte-identical: weights, Adam, RNG, episode state, chunks, accounting


# ------------------------------------------------------------------------------------------------ end to end
@pytest.mark.parametrize("variant", ["CAM-baseline", "CAM-no-world-model", "CAM-no-episodic-memory",
                                     "CAM-no-skills", "CAM-no-adaptation"])
def test_fast_is_bit_identical_to_reference_through_updates(pool, variant):
    env = lambda: VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10)  # noqa: E731
    ref = trace(make("reference", variant, seed=3), env(), 26, every_ckpt=True, knock=True)
    fast = trace(make("fast", variant, seed=3), env(), 26, every_ckpt=True, knock=True)
    assert_same(ref, fast)
    assert any(m["mismatch"] > 0 for m, *_ in ref["updates"])        # replay mismatch is real (eval vs train path)
    assert ref["counters"]["inactive_rollbacks"] > 0                 # dead-slot rollbacks were exercised


@pytest.mark.parametrize("cfg", [WorldConfig(m2=M2Config(), height=12, width=12, n_agents=2, horizon=8),
                                 WorldConfig(m2=M2Config(), m3=M3Config(), m4=M4Config(), height=12, width=12,
                                             n_agents=2, horizon=8)],
                         ids=["v2-sequential", "v4-sequential-symbols"])
def test_fast_is_bit_identical_with_slot_grammars(cfg):
    """Sequential action grammars use the action-label table several times per step (one use per slot)."""
    pl = WorldPool.build(cfg, [5, 6], workers=1)
    env = lambda: VecEnv(cfg, "jax", n_worlds=2, mode="viability", pool=pl, horizon=8)  # noqa: E731
    ref = trace(make("reference", seed=1, cfg=cfg), env(), 14)
    fast = trace(make("fast", seed=1, cfg=cfg), env(), 14)
    assert_same(ref, fast)


def test_fast_exact_flop_accounting_and_checkpoint_interop(pool):
    """FLOP counting (exact mode) sees the same aten ops; checkpoints load across implementations and continue
    identically."""
    env = lambda: VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10)  # noqa: E731
    ref = trace(make("reference", seed=4, flops="exact"), env(), 10)
    fast = trace(make("fast", seed=4, flops="exact"), env(), 10)
    assert_same(ref, fast)
    assert ref["counters"]["training_flops"] > 0 and ref["counters"]["inference_flops"] > 0
    a, b = make("fast", seed=9, flops="exact"), make("reference", seed=9, flops="exact")
    a.load_checkpoint(ref["final"])
    b.load_checkpoint(fast["final"])
    assert a.save_checkpoint() == b.save_checkpoint() == ref["final"]


def test_fast_baseline_configuration_one_update_on_family_a():
    """The full CAM-baseline configuration (25.5 M parameters, 2-layer d = 192 transformer) on Family A worlds:
    one complete PPO update, compared byte for byte."""
    from crucible6.gen import disc
    pl, _ = disc.build_pool("A-mixed", 2, "train")
    cfg = pl.cfg
    outs = {}
    for impl in ("reference", "fast"):
        L = CamAdapter("CAM-baseline", overrides={"threads": 4, "rows_per_update": 4}, impl=impl)
        L.initialize(cfg, 0)
        env = VecEnv(cfg, "jax", n_worlds=2, mode="intake", pool=pl, horizon=cfg.horizon)
        outs[impl] = trace(L, env, 34)
    assert len(outs["reference"]["updates"]) >= 1
    assert outs["reference"]["actions"] == outs["fast"]["actions"]
    assert outs["reference"]["updates"] == outs["fast"]["updates"]
    assert outs["reference"]["final"] == outs["fast"]["final"]


# ------------------------------------------------------------------------------------------------ units
def _grads(mod):
    return {n: (None if p.grad is None else p.grad.clone()) for n, p in mod.named_parameters()}


def _bitwise(a, b):
    assert a.keys() == b.keys()
    for k in a:
        if a[k] is None or b[k] is None:
            assert a[k] is None and b[k] is None, k
        else:
            assert a[k].dtype == b[k].dtype and a[k].shape == b[k].shape
            assert torch.equal(a[k].view(torch.int32), b[k].view(torch.int32)), k     # bits, incl. signed zeros


def test_exact_embedding_matches_torch_bitwise():
    """Several uses per backward (repeated rows, padding rows, rows shared between uses), two backward passes into an
    existing gradient, and a use that never reaches the loss."""
    torch.manual_seed(0)
    ref = nn.Embedding(4096, 24, padding_idx=0)
    fast = copy.deepcopy(ref)
    fastpath.install(fast)
    assert type(fast) is fastpath.ExactEmbedding and fast.weight is not ref.weight
    g = torch.Generator().manual_seed(1)
    ids = [torch.randint(0, 64, (37, 5), generator=g), torch.randint(0, 4096, (11, 3, 2), generator=g),
           torch.zeros(4, 2, dtype=torch.long), torch.randint(0, 8, (50,), generator=g)]
    for mod in (ref, fast):
        for rep in range(2):                      # second pass accumulates into the existing .grad
            outs = [mod(i) for i in ids]
            _unused = mod(torch.tensor([3, 5]))   # noqa: F841 (never reaches the loss)
            loss = sum((o * torch.linspace(-1, 1, o.numel()).view(o.shape)).sum() * (k + 1) for k, o in
                       enumerate(outs)) + (outs[1] ** 2).mean()
            loss.backward()
    _bitwise(_grads(ref), _grads(fast))
    with torch.no_grad():                          # forward identical, with and without grad
        assert torch.equal(ref(ids[1]), fast(ids[1]))


@pytest.mark.parametrize("pattern", ["self", "pool"])
def test_exact_mha_matches_torch_bitwise(pattern):
    """Both call patterns CAM uses, with key padding masks (masked keys produce -0.0 gradients, which torch's sum of
    zero-filled selects turns into +0.0), in training mode; eval and no_grad calls are torch's own forward."""
    torch.manual_seed(2)
    ref = nn.MultiheadAttention(16, 4, batch_first=True)
    fast = copy.deepcopy(ref)
    fastpath.install(fast)
    assert type(fast) is fastpath.ExactMHA
    x = torch.randn(6, 9, 16)
    mask = torch.zeros(6, 9, dtype=torch.bool)
    mask[:, 6:] = True
    q = torch.randn(1, 1, 16)
    res = {}
    for name, mod in (("ref", ref), ("fast", fast)):
        mod.train()
        xx = x.clone().requires_grad_(True)
        qq = q.clone().requires_grad_(True)
        if pattern == "self":
            y = mod(xx, xx, xx, key_padding_mask=mask, need_weights=False)[0]
        else:
            y, w = mod(qq.expand(6, 1, -1), xx, xx, key_padding_mask=mask)
            assert w is not None
        (y * torch.linspace(-2, 2, y.numel()).view(y.shape)).sum().backward()
        res[name] = dict(_grads(mod), x=xx.grad, q=qq.grad, y=y.detach())
    _bitwise(res["ref"], res["fast"])
    for mod in (ref, fast):
        mod.eval()
    with torch.no_grad():
        a = ref(x, x, x, key_padding_mask=mask, need_weights=False)[0]
        b = fast(x, x, x, key_padding_mask=mask, need_weights=False)[0]
    assert torch.equal(a, b)


@pytest.mark.parametrize("four_d", [True, False], ids=["sdpa-views", "bmm-copy"])
def test_split_packed_backward_canonicalises_negative_zero_like_torch(four_d):
    """torch's backward of the packed q / k / v split sums zero-filled select gradients, mapping -0.0 to +0.0. The
    batched-matmul path gets torch's exact strides; the SDPA path gets strided views of the projection (same values)."""
    L_, B, H, hd = 3, 2, 2, 4
    E = H * hd
    proj = torch.randn(L_, B, 3 * E)
    shp = (B, H, L_, hd) if four_d else (B * H, L_, hd)
    grads = [torch.randn(shp) for _ in range(3)]
    grads[1].view(-1)[:hd] = -0.0
    p1 = proj.clone().requires_grad_(True)
    P = p1.unflatten(-1, (3, E)).unsqueeze(0).transpose(0, -2).squeeze(-2).contiguous()
    outs = [P[i].view(L_, B * H, hd).transpose(0, 1) for i in range(3)]
    outs = [o.view(B, H, L_, hd) for o in outs] if four_d else outs
    torch.autograd.backward(outs, grads)
    p2 = proj.clone().requires_grad_(True)
    outs2 = fastpath._SplitPacked.apply(p2, 3, E, H, four_d)
    for a, b in zip(outs, outs2):
        assert torch.equal(a, b) and (four_d or a.stride() == b.stride())
    torch.autograd.backward(outs2, grads)
    assert torch.equal(p1.grad.view(torch.int32), p2.grad.view(torch.int32))
    assert not torch.signbit(p2.grad).logical_and(p2.grad == 0).any()


def test_flash_attention_is_stride_invariant_for_the_packed_views():
    """The premise of the SDPA path: CPU flash attention (training, key padding mask) gives bit-identical outputs and
    input gradients for torch's contiguous packed copy and for strided views of the projection."""
    torch.manual_seed(5)
    L_, B, H, hd = 23, 16, 4, 8
    E = H * hd
    proj = torch.randn(L_, B, 3 * E)
    kpm = torch.zeros(B, L_)
    kpm[:, 1] = float("-inf")
    am = kpm.view(B, 1, 1, L_).expand(-1, H, -1, -1).reshape(B * H, 1, L_).view(B, H, -1, L_)
    go = torch.randn(B, H, L_, hd)
    res = []
    for packed in (True, False):
        p = proj.clone().requires_grad_(True)
        if packed:
            P = p.unflatten(-1, (3, E)).unsqueeze(0).transpose(0, -2).squeeze(-2).contiguous()
            q, k, v = [P[i].view(L_, B * H, hd).transpose(0, 1).view(B, H, L_, hd) for i in range(3)]
        else:
            q, k, v = fastpath._SplitPacked.apply(p, 3, E, H, True)
        o = torch.nn.functional.scaled_dot_product_attention(q, k, v, am, 0.0, False)
        o.backward(go)
        res.append((o.detach(), p.grad))
    assert torch.equal(res[0][0], res[1][0]) and torch.equal(res[0][1].view(torch.int32), res[1][1].view(torch.int32))


def test_install_keeps_parameters_and_refuses_unverified_torch(monkeypatch):
    L = make("reference")
    m = L.model
    before = [(n, p) for n, p in m.named_parameters()]
    keys = list(m.state_dict())
    swapped = fastpath.install(m)
    assert set(swapped.values()) == {"ExactEmbedding", "ExactMHA"}
    assert [(n, p) for n, p in m.named_parameters()] == before      # same objects, same order (Adam state)
    assert list(m.state_dict()) == keys
    d = make("fast").describe_architecture()
    assert d["implementation"]["impl"] == "fast" and d["implementation"]["fastpath_modules"]
    assert make("reference").describe_architecture()["implementation"]["fastpath_modules"] == {}
    with pytest.raises(ValueError):
        CamAdapter("CAM-baseline", impl="turbo")
    other = make("reference").model
    monkeypatch.setattr(fastpath, "VERIFIED_TORCH", ("0.0",))
    with pytest.raises(fastpath.FastPathUnavailable):
        fastpath.install(other)
