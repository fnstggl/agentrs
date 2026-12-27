"""Third-party code is really executed, at the pinned commit, and behaves like an independent reading of it."""
import random

import numpy as np
import pytest
import torch

from swm2.investigation import core as CO
from swm2.investigation import upstream as U

pytestmark = pytest.mark.skipif(not all(__import__("os").path.isdir(f"{U.ROOT}/{k}") for k in U.PINS), reason="upstream checkouts missing: python -m swm2.investigation.upstream")


@pytest.mark.parametrize("name,size", [("parity", 40), ("chains", 12), ("graph", 14)])
def test_supplied_weights_solve_their_task_and_zeroed_ones_do_not(name, size):
    """LoopedWSP, DIRECT EXECUTION of a privileged control: weights written by others, judged by upstream's own independent answer."""
    M = U.loopedwsp()
    random.seed(0)
    net = M.load(name)
    io = net["cfg"]["io"]
    ok, hurt = [], []
    old = M.loops
    for i in range(40):                                                                      # upstream draws its inputs unseeded; at chance (1/2) 32 of 40 has probability 1e-4
        toks = M.prompt(name, io, M.random_input(name, size))
        ok.append(M.answer(name, io, M.generate(net, toks)) == M.truth(name, toks, io))
        M.loops = lambda *a: 1                                                                # one pass instead of as many as the problem needs
        try:
            hurt.append(M.answer(name, io, M.generate(net, toks)) == M.truth(name, toks, io))
        except Exception:                                                                    # an undecodable answer is a wrong answer
            hurt.append(False)
        finally:
            M.loops = old
    assert all(ok) and np.mean(hurt) < 0.8


def reference(net, x, H, L):
    """The computation of HRM-Text written again from the paper's equations, with loops over sequences and heads instead of upstream's packed form."""
    def block(b, x):
        n = lambda t: t / torch.sqrt((t * t).mean(-1, keepdim=True) + 1e-6)
        h, hd = b.attn.num_heads, b.attn.head_dim
        g = (n(x) @ b.attn.gqkv_proj.weight.T).reshape(len(x), 4 * h, hd)
        out = []
        for j in range(h):
            q, k, v = g[:, h + j], g[:, 2 * h + j], g[:, 3 * h + j]
            out.append(torch.sigmoid(g[:, j]) * (torch.softmax(q @ k.T / hd ** 0.5, -1) @ v))
        x = x + torch.cat(out, -1) @ b.attn.o_proj.weight.T
        a, u = (n(x) @ b.mlp.gate_up_proj.weight.T).chunk(2, -1)
        x = x + (a * torch.sigmoid(a) * u) @ b.mlp.down_proj.weight.T
        return x

    def level(m, s):
        for b in m.core.layers:
            s = block(b, s)
        return s / torch.sqrt((s * s).mean(-1, keepdim=True) + 1e-6)
    out = []
    for s in x:
        zh, zl = s, net.zL_init.float().expand_as(s)
        for _ in range(H):
            for _ in range(L):
                zl = level(net.L_level, zl + zh)
            zh = level(net.H_level, zh + zl)
        out.append(zh)
    return torch.stack(out)


def test_hrm_forward_and_gradients_match_an_independent_version():
    torch.manual_seed(0)
    c = CO.Core("hrm", 64, 4, 2, 3, heads=2)
    assert c.net.__class__.__module__ == "models.baselines.hrm_nocarry_bp_warmup"
    x = torch.randn(3, 9, 64, requires_grad=True)
    with U.reading(None):
        a = c.net(None, x, bp_steps=10 ** 6)[1]
    b = reference(c.net, x, 2, 3)
    assert torch.allclose(a, b, atol=2e-4)
    w = torch.randn_like(a)
    p = list(c.net.parameters())
    ga, gb = torch.autograd.grad((a * w).sum(), [x] + p), torch.autograd.grad((b * w).sum(), [x] + p)
    assert all(torch.allclose(u, v, rtol=1e-2, atol=1e-2) for u, v in zip(ga, gb))
    with U.reading(None):                                                                    # upstream's truncated gradient (their default, last 2 to 5 steps) against the full one
        t = torch.autograd.grad((c.net(None, x, bp_steps=5)[1] * w).sum(), p)
    cos = float(torch.cosine_similarity(torch.cat([g.flatten() for g in t]), torch.cat([g.flatten() for g in ga[1:]]), 0))
    assert 0.2 < cos < 0.99999


def test_attention_boundary_equals_torch_and_respects_the_mask():
    q, k, v = (torch.randn(2, 3, 7, 16) for _ in range(3))
    m = torch.rand(2, 1, 1, 7) > 0.3
    m[..., 0] = True
    assert torch.allclose(U.attend(q, k, v, m), torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=m), atol=1e-5)
    k2 = torch.where(m.transpose(-1, -2), k, k + 9)
    assert torch.allclose(U.attend(q, k, v, m), U.attend(q, k2, v, m), atol=1e-5)


@pytest.mark.parametrize("kind", ["hrm", "gated", "flat"])
def test_absent_rows_have_no_influence(kind):
    torch.manual_seed(0)
    c = CO.Core(kind, 64, 2, 2, 1)
    S, E = torch.randn(2, 5, 64), torch.randn(2, 8, 64)
    m = torch.ones(2, 8, dtype=torch.bool)
    m[:, 5:] = False
    E2 = E.clone()
    E2[:, 5:] = 100
    assert torch.allclose(c(S, E, m)[0], c(S, E2, m)[0], atol=1e-5)


def test_mothernet_decoder_is_upstreams_and_sizes_match():
    d = U.mothernet().MLPModelDecoder(emsize=32, n_out=5, hidden_size=16, decoder_type="average", predicted_hidden_layer_size=7, predicted_hidden_layers=2, in_size=20)
    w = d(torch.randn(1, 6, 32), None)
    assert [tuple(b.shape) + tuple(a.shape) for b, a in w] == [(6, 7, 6, 20, 7), (6, 7, 6, 7, 7), (6, 5, 6, 7, 5)]
    assert U.PINS["microsoft/ticl"] and U.where("microsoft/ticl") in d.__class__.forward.__code__.co_filename


def test_icpe_runs_from_its_own_code_learns_and_reports_nowhere():
    import os
    import sys

    import numpy as np
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "investigation"))
    import published as P

    from swm2.investigation import decide as D
    m = U.icpe()
    assert m.__file__.startswith(U.where("rssalessio/icpe")) and "wandb" not in sys.modules and m.ICEDQN._train_rl_nets.__module__.startswith("ice.")
    torch.manual_seed(0), np.random.seed(0)
    a = P.agent(P.config(32, 1))
    a.agent_cfg["e_network_bootstrap_num_batches"] = a.agent_cfg["initial_buffer_bootstrap_num_batches"] = 1
    before, r = [p.clone() for p in a.critic.parameters()], np.random.default_rng(0)
    for _ in range(6):
        P.play(a, D.Twins(r, 40))
    assert a.gradient_step > 3 and any((x != y).any() for x, y in zip(before, a.critic.parameters()))
    b = a.buffer
    assert (b.optimal_actions[:b.pos] < 4).all() and b.dones[:b.pos].sum() == 240                      # every problem ends exactly once
