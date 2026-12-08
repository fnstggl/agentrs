"""RES-F Components E and F: closure manifests, immutable banks, write masks on committed state, fail-closed serving,
fresh-process persistence, transactional constrained learner (projection modes, rollback, closed-form head)."""
import json
import os

import numpy as np
import pytest
import torch

from clr.protect.bank import CommittedState, ImmutableBank, TorchCommitGuard, WriteMask, WriteViolation
from clr.protect.closure import ClosureError, ClosureManifest
from clr.protect.constrained import TransactionalLearner
from clr.protect.demo import make_reader_inputs, make_reader_values, reader_kernel, reader_kernel_blas
from clr.protect.guard import ProtectedComputation, verify_fresh_process
from clr.verify import StateCorruptionError

torch.set_num_threads(1)
DEMO = os.path.join(os.path.dirname(__file__), "..", "src", "clr", "protect", "demo.py")


def _pc(blas=False):
    v, c = make_reader_values(0)
    pc = ProtectedComputation("reader", reader_kernel_blas if blas else reader_kernel, v, c, {"chunk": 8},
                              code_files=[DEMO])
    pc.seal(make_reader_inputs(1, 40))
    return pc


def test_bitwise_serving_and_batch_invariance():
    pc = _pc()
    x = make_reader_inputs(2, 37)
    y, lvl = pc.serve(x)
    assert lvl == "bitwise"
    singles = np.concatenate([pc.serve(x[i:i + 1])[0] for i in range(len(x))])
    assert (singles.view(np.uint64) == y.view(np.uint64)).all()
    perm = np.random.default_rng(0).permutation(len(x))
    yp, _ = pc.serve(x[perm])
    assert (yp.view(np.uint64) == y[perm].view(np.uint64)).all()


@pytest.mark.parametrize("item", ["values_1", "W_q", "norm_std", "out_bias", "pos_table", "sig_const", "running_var",
                                  "keys_0", "action_ids", "W_dec"])
def test_value_mutation_fails_closed(item):
    pc = _pc()
    a = np.array(pc.values[item], copy=True)
    flat = a.reshape(-1)
    if a.dtype.kind == "f":
        flat[0] = np.nextafter(flat[0], np.inf)                # one ulp
    else:
        flat[0] += 1
    pc.values[item] = a
    with pytest.raises(ClosureError):
        pc.serve(make_reader_inputs(3, 4))


@pytest.mark.parametrize("key,val", [("route_threshold", 1e-12), ("gate", "top1_masked"), ("temperature", 0.7000001),
                                     ("planner", {"horizon": 5, "discount": 0.9000001})])
def test_config_mutation_fails_closed(key, val):
    pc = _pc()
    pc.config[key] = val
    with pytest.raises(ClosureError):
        pc.serve(make_reader_inputs(3, 4))


def test_protocol_batch_size_mutation_fails_closed():
    pc = _pc()
    pc.protocol["chunk"] = 16
    with pytest.raises(ClosureError):
        pc.serve(make_reader_inputs(3, 4))


def test_env_change_downgrades_or_refuses():
    pc = _pc(blas=True)
    m = pc.manifest
    k = next(k for k in m.items if k.startswith("env:numpy") and m.items[k]["kind"] == "env")
    m.items[k] = dict(m.items[k], digest="0" * 64)            # simulate a dependency-version change
    v = pc.check()
    assert v.level == "tolerance" and v.probe_check["ok"]
    pc.tolerance["rtol"] = -1.0                                # an impossible tolerance: probe check must fail
    pc.tolerance["atol"] = -1.0
    v = pc.manifest.verify(pc.build_manifest(), probe_check={"ok": False})
    assert v.refused


def test_save_load_and_tamper(tmp_path):
    pc = _pc()
    p = str(tmp_path / "pc.npz")
    led = str(tmp_path / "ledger.jsonl")
    pc.save(p, ledger=led)
    q = ProtectedComputation.load(p, reader_kernel, ledger=led)
    x = make_reader_inputs(5, 21)
    assert (q.serve(x)[0].view(np.uint64) == pc.serve(x)[0].view(np.uint64)).all()
    raw = bytearray(open(p, "rb").read())
    raw[len(raw) // 2] ^= 1
    p2 = str(tmp_path / "bad.npz")
    open(p2, "wb").write(raw)
    open(p2 + ".sha256", "w").write(open(p + ".sha256").read())
    with pytest.raises((StateCorruptionError, ClosureError, Exception)):
        ProtectedComputation.load(p2, reader_kernel, ledger=led)


def test_forged_state_caught_by_ledger(tmp_path):
    pc = _pc()
    led = str(tmp_path / "ledger.jsonl")
    pc.save(str(tmp_path / "a.npz"), ledger=led)
    pc.values["out_bias"] = pc.values["out_bias"] + 1.0        # forger rebuilds a fully consistent file
    pc.manifest = pc.build_manifest()
    pc.ref = pc.raw(pc.probes)
    pc.manifest = pc.build_manifest()
    pc.save(str(tmp_path / "forged.npz"))                      # not in the ledger
    with pytest.raises(ClosureError):
        ProtectedComputation.load(str(tmp_path / "forged.npz"), reader_kernel, ledger=led)


def test_fresh_process_bitwise_and_python_O(tmp_path):
    pc = _pc()
    p = str(tmp_path / "pc.npz")
    pc.save(p)
    x = make_reader_inputs(9, 25)
    ref = pc.serve(x)[0]
    r = verify_fresh_process(p, "clr.protect.demo:reader_kernel", x, ref)
    assert r["served"] and r["bitwise"], r
    assert r["level"] == "bitwise", r                             # env items that differ are named in r
    # tampered config inside a consistent file: refused even under python -O (no asserts)
    pc.config["gate"] = "top1_masked"
    pc2 = ProtectedComputation("reader", reader_kernel, pc.values, pc.config, pc.protocol, [DEMO])
    pc2.probes, pc2.ref, pc2.manifest = pc.probes, pc.ref, pc.manifest   # stale manifest = tampered config
    p3 = str(tmp_path / "cfg.npz")
    pc2.save(p3)
    r = verify_fresh_process(p3, "clr.protect.demo:reader_kernel", x, ref, python_flags=["-O"])
    assert not r["served"]


def test_immutable_bank():
    b = ImmutableBank({"a": np.arange(4.0)})
    with pytest.raises(ValueError):
        b["a"][0] = 1.0
    assert b.check() == []


def test_committed_state_masks_any_write_path():
    s = CommittedState({"W": np.zeros((3, 3)), "frozen": np.ones(2)},
                       WriteMask({"W": np.array([[True, False, True]] * 3)}, {"frozen"}))
    c = s.candidate()
    c["W"] += 1.0                                               # e.g. weight decay / momentum touches everything
    c["frozen"] *= 0.5
    rec = s.commit(c)
    assert (s["W"][:, 1] == 0).all() and (s["W"][:, 0] == 1).all() and (s["frozen"] == 1).all()
    assert rec["attempted"]["W"][0] == 3 and rec["attempted"]["frozen"][0] == 2
    s2 = CommittedState({"W": np.zeros(2)}, WriteMask({}, {"W"}), policy="raise")
    c = s2.candidate()
    c["W"][0] = 1.0
    with pytest.raises(WriteViolation):
        s2.commit(c)


def test_torch_guard_blocks_adamw_ema_bn():
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.BatchNorm1d(4), torch.nn.Linear(4, 1)).double()
    opt = torch.optim.AdamW(net.parameters(), lr=0.1, weight_decay=0.5)
    prot = {"0.weight": None, "1.running_mean": None, "1.running_var": None}
    g = TorchCommitGuard(net, prot, opt)
    before = {k: v.detach().clone() for k, v in list(net.named_parameters()) + list(net.named_buffers())}
    for _ in range(3):
        g.before()
        loss = net(torch.randn(8, 3, dtype=torch.float64)).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        undone = g.after()
        assert "0.weight" in undone and "1.running_mean" in undone
    cur = dict(list(net.named_parameters()) + list(net.named_buffers()))
    for k in prot:
        assert torch.equal(cur[k], before[k])
    assert not torch.equal(cur["2.weight"], before["2.weight"])


# ------------------------------------------------------------------------------------- constrained learner (F)
def _stream(seed=0, tasks=3, n=48, d=5):
    r = np.random.default_rng(seed)
    out = []
    for t in range(tasks):
        x = r.normal(t, 1.0, (n, d))
        y = np.sin(x @ r.normal(0, 1, (d, 2)))
        out.append((x, y))
    return out


@pytest.mark.parametrize("proj", ["disp", "both"])
def test_projection_modes_exact_on_anchors(proj):
    L = TransactionalLearner(5, 2, hidden=(32, 32), proj=proj, lr=1e-2, steps=3, protect_n=8, seed=0)
    for x, y in _stream():
        for s in range(0, len(x), 16):
            L.observe(x[s:s + 16], y[s:s + 16])
        L.end_task()
    d = L.anchor_drift()
    assert d["n"] == 24 and d["max_rel"] < 1e-12


def test_grad_only_is_caught_by_validation():
    L = TransactionalLearner(5, 2, hidden=(32, 32), proj="grad", lr=1e-2, steps=3, protect_n=8, seed=0,
                             validate=True, tol=1e-12)
    for x, y in _stream():
        for s in range(0, len(x), 16):
            L.observe(x[s:s + 16], y[s:s + 16])
        L.end_task()
    assert L.n_rollbacks > 0 and L.anchor_drift()["max_rel"] <= 1e-12
    L2 = TransactionalLearner(5, 2, hidden=(32, 32), proj="grad", lr=1e-2, steps=3, protect_n=8, seed=0,
                              validate=False)
    for x, y in _stream():
        for s in range(0, len(x), 16):
            L2.observe(x[s:s + 16], y[s:s + 16])
        L2.end_task()
    assert L2.anchor_drift()["max_rel"] > 1e-9                 # Adam + raw-gradient projection is not exact (A2)


def test_rollback_restores_moments_and_rng():
    L = TransactionalLearner(5, 2, hidden=(16,), proj="none", lr=1e-2, steps=1, protect_n=8, seed=0, tol=0.0)
    x, y = _stream(tasks=1)[0]
    L.observe(x[:16], y[:16])
    L.end_task()
    snap = L._snapshot()
    ok = L._txn_step(x[16:32], y[16:32])                       # unprojected step moves anchors -> rejected
    assert not ok
    for a, b in zip(L.m, snap["m"]):
        assert torch.equal(a, b)
    assert L.t == snap["t"] and torch.equal(L.gen.get_state(), snap["gen"])
    for a, b in zip(L.W, snap["W"]):
        assert torch.equal(a, b)


def test_closed_form_head_is_admissible_and_learns():
    L = TransactionalLearner(5, 2, hidden=(64, 64), proj="both", head_mode="closed_form", lr=1e-3, steps=2,
                             protect_n=8, seed=0, cf_lam=1e-6)
    tasks = _stream(tasks=3)
    for x, y in tasks:
        for s in range(0, len(x), 16):
            L.observe(x[s:s + 16], y[s:s + 16])
        L.end_task()
    assert L.anchor_drift()["max_rel"] < 1e-10
    x, y = tasks[-1]
    r2 = 1 - ((L.predict(x) - y) ** 2).mean() / y.var()
    assert r2 > 0.5


def test_silent_growth_keeps_anchors_bitwise():
    L = TransactionalLearner(5, 2, hidden=(16, 16), proj="both", lr=1e-2, steps=2, protect_n=8, seed=0, grow=4)
    for x, y in _stream(tasks=2):
        for s in range(0, len(x), 16):
            L.observe(x[s:s + 16], y[s:s + 16])
        before = L.predict(L.anchors_x) if len(L.anchors_x) else None
        L.end_task()
        if before is not None and len(before):
            after = L.predict(L.anchors_x[:len(before)])
            assert np.abs(after - before).max() < 1e-12
    assert L.W[0].shape[0] == 16 + 8


def test_state_roundtrip_and_config_refusal():
    L = TransactionalLearner(5, 2, hidden=(16,), proj="both", seed=0)
    x, y = _stream(tasks=1)[0]
    L.observe(x[:16], y[:16])
    L.end_task()
    sd = L.state_dict()
    L2 = TransactionalLearner(5, 2, hidden=(16,), proj="both", seed=0)
    L2.load_state_dict(sd)
    assert (L2.predict(x) == L.predict(x)).all()
    L3 = TransactionalLearner(5, 2, hidden=(16,), proj="grad", seed=0)
    with pytest.raises(ValueError):
        L3.load_state_dict(sd)                                 # R2-PROT H3 B4: never load into another operator
