"""AU follow-up (2026-11-29), on CUDA: moving the learner off the GPU while the lease is not held loses nothing.

``runtime.gpu_cycle.GpuOffload`` moves the integrated agent's modules (backbone, core, heads), gradients, buffers
and optimizer states to host memory and back. Tested here: after the round trip every tensor of the learner is
bitwise what it was, on the device it was on; the agent then makes exactly the decisions -- operations, arguments,
probabilities to the last bit, learning steps, model versions -- of an identical agent that never left the GPU; the
GPU memory is given back while offloaded. ``-m "gpu or slow"`` runs both (they take the shared GPU lock once, in a
fixture); the second loads the real configuration (Qwen3-4B + 50m core; gpu and slow), measures the reload cost and
writes docs/evidence/AU/gpu_offload/real_config.json.
"""
from __future__ import annotations

import json
import os
import random
import tempfile
import time

import numpy as np
import pytest
import torch

from cam_live.agent import CamLiveAgent
from cam_live.contracts import SimClock
from cam_live.diagnostics.world import LabVerifier, LabWorld, lab_task
from cam_live.runtime.gpu_cycle import GpuOffload
from int_helpers import DriverState, agent_config, drive, lab_config

#: the first test waits in the shared GPU lock's queue (other tenants hold it up to ~15 min each)
pytestmark = pytest.mark.timeout(7200)

EVIDENCE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "docs", "evidence", "AU",
                                        "gpu_offload"))


@pytest.fixture(scope="module")
def shared_gpu():
    """The machine's shared GPU lock (queued, as every tenant takes it), held once for this module's tests (one
    wait in the queue; both together hold it for a few minutes)."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    from cam_live.nn.gpu import gpu_lock
    with gpu_lock(min_free_gb=14.0):
        yield
        torch.cuda.empty_cache()


def _learner_tensors(agent) -> dict:
    """The learner's tensors, listed independently of GpuOffload's own search: the model's state dict, its
    gradients, every optimizer's state (credit learner, consequence refresher)."""
    out = {f"model.{k}": v for k, v in agent.model.state_dict(keep_vars=True).items()}
    out.update({f"grad.{k}": p.grad for k, p in agent.model.named_parameters() if p.grad is not None})
    opts = {f"learner.{g}": o for g, o in agent.learner.optimizers.items()}
    cq = getattr(agent, "_cq_refresher", None)          # False until the consequence refresher is built
    if getattr(cq, "opt", None) is not None:
        opts["consequence"] = cq.opt
    for name, o in opts.items():
        for i, st in enumerate(o.state.values()):
            for k, v in st.items():
                if isinstance(v, torch.Tensor):
                    out[f"opt.{name}.{i}.{k}"] = v
    return out


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8).clone()


def _snapshot(ts: dict) -> dict:
    return {k: (v.device, v.dtype, tuple(v.shape), _bits(v)) for k, v in ts.items()}


def _assert_same(before: dict, ts: dict) -> None:
    assert set(ts) == set(before)
    for k, (dev, dtype, shape, bits) in before.items():
        t = ts[k]
        assert (t.device, t.dtype, tuple(t.shape)) == (dev, dtype, shape), k
        assert torch.equal(_bits(t), bits), k


def _episode(root, *, offload: bool, n1: int = 8, n2: int = 8):
    root.mkdir(parents=True, exist_ok=True)
    cfg = agent_config(seed=0, id_salt="offload-pair")
    cfg.device = "cuda"
    clock = SimClock()
    agent = CamLiveAgent(cfg, tempfile.mkdtemp(dir=str(root)), clock=clock)
    try:
        assert agent.model.device.type == "cuda"
        world = LabWorld(lab_config(300, target=30), clock)
        ver = LabVerifier(world)
        agent.attach_verifier(ver)
        task = lab_task(world, "assigned_0")
        agent.set_objective(task)
        state = DriverState()
        out = drive(agent, world, clock, ver, state, n1)
        report = {}
        if offload:
            ts = _learner_tensors(agent)
            assert any(v.is_cuda for v in ts.values())
            assert any(k.startswith("opt.") for k in ts)                          # optimizer state exists
            before = _snapshot(ts)
            off = GpuOffload(agent)
            torch.cuda.synchronize()
            alloc0 = torch.cuda.memory_allocated()
            info = off.offload()
            assert off.offloaded and info["moved_bytes"] > 0
            assert not any(v.is_cuda for v in _learner_tensors(agent).values())    # nothing left on the GPU
            alloc1 = torch.cuda.memory_allocated()
            assert alloc0 - alloc1 >= 0.9 * info["moved_bytes"]                      # and the memory is given back
            back = off.restore()
            _assert_same(before, _learner_tensors(agent))                             # bitwise, same devices
            assert abs(torch.cuda.memory_allocated() - alloc0) <= 64 << 10          # all back (allocator rounding)
            report = {"offload": info, "restore": back, "allocated_before": alloc0, "allocated_offloaded": alloc1}
        out += drive(agent, world, clock, ver, state, n2)
        seq = [(d["operation"], d["arguments"], [float(x).hex() for x in d["probabilities"]], d["rule"],
                d["n_updates"], d["model_version"], d["reward_version"]) for d in out]
        final = _snapshot(_learner_tensors(agent))
        return seq, final, float(ver.verify(task).value), report
    finally:
        agent.close()


@pytest.mark.gpu
def test_the_decision_after_a_reload_is_bitwise_identical_and_no_learner_state_is_lost(shared_gpu, tmp_path):
    seq_a, final_a, v_a, rep = _episode(tmp_path / "a", offload=True)
    seq_b, final_b, v_b, _ = _episode(tmp_path / "b", offload=False)
    torch.cuda.empty_cache()
    assert rep["offload"]["tensors"] > 0
    assert len(seq_a) == 16 and sum(s[4] for s in seq_a[8:]) > 0          # it went on learning after the reload
    assert seq_a == seq_b, next((i, a, b) for i, (a, b) in enumerate(zip(seq_a, seq_b)) if a != b)
    assert v_a == v_b
    # the learner the reloaded agent ended with is bitwise the one of the agent that never left the GPU
    assert set(final_a) == set(final_b)
    assert all(torch.equal(final_a[k][3], final_b[k][3]) for k in final_a)


@pytest.mark.gpu
@pytest.mark.slow
def test_real_configuration_reload_cost_and_identical_outputs(shared_gpu):
    """The live configuration's model: how long the round trip takes, how much GPU memory it gives back, and that
    the predictions and the decision after a reload are bitwise those before it."""
    from cam_live.config import CamLiveConfig
    from cam_live.contracts import RunFiles
    from cam_live.diagnostics.world import LabVerifier, LabWorld, lab_task
    from cam_live.nn.model import build_model
    from cam_live.predict import diagnose as G
    from cam_live.predict import labdata as L
    from cam_live.predict import policy as P
    from cam_live.predict.candidates import schema_candidates
    from cam_live.predict.heads import attach_heads
    from cam_live.predict.predictor import Predictor
    from cam_live.predict.registry import PredictionRegistry
    from cam_live.diagnostics.collect import obs_item

    with tempfile.TemporaryDirectory() as tmp:
        t0 = time.time()
        model = build_model(CamLiveConfig(device="cuda"))
        heads = attach_heads(model)
        load_s = time.time() - t0
        # optimizer state as the learner has it (AdamW over every trainable tensor, after one step)
        train = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(train, lr=1e-6)
        sum((p.float() ** 2).mean() for p in train).backward()
        opt.step()

        class Learner:                                        # the object the runtime would hand to GpuOffload
            pass
        holder = Learner()
        holder.model, holder.heads, holder.opt = model, heads, opt
        world = LabWorld(L.lab_config(seed=11))
        clock, task = world.clock, lab_task(world)
        registry = PredictionRegistry(os.path.join(tmp, RunFiles.PREDICTIONS), clock)
        ctx = [obs_item(o) for o in world.observe()]
        cands = schema_candidates(world.discover_tools(), per_tool=6)
        queries = G.act_queries()

        def decide():
            model.backbone._cache.clear()                     # the backbone itself runs (no cached embeddings)
            torch.manual_seed(0)                              # the Thompson draws use the global generators
            random.seed(0)
            np.random.seed(0)
            pred = Predictor(model, model.new_fast_state(), registry, clock, heads=heads)
            evs = pred.evaluate_candidates(ctx, task.objective, cands, queries, validate=world.validate_action)
            acts = [e for e in evs if e.action.operation == "lab.act"]
            dec = P.DecisionMaker(model, heads=heads, clock=clock, seed=0).select(acts, P.RULE_THOMPSON,
                                                                                  objective_id=task.objective_id)
            nums = [(e.action.operation, json.dumps(e.action.arguments, sort_keys=True),
                     [(float(p.dist.mean).hex(), float(p.dist.epistemic_std).hex()) for p in e.predictions])
                    for e in evs]
            return nums, dec.chosen_index, [float(x).hex() for x in dec.probabilities]

        with torch.no_grad():
            first = decide()
            assert decide() == first                          # deterministic to begin with
        before = _snapshot({**{f"m.{k}": v for k, v in model.state_dict(keep_vars=True).items()},
                            **{f"o.{i}.{k}": v for i, st in enumerate(opt.state.values()) for k, v in st.items()
                               if isinstance(v, torch.Tensor)}})
        torch.cuda.synchronize()
        alloc0, reserved0 = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
        off = GpuOffload(holder)
        rounds = []
        for _ in range(3):
            info = off.offload()
            alloc1, reserved1 = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
            back = off.restore()
            rounds.append({"offload_s": info["seconds"], "restore_s": back["seconds"],
                           "moved_bytes": info["moved_bytes"], "freed_bytes": info["freed_bytes"],
                           "allocated_while_offloaded": alloc1, "reserved_while_offloaded": reserved1})
        after = {**{f"m.{k}": v for k, v in model.state_dict(keep_vars=True).items()},
                 **{f"o.{i}.{k}": v for i, st in enumerate(opt.state.values()) for k, v in st.items()
                    if isinstance(v, torch.Tensor)}}
        _assert_same(before, after)
        with torch.no_grad():
            again = decide()
        report = {"backbone": model.backbone.name, "load_seconds": round(load_s, 1),
                  "allocated_before": alloc0, "reserved_before": reserved0, "rounds": rounds,
                  "longest_restore_s": max(r["restore_s"] for r in rounds),
                  "reload_bound": "GpuOffload.after_s: offload only after max(gpu_offload_after_s, "
                                  "longest_restore_s / 0.05) without the lock",
                  "outputs_bitwise_identical_after_reload": again == first,
                  "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                  "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        del model, heads, opt, holder, train
        torch.cuda.empty_cache()
    os.makedirs(EVIDENCE, exist_ok=True)
    with open(os.path.join(EVIDENCE, "real_config.json"), "w") as f:
        json.dump(report, f, indent=1)
    assert again == first
    assert all(r["freed_bytes"] >= 0.9 * r["moved_bytes"] for r in rounds)
    assert report["longest_restore_s"] < 60.0


@pytest.mark.gpu
def test_no_room_on_the_host_keeps_the_model_resident_and_a_failed_reload_leaves_it_wholly_on_the_host(
        shared_gpu, monkeypatch):
    from cam_live.runtime import gpu_cycle

    class Learner:
        pass
    a = Learner()
    a.model = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.LayerNorm(256)).to("cuda")
    a.opt = torch.optim.AdamW(a.model.parameters())
    a.model(torch.ones(2, 256, device="cuda")).sum().backward()
    a.opt.step()
    before = _snapshot(dict(list(a.model.state_dict(keep_vars=True).items())
                            + [(f"opt{i}{k}", v) for i, st in enumerate(a.opt.state.values()) for k, v in st.items()
                               if isinstance(v, torch.Tensor)]))
    off = GpuOffload(a)
    monkeypatch.setattr(gpu_cycle, "host_room_bytes", lambda: 1 << 20)          # 1 MiB free on the host
    info = off.offload()
    assert "skipped" in info and not off.offloaded
    assert all(p.is_cuda for p in a.model.parameters())
    assert off.offload() == {}                                                   # reported once, not every sleep
    monkeypatch.setattr(gpu_cycle, "host_room_bytes", lambda: None)
    off._last_skip = 0.0
    assert off.offload()["moved_bytes"] > 0 and off.offloaded

    class Unmovable:                                       # an offloaded tensor whose copy back fails (as on OOM)
        device = torch.device("cpu")

        @property
        def data(self):
            return torch.zeros(1)

        @data.setter
        def data(self, v):
            raise RuntimeError("CUDA out of memory (test)")
    off._moved.insert(len(off._moved) // 2, (Unmovable(), torch.device("cuda")))
    with pytest.raises(RuntimeError):
        off.restore()
    assert off.offloaded
    assert not any(p.is_cuda for p in a.model.parameters())                    # wholly on the host, none half-back
    assert not any(v.is_cuda for st in a.opt.state.values() for v in st.values() if isinstance(v, torch.Tensor))
    off._moved = [m for m in off._moved if not isinstance(m[0], Unmovable)]
    off.restore()
    _assert_same(before, dict(list(a.model.state_dict(keep_vars=True).items())
                              + [(f"opt{i}{k}", v) for i, st in enumerate(a.opt.state.values())
                                 for k, v in st.items() if isinstance(v, torch.Tensor)]))
