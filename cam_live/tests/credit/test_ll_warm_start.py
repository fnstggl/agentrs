"""LL: warm start from acquired intelligence (amendments 2026-11-29b 3E, 2026-11-29c 6), CPU, tiny backbone + debug
core.

* ``weights``: every tensor of the source is in the new agent (R_psi's lifetime context excepted: reset, as a fresh
  agent's), and nothing else is - no optimizer state, calibration, schedules, records, replay or fast evidence; the
  new agent's decision-0 inputs equal those of an otherwise identical fresh agent;
* ``lifetime``: weights, optimizer states, schedules and calibration continue; the run keeps its own (fresh) ledger
  and store, the outcome-ledger head check does not block the new objective, and integrity holds for the run's own
  ledger on a later save / load; retention anchors travel with the records they need;
* provenance in ``init_from.json``, the checkpoint manifest (``init_from`` and ``parent``) and run.json;
* an architecture-signature mismatch is refused before anything is loaded, with a message naming the difference;
* the learner process applies a staged warm start (runtime ``loop_service``).
"""
from __future__ import annotations

import argparse
import json
import os
import signal

import pytest
import torch

from cam_live.agent import CamLiveAgent
from cam_live.contracts import SimClock
from cam_live.credit import checkpoint as ck
from cam_live.diagnostics.world import LabVerifier, LabWorld, lab_task
from int_helpers import DriverState, agent_config, drive, lab_config

LIFE_BUFFERS = ("heads.reward.lifetime.state", "heads.reward.lifetime.steps")


def _agent(path, seed=0, objective="obj_new", **kw):
    clock = SimClock()
    world = LabWorld(lab_config(seed + 3), clock)
    a = CamLiveAgent(agent_config(seed, use_backbone=False, planner=False, **kw), str(path), clock=clock)
    a.attach_verifier(LabVerifier(world))
    a.set_objective(lab_task(world, objective))
    return a, world, clock


def _flat(model):
    return {n: t for d in ck.collect_weights(model).values() for n, t in d.items()}


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    """An agent that has lived one objective (learning ran), with anchors and calibration, saved."""
    root = tmp_path_factory.mktemp("src")
    a, world, clock = _agent(root / "run", objective="obj_src")        # a run: <run>/learner, <run>/checkpoints
    drive(a, world, clock, LabVerifier(world), DriverState(), 10)
    recs = [r for r in a.store.all() if r.result is not None]
    a.meta.admit_measurements(recs)                                         # signed measurements: a non-empty ledger
    assert len(a.meta.ledger) > 0
    a.anchors.add(a.model, a.store, recs[-3:], family="lab/src")          # retention replay state
    a.novelty_pool = [3.0, 7.0]
    a.lifetime = 2
    a.heads.scaler.update("lab.metric", 4.0)
    a.meta.mixer.mix = 0.75
    la = getattr(a.decider, "la", None)                                      # LA's calibration (agent JSON "la")
    if la is not None:
        la.counters["decisions"] = 7
        la.pending["d_src"] = {"op": "x"}                                    # a source decision awaiting its outcome
    with torch.no_grad():                                                   # the lifetime context has moved
        a.meta.reward.lifetime.state.add_(0.5)
    for opt in a.learner.optimizers.values():                               # optimizer state exists in every group
        for g in opt.param_groups:
            for p in g["params"]:
                p.grad = torch.full_like(p, 1e-3)
        opt.step()
        opt.zero_grad(set_to_none=True)
    path = str(root / "run" / "checkpoints" / "ckpt_00000004")
    a.save(path)
    info = {"path": path, "weights": _flat(a.model), "anchors": sorted(a.anchors.refs), "life": a.meta._life,
            "counters": dict(a.learner.counters), "mixer": a.meta.mixer.state_dict(),
            "prior_cal": json.dumps(a.decider.prior_calibration.state_dict(), sort_keys=True, default=str),
            "optim": {n: {pn: {k: v.clone() for k, v in s.items() if isinstance(v, torch.Tensor)}
                          for pn, s in ck.optimizer_state(o, a.model)["state"].items()}
                      for n, o in a.learner.optimizers.items()},
            "n_records": a.store.count(), "ledger": len(a.meta.ledger), "la": la is not None}
    a.close()
    return info


def test_weights_mode_loads_the_weights_and_nothing_else(source, tmp_path):
    fresh, _, _ = _agent(tmp_path / "fresh")
    e, world, clock = _agent(tmp_path / "e")
    try:
        g0 = torch.get_rng_state()
        rep = e.init_from(source["path"], "weights")
        assert torch.equal(torch.get_rng_state(), g0)                        # no global randomness consumed
        assert rep["mode"] == "weights" and rep["weights"]["loaded"] > 0 and not rep["weights"]["new"]
        assert rep["tensors_at_start"]["checked"] == len(source["weights"])
        assert set(rep["tensors_at_start"]["differ"]) <= set(LIFE_BUFFERS)         # reset by design, nothing else
        got, ff = _flat(e.model), _flat(fresh.model)
        for n, t in source["weights"].items():
            want = ff[n] if n in LIFE_BUFFERS else t
            assert torch.equal(got[n], want), n
        assert any(not torch.equal(source["weights"][n], ff[n]) for n in ff)       # the source had learned
        # nothing but the weights
        assert all(not o.state for o in e.learner.optimizers.values())
        assert not e.meta.optimizer.state
        assert e.store.count() == 0 and len(e.meta.ledger) == 0 and not e.meta.events
        assert e.anchors.refs == {} and e.lifetime == 0 and e.novelty_pool == [0.0, 0.0]
        assert e.heads.scaler.stats == {} and e.meta.mixer.state_dict() == fresh.meta.mixer.state_dict()
        assert dict(e.learner.counters) == dict(fresh.learner.counters)
        assert json.dumps(e.decider.prior_calibration.state_dict(), sort_keys=True, default=str) == \
            json.dumps(fresh.decider.prior_calibration.state_dict(), sort_keys=True, default=str)
        assert all(e.learner.fast_state.n_updates(k) == 0 for k in ("count", "real", "binary"))
        if source["la"]:                                                    # arm E starts from LA's prior
            assert e.decider.la.counters.get("decisions", 0) == 0 and not e.decider.la.pending
        assert e.meta.placebos is None or e.meta.placebos.mods[0].state_dict()["out.weight"].equal(
            e.meta.reward.state_dict()["out.weight"])                           # controls start at this run's R_psi
        # decision-0 inputs equal those of an otherwise identical fresh agent (paired arms E / fresh)
        assert e._digest() == fresh._digest() and e._goal_text() == fresh._goal_text()
        # it runs, and its checkpoints name where its lifetime began
        drive(e, world, clock, LabVerifier(world), DriverState(), 3)
        cid = e.save(str(tmp_path / "e_ckpt"))
        man = json.load(open(tmp_path / "e_ckpt" / ck.MANIFEST))
        assert cid and man["init_from"]["mode"] == "weights"
        assert man["init_from"]["checkpoint_id"] == "ckpt_00000004" and "weights warm start" in man["parent"]
        assert json.load(open(os.path.join(e.dir, "init_from.json")))["mode"] == "weights"
    finally:
        e.close()
        fresh.close()


def test_lifetime_mode_continues_the_lifetime_with_its_own_ledger(source, tmp_path):
    from cam_live.reward.integrity import IntegrityError
    c, _, _ = _agent(tmp_path / "plain", objective="obj_next")
    try:                                    # why a resume cannot start a new run: the source's ledger head is not here
        with pytest.raises(IntegrityError):
            c.load(source["path"])
    finally:
        c.close()
    src_run = os.path.dirname(os.path.dirname(source["path"]))
    listing = lambda: sorted((os.path.relpath(os.path.join(d, f), src_run), os.stat(os.path.join(d, f)).st_mtime_ns)
                             for d, _, fs in os.walk(src_run) for f in fs)
    before = listing()
    a, world, clock = _agent(tmp_path / "l", objective="obj_next")
    try:
        rep = a.init_from(source["path"], "lifetime")
        assert listing() == before                                  # the source run is only read
        assert rep["tensors_at_start"]["differ"] == [] and rep["tensors_at_start"]["checked"] == len(source["weights"])
        assert rep["optimizer_tensors_at_start"]["n_differ"] == 0 and rep["optimizer_tensors_at_start"]["equal"] > 0
        got = _flat(a.model)
        assert all(torch.equal(got[n], t) for n, t in source["weights"].items())   # incl. the lifetime context
        for name, st in source["optim"].items():                                  # optimizer moments continue
            now = ck.optimizer_state(a.learner.optimizers[name], a.model)["state"]
            assert set(now) == set(st), name
            assert all(torch.equal(now[p][k], v) for p, s in st.items() for k, v in s.items())
        assert {k: a.learner.counters[k] for k in source["counters"]} == source["counters"]
        assert a.meta.mixer.state_dict() == source["mixer"] and a.meta._life == source["life"] + 1
        assert a.lifetime == 3 and a.novelty_pool == [3.0, 7.0] and "lab.metric" in a.heads.scaler.stats
        assert json.dumps(a.decider.prior_calibration.state_dict(), sort_keys=True, default=str) == source["prior_cal"]
        # the run's own ledger, store and records: only the anchored records were copied, for retention replay
        assert len(a.meta.ledger) == 0 and not a.meta.events and source["ledger"] > 0
        assert sorted(a.anchors.refs) == source["anchors"]
        assert a.store.count() == len(source["anchors"]) < source["n_records"]
        assert all(a.store.get(i) is not None for i in source["anchors"])
        assert rep["providers"]["retention"]["copied"] == len(source["anchors"])
        assert all(a.learner.fast_state.n_updates(k) == 0 for k in ("count", "real", "binary"))
        assert a.task.objective_id == "obj_next"
        if source["la"]:                                                    # LA's calibration continues, its pending
            assert a.decider.la.counters["decisions"] == 7 and not a.decider.la.pending      # source decisions do not
        drive(a, world, clock, LabVerifier(world), DriverState(), 3)
        a.save(str(tmp_path / "l_ckpt"))
        man = json.load(open(tmp_path / "l_ckpt" / ck.MANIFEST))
        assert man["init_from"]["mode"] == "lifetime" and man["init_from"]["identity_sha256"]
        head = a.meta.ledger.head
    finally:
        a.close()
    # integrity holds for the run's own ledger: a restart loads its checkpoint (the head check passes)
    b, _, _ = _agent(tmp_path / "l", objective="obj_next")
    try:
        b.load(str(tmp_path / "l_ckpt"))
        assert b.init_provenance["mode"] == "lifetime" and b.meta.ledger.head == head
    finally:
        b.close()


def test_architecture_mismatch_is_refused_before_anything_is_loaded(source, tmp_path):
    clock = SimClock()
    cfg = agent_config(0, use_backbone=False, planner=False)
    cfg.core.d_model = cfg.core.d_model * 2
    a = CamLiveAgent(cfg, str(tmp_path / "x"), clock=clock)
    try:
        before = ck.tensor_hash(_flat(a.model))
        with pytest.raises(ck.WarmStartMismatch) as e:
            a.init_from(source["path"], "weights")
        assert "core.d_model" in str(e.value) and "Nothing was loaded" in str(e.value)
        assert ck.tensor_hash(_flat(a.model)) == before
    finally:
        a.close()
    sig = {"backbone": {"name": "Qwen/Qwen3-4B"}, "d_sem": 7680, "heads": {"a": {"type": "X", "params": 3}},
           "nn": {"gen_batch": 16}, "core": {"n_layers": 6}}
    cur = {"backbone": {"name": "ornith-ai/Ornith-1.5-9B"}, "d_sem": 8192, "nn": {"gen_batch": 8, "new_opt": 1},
           "core": {"n_layers": 6, "added": 0},
           "heads": {"a": {"type": "X", "params": 5}, "b": {"type": "Y", "params": 1}}}
    problems, notes, heads = ck.warm_signature_check(sig, cur)
    assert heads == {"new": ["b"], "dropped": []} and any("new head b" in n for n in notes)
    assert sorted(p.split(":")[0] for p in problems) == ["backbone.name", "d_sem"]     # only real incompatibilities
    assert any(n.startswith("added setting nn.new_opt") for n in notes)              # additions are noted
    assert any(n.startswith("added setting core.added") for n in notes)
    assert any(n.startswith("changed setting nn.gen_batch") for n in notes) and any("head a changed" in n for n in notes)
    assert ck.warm_signature_check({"heads": {"a": {"type": "X"}}}, {"heads": {"a": {"type": "Z"}}})[0]
    src = ck.WarmSource("/x", "checkpoint", "ckpt_1", "", sig)
    assert "migration, not a warm start" in ck.warm_mismatch_message(src, problems)
    assert ck.warm_signature_check(sig, cur, allow=("backbone.", "d_sem"))[0] == []


def test_staged_copy_and_the_learner_process_apply_the_warm_start(source, tmp_path):
    import int2_factory
    from cam_live.runtime.cli import _stage_warm_start
    from cam_live.runtime.loop_service import run_service
    run = tmp_path / "run"
    cfg = agent_config()
    ns = argparse.Namespace(init_from=os.path.dirname(os.path.dirname(source["path"])), init_mode="weights",
                            init_allow=[])
    bad = argparse.Namespace(init_from=source["path"], init_mode="", init_allow=[])
    assert _stage_warm_start(bad, cfg, str(run), False) == 2
    prov = _stage_warm_start(ns, cfg, str(run), False)                    # a run directory: its newest checkpoint
    assert prov["checkpoint_id"] == "ckpt_00000004" and prov["staged"] == str(run / "init" / "weights")
    assert os.path.isfile(run / "init" / "weights" / "weights.safetensors")
    assert not os.path.exists(run / "init" / "weights" / "aux.pt")      # weights only: nothing else is copied
    assert json.load(open(run / "init" / "source.json"))["path"] == source["path"]
    from cam_live.runtime.cli import _warm_check                       # what --preflight-only reports (no copy)
    chk = _warm_check(argparse.Namespace(init_from=source["path"], init_mode="lifetime", init_allow=[]), cfg)
    assert chk["ok"] and chk["checkpoint_id"] == "ckpt_00000004" and chk["verified"]
    assert _warm_check(argparse.Namespace(init_from=str(run / "init" / "weights"), init_mode="lifetime",
                                          init_allow=[]), cfg) == 3      # lifetime needs a complete checkpoint
    other = agent_config()
    other.backbone.name = "ornith-ai/Ornith-1.5-9B"
    assert _warm_check(argparse.Namespace(init_from=source["path"], init_mode="weights", init_allow=[]), other) == 3
    with pytest.raises(ck.WarmStartError):
        ck.stage_warm_source(source["path"], str(run), "weights")       # once per run
    with open(run / "run.json", "w") as f:
        json.dump({"init_from": prov}, f)
    world = LabWorld(lab_config(5), SimClock())
    task = lab_task(world, "obj_warm_service")
    task.success = {**task.success, "verifier": "labworld"}
    task.limits.max_decisions = 3
    old = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1)}
    try:
        run_service(str(run), task, cfg, agent_factory="int2_factory:build", inproc=True, max_iterations=6,
                    block=False)
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    agent = int2_factory.SEEN["agent"]
    try:
        assert agent.init_provenance["mode"] == "weights"
        assert agent.init_provenance["copied_from"]["path"] == source["path"]
        applied = json.load(open(run / "learner" / "init_from.json"))
        assert applied["weights"]["loaded"] == len(source["weights"]) and applied["mode"] == "weights"
        cks = sorted(os.listdir(run / "checkpoints"))
        man = json.load(open(run / "checkpoints" / cks[-1] / ck.MANIFEST))
        assert man["init_from"]["mode"] == "weights"
    finally:
        agent.close()
    st = tmp_path / "busy"
    os.makedirs(st)
    open(st / "state.json", "w").write("{}")
    assert _stage_warm_start(argparse.Namespace(init_from=source["path"], init_mode="lifetime", init_allow=[]),
                             cfg, str(st), False) == 3


def test_a_superset_architecture_continues_the_lifetime(source, tmp_path):
    """Code improvements add heads / modules (EU's consequence and horizon heads, here): every pre-existing tensor
    loads, the added ones keep their fresh initial values, both are recorded; nothing is refused."""
    def grown(path):
        clock = SimClock()
        cfg = agent_config(0, use_backbone=False, planner=False)
        cfg.sections["consequence"] = {"enabled": True, "exec_source": True, "record_cut": 3}
        cfg.sections["horizon"] = {"enabled": True}
        world = LabWorld(lab_config(3), clock)
        a = CamLiveAgent(cfg, str(path), clock=clock)
        a.attach_verifier(LabVerifier(world))
        a.set_objective(lab_task(world, "obj_grown"))
        return a, world, clock
    fresh, _, _ = grown(tmp_path / "fresh")
    try:
        for mode in ("weights", "lifetime"):
            a, world, clock = grown(tmp_path / mode)
            try:
                rep = a.init_from(source["path"], mode)
                got, ff = _flat(a.model), _flat(fresh.model)
                added = sorted(set(got) - set(source["weights"]))
                assert added and all(n.startswith(("heads.predict_consequence.", "heads.predict_horizon."))
                                     for n in added)
                assert sorted(rep["weights"]["new"]) == added and rep["weights"]["dropped"] == []
                assert all(torch.equal(got[n], ff[n]) for n in added)             # fresh initial values
                assert all(torch.equal(got[n], t) for n, t in source["weights"].items()
                           if mode == "lifetime" or n not in LIFE_BUFFERS)          # every pre-existing tensor
                tens = a.init_provenance["tensors"]
                assert tens["loaded"] == len(source["weights"]) and "heads.predict_consequence.inp" in \
                    tens["initialised_fresh"]
                assert any("new head predict_consequence" in n for n in a.init_provenance["signature_notes"])
                drive(a, world, clock, LabVerifier(world), DriverState(), 2)
            finally:
                a.close()
    finally:
        fresh.close()


def test_weights_mode_decision0_inputs_equal_a_fresh_agents(tmp_path):
    """LL / LA: the warm start carries nothing into the proposer's inputs. By default (``agent.proposer_policy_order``
    false) the decision-0 prompts of a fresh and a weights-mode agent are byte-identical and their inputs hashes
    equal (``competence.pair_check``). With the experimental option true the trainable policy re-ranks the prompt's
    tools (S-6b): the prompt then differs in tool order only and the inputs (environment's order) stay equal."""
    from cam_live.eval.competence import pair_check

    def mk(name, **kw):
        clock = SimClock()
        world = LabWorld(lab_config(3), clock)
        a = CamLiveAgent(agent_config(0, use_backbone=True, planner=False, keep_prompts=True, id_salt="pair", **kw),
                         str(tmp_path / name), clock=clock)
        a.attach_verifier(LabVerifier(world))
        a.set_objective(lab_task(world, "obj_pair"))
        return a, world

    src, w = mk("src")
    with torch.no_grad():                              # acquired weights whose policy ranks the tools differently
        for p in src.model.head("predict_policy").parameters():
            p.add_(torch.randn(p.shape, generator=torch.Generator().manual_seed(1)) * 0.5)
    src.save(str(tmp_path / "ckpt"))
    src.close()

    def decision0(name, warm, **kw):
        a, world = mk(name, **kw)
        try:
            if warm:
                a.init_from(str(tmp_path / "ckpt"), "lifetime" if warm == "lifetime" else "weights")
            a.ingest(list(world.observe()))
            d = a.select(a.evaluate(a.propose(world.discover_tools(), 8)))
            st = a.last["proposal"]["stats"]
            run = tmp_path / f"{name}_run"
            os.makedirs(run / "obj00")
            with open(run / "obj00" / "decisions.jsonl", "w") as f:
                f.write(json.dumps({"data": {"decision": json.loads(json.dumps(d.to_dict(), default=str))}}) + "\n")
            res = tmp_path / f"{name}.json"
            json.dump({"run_dir": str(run), "python_hash_seed": "0", "ports": {},
                       "objectives": [{"family": "LAB", "problem": "pair"}]}, open(res, "w"))
            return st, str(res)
        finally:
            a.close()

    fs, fres = decision0("fresh", False)                                # the default: environment order
    ws, wres = decision0("warm", True)
    assert fs["prompt_text"] == ws["prompt_text"] and fs["prompt_order"] == ws["prompt_order"] == "environment"
    assert fs["inputs_sha256"] == ws["inputs_sha256"] == fs["prompt_inputs_sha256"]
    assert pair_check([fres, wres], inputs_only=True)["ok"]
    ls, _ = decision0("life", "lifetime")                              # lifetime mode: the run's own records too
    assert ls["prompt_text"] == fs["prompt_text"]
    fs2, fres2 = decision0("fresh_pol", False, proposer_policy_order=True)  # the experimental option
    ws2, wres2 = decision0("warm_pol", True, proposer_policy_order=True)
    assert fs2["inputs_sha256"] == ws2["inputs_sha256"] == fs["inputs_sha256"]
    assert sorted(fs2["prompt_tools"]) == sorted(ws2["prompt_tools"])
    assert fs2["prompt_tools"] != ws2["prompt_tools"] and fs2["prompt_sha256"] != ws2["prompt_sha256"]  # learned order
    assert pair_check([fres2, wres2], inputs_only=True)["ok"]
