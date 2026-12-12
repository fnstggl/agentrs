"""Audit round 2, item 5: verification tests that PASS at commit 764581e92 (claims that held under attack)."""
import hashlib

import pytest

from audit2_control_helpers import (CONTEXT_HEADER, audit2_load, audit2_preset_run, audit2_run, audit2_seed_root,
                                    audit2_seeded)
from ctl_helpers import GET_ACCOUNTS, GET_MAIL, K_QUOTE, Script, WorkspaceDev, quote
from swm2.control import ControlConfig
from swm2.knowledge import Repository

OK_STEPS = [GET_MAIL, GET_ACCOUNTS, quote(15, policy_message="M_2001")]


@pytest.mark.parametrize("arm", ["R2", "R4", "R5", "R6", "no_retrieval", "direct_no_lookup", "irrelevant_context",
                                 "procedures_only", "trajectories_only"])
def test_empty_store_arm_is_message_and_tool_identical_to_r0_when_no_call_fails(tmp_path, arm):
    base, _ = audit2_preset_run("R0", tmp_path / "r0", OK_STEPS)
    got, _ = audit2_preset_run(arm, tmp_path / arm, OK_STEPS)
    assert len(got.seen) == len(base.seen)
    for a, b in zip(got.seen, base.seen):
        assert a["messages"] == b["messages"] and a["tools"] == b["tools"]


def test_no_retrieval_on_a_learned_store_is_identical_to_r0_when_no_call_fails(tmp_path):
    from swm2.control import presets
    from swm2.core import SWMv2
    seed = audit2_seed_root(tmp_path)
    base, _ = audit2_preset_run("R0", tmp_path / "r0", OK_STEPS)
    sc = Script(list(OK_STEPS))
    import shutil
    shutil.copytree(seed, tmp_path / "nr")
    swm = SWMv2.load(tmp_path / "nr", config=presets.get("no_retrieval", l3_every=0).config, executor_llm=sc,
                     is_read=WorkspaceDev.is_read)
    swm.step(WorkspaceDev(), "quote-acme")
    for a, b in zip(sc.seen, base.seen):
        assert a["messages"] == b["messages"] and a["tools"] == b["tools"]


def test_online_context_never_rewrites_a_message_that_was_already_sent(tmp_path):
    seed = audit2_seed_root(tmp_path)
    sc = Script([GET_MAIL, quote(15), GET_ACCOUNTS, quote(15, approver="lead")])
    swm = audit2_load(seed, tmp_path, "sys", sc)
    swm.step(WorkspaceDev(), "quote-acme@approver")
    assert any(CONTEXT_HEADER in str(m.get("content")) for m in sc.seen[-1]["messages"])  # notes were injected
    for prev, cur in zip(sc.seen, sc.seen[1:]):
        n = len(prev["messages"])
        assert cur["messages"][:n] == prev["messages"]  # strict prefix: prompt-cache safe
        assert cur["tools"] == prev["tools"]


def test_nothing_persistent_changes_between_task_start_and_the_last_executor_turn(tmp_path):
    seed = audit2_seed_root(tmp_path)
    states = []

    def snap(root):
        h = hashlib.sha256()
        for sub in ("control", "knowledge/entries", "smap", "experience/raw", "ckpt"):
            d = root / sub
            for p in sorted(d.rglob("*")) if d.exists() else []:
                if p.is_file() and not p.name.startswith(".") and "tmp" not in p.name:
                    h.update(str(p.relative_to(root)).encode() + b"\0" + p.read_bytes())
        return h.hexdigest(), Repository.open(root / "knowledge").head

    class Watching(Script):
        def chat(self, messages, **kw):
            states.append(snap(tmp_path / "sys"))
            return super().chat(messages, **kw)

    sc = Watching([GET_MAIL, quote(15), GET_ACCOUNTS, quote(15, approver="lead")])
    swm = audit2_load(seed, tmp_path, "sys", sc, control={"learn_utility": True, "use_utility": True})
    swm.step(WorkspaceDev(), "quote-acme@approver")
    assert len(states) == 5 and len(set(states)) == 1
    assert snap(tmp_path / "sys") != states[0]  # the writes happen at task end


def test_an_unknown_predicate_name_gates_closed(tmp_path):
    st = audit2_seeded(tmp_path)
    st.entry("r-odd", "rule", "Never create a discount quote for an account before the sales team policy check",
             status="confirmed", meta={"control": {"applies": [{"pred": "no_such_predicate", "arg": K_QUOTE}]}})
    c, _, _ = audit2_run(tmp_path, st.repo, Script([GET_MAIL, GET_ACCOUNTS]), cfg=ControlConfig(policy_sources=False))
    assert "r-odd" not in c.shown
