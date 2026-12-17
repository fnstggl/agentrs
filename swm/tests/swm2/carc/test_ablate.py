"""Every ablation of ``swm2.carc.ablate`` does what its name claims, route by route (R1-R5), and a frozen learner
restored before every instance is isolated. Scripted proposers, the real sandbox, the benchmark's own types.

    PYTHONPATH=src /home/user/carc/venv/bin/python -m pytest -q tests/swm2/carc/test_ablate.py
"""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace as NS

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="needs the namespace sandbox")

HELPER = "def flip_rows(g):\n    return [r[::-1] for r in g]"
STORED = "def transform(grid):\n    return flip_rows(grid)"
DEMOS = [[[[1, 2, 3], [4, 5, 6]], [[3, 2, 1], [6, 5, 4]]], [[[7, 8, 9], [1, 1, 2]], [[9, 8, 7], [2, 1, 1]]]]


def experienced_state() -> dict:
    from swm2.carc.stores import CarcStores
    st = CarcStores()
    st.state["t"] = 3
    st.put_helper("flip_rows", HELPER, "mirror every row left-right", "t_old")
    st.put_concept("mirror", "the output is the input mirrored left-right")
    st.add_demos("t_old", DEMOS)
    st.put_ensemble("t_old", [{"program": STORED, "lib": st.lib_source(), "desc": "rows mirrored",
                               "origin": "derived"}], n_demos=2)
    st.state["esc"] = {"t_old": 1}
    return st.export()


class Recorder:
    """A proposer that records every request and answers with a fixed program."""
    provider, model, effort = "fake", "fake", None

    def __init__(self, program: str = "def transform(grid):\n    return [r[:] for r in grid]") -> None:
        self.program, self.requests = program, []

    def chat(self, messages, **kw):
        self.requests.append(json.dumps(messages, sort_keys=True))
        return NS(text=f"RULE: scripted\n```python\n{self.program}\n```", raw={"choices": [{"finish_reason": "stop"}]},
                  usage=NS(prompt_tokens=1, completion_tokens=1, reasoning_tokens=0, cost_usd=0.0))


def learner(state, ablation="none", llm=None):
    from swm2.carc import ablate
    from swm2.carc.ensemble import EnsembleCarcLearner
    st, hook = ablate.apply(ablation, state)
    L = EnsembleCarcLearner(llm or Recorder(), parallel=1, learn=False, learn_knowledge=False, state=st,
                            restore_on_reset=True)
    hook(L)
    L.reset()          # the runner resets before every frozen instance: the hook must survive it
    hook(L)
    return L


def routes(L) -> dict:
    """Which routes are open on a NEW task whose examples are the old task's rule (so R3 and R4 can fire)."""
    obs = NS(step=0, task_id="t_new", input=[[5, 6, 7]], demo_requests_used=0, demo_cap=8)
    w = L._open(obs)
    w.pos = [list(p) for p in DEMOS]
    msg, _ = L._first_message(w, 0, None)
    transferred = L.use_knowledge and L._try_transfer(w)
    return {"R1_helper_defined": "def flip_rows" in w.lib, "R2_concepts": "KINDS OF RULE" in msg,
            "R2_helpers": "HELPERS" in msg, "R3_related": "VERIFIED PROGRAMS of earlier" in msg,
            "R4_transfer": bool(transferred), "msg": msg}


EXPECT = {   # R1, R2 concepts, R2 helpers, R3, R4
    "none": (1, 1, 1, 1, 1),
    "noknow_full": (0, 0, 0, 0, 0),
    "no_related": (1, 1, 1, 0, 1),
    "noknow_prompt": (1, 0, 0, 0, 0),
    "C_knowledge": (1, 1, 1, 0, 0),
    "E_helpers": (1, 0, 1, 0, 0),
    "F_concepts": (0, 1, 0, 0, 0),
    "D_programs": (0, 0, 0, 1, 1),
    "H_related": (0, 0, 0, 1, 0),
}


@pytest.mark.parametrize("name", sorted(EXPECT))
def test_routes(name):
    r = routes(learner(experienced_state(), name))
    got = tuple(int(r[k]) for k in ("R1_helper_defined", "R2_concepts", "R2_helpers", "R3_related", "R4_transfer"))
    assert got == EXPECT[name], (name, got)


def test_empty_state_has_no_route():
    r = routes(learner(None))
    assert not any(r[k] for k in ("R1_helper_defined", "R2_concepts", "R2_helpers", "R3_related", "R4_transfer"))


def test_programs_only_keeps_the_stored_programs_runnable():
    # D_programs empties the global library, yet a stored program that calls a helper still runs (own lib)
    L = learner(experienced_state(), "D_programs")
    obs = NS(step=0, task_id="t_new", input=[[5, 6, 7]], demo_requests_used=0, demo_cap=8)
    w = L._open(obs)
    w.pos = [list(p) for p in DEMOS]
    assert w.lib == "" and L._try_transfer(w)
    m = next(m for m in w.members() if str(m.get("origin")).startswith("transfer:"))
    assert m["ok"] and m["out"] == [[7, 6, 5]]


def play(L, input_=((5, 6, 7),), want=None, demos=DEMOS, step=0, task="t_new"):
    """One instance against a scripted environment; returns (solved, charge)."""
    from continual_arc.env import DemosFeedback, RequestDemos, Submit, SubmitFeedback
    from continual_arc.tasks import Pair
    inp = [list(r) for r in input_]
    want = want or [r[::-1] for r in inp]
    n_d = wrong = 0
    for _ in range(80):
        obs = NS(step=step, task_id=task, input=inp, demo_requests_used=n_d, demo_cap=len(demos))
        act = L.act(obs)
        if isinstance(act, RequestDemos):
            if n_d >= len(demos):
                L.observe(obs, act, DemosFeedback(pairs=[], refused=True, demo_requests_used=n_d))
                continue
            p = demos[n_d]
            n_d += 1
            L.observe(obs, act, DemosFeedback(pairs=[Pair(p[0], p[1])], refused=False, demo_requests_used=n_d))
        elif isinstance(act, Submit):
            ok = act.grid == want
            wrong += 0 if ok else 1
            L.observe(obs, act, SubmitFeedback(correct=ok, valid=True, attempts_used=wrong, failed=wrong >= 8))
            if ok or wrong >= 8:
                L.end_round()
                return ok, n_d + wrong
        else:
            L.end_round()
            return False, 16
    raise AssertionError("instance did not end")


def test_noknow_full_is_request_for_request_the_fresh_learner():
    # with every route closed, the experienced learner sends EXACTLY the requests the empty learner sends
    ra, rb = Recorder(), Recorder()
    A, B = learner(None, llm=ra), learner(experienced_state(), "noknow_full", llm=rb)
    assert play(A) == play(B)
    assert ra.requests and ra.requests == rb.requests


def test_full_memory_transfers_but_still_derives():
    # FINDING (baseline behaviour, kept): an exact transfer is ONE live member; with min_agree=3 the learner still
    # runs derivation waves for agreement (here 2 "lone" waves) before it submits the transferred program alone
    rb = Recorder()
    events = []
    B = learner(experienced_state(), "none", llm=rb)
    B._log = events.append
    ok, charge = play(B)
    assert ok and charge == 2 and "transfer" in events[-1]["path"]
    assert events[-1]["submits"][0]["kind"] == "single" and len(rb.requests) == 2 * (B.k - 1)   # 2 waves x the 4 free slots


def test_frozen_restore_isolates_instances():
    from swm2.carc.ensemble import EnsembleCarcLearner
    import hashlib

    def h(s):
        return hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest()
    st = experienced_state()
    L = EnsembleCarcLearner(Recorder("def transform(grid):\n    return [[0]]"), parallel=1, learn=False,
                            learn_knowledge=False, state=st, restore_on_reset=True, max_calls=3)
    h0 = h(L.stores.state)
    ok, _ = play(L, input_=((1, 1, 2),), want=[[9]], demos=[[[[1]], [[9]]], [[[2]], [[9]]]], task="t_other")
    assert not ok
    assert h(L.stores.state) == h0                     # learn=False: nothing written
    L.reset()
    assert h(L.stores.state) == h0 == h(st)            # restored to the frozen state
