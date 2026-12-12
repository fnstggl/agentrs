"""Pluggable proposers (enumerative, fake LLM) and the prequential evaluation harness."""
from __future__ import annotations

import json
import random

from swm2.wm import WorldModel
from swm2.wm.model import Evidence
from swm2.wm.prequential import run_stream, summarize
from swm2.wm.proposers import EnumerativeProposer, LLMProposer

from .toyenv import ToyShop


def _model_with(env, n=40, seed=0, proposers=None):
    wm = WorldModel(proposers=proposers)
    for tr in env.stream(n, seed=seed):
        wm.observe(tr)
    return wm


def test_enumerative_proposals_are_counterexample_guided():
    env = ToyShop()
    wm = _model_with(env, proposers=[])
    i = max(j for j in wm.store.indices("refund", "reward") if wm.store.transitions[j].outcome["reward"] == 0.0
            and wm.store.transitions[j].outcome["status"] == "ok")
    ev = Evidence(target="reward", index=i, transition=wm.store.transitions[i], event=None, model=wm)
    hyps = EnumerativeProposer().propose_hypotheses(ev, wm)
    x = wm.store.queries[i]
    assert hyps and all(h.applies(x) and h.predict(x) == 0.0 for h in hyps if h.kind == "rule")
    texts = [h.text() for h in hyps]
    assert any("args.amount >" in t for t in texts)  # a threshold separating it from the contrasting cases
    assert any(t.startswith("IF always") for t in texts)  # plus defaults at action and global level


class FakeLLM:
    """Returns a canned JSON answer and records the prompts it was given."""

    def __init__(self, answer):
        self.answer = answer
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.answer


def test_llm_proposer_is_parsed_scored_and_gated():
    env = ToyShop()
    answer = json.dumps({"hypotheses": [
        {"when": [["eq", "action", "refund"], ["eq", "order.status", "pending"]], "then": "err:not delivered",
         "why": "pending orders cannot be refunded"},
        {"program": "def applies(state, action, args):\n    return action == 'refund'\n"
                    "def predict(state, action, args):\n"
                    "    if state.get('order.status') != 'delivered':\n        return 'err:not delivered'\n"
                    "    return 'err:exceeds total' if args['amount'] > state.get('order.total', 0) else 'ok'\n",
         "actions": ["refund"], "why": "full mechanism"},
        {"program": "import os\ndef applies(s,a,g):\n    return True\ndef predict(s,a,g):\n    return 1\n"},
        {"when": [["eq", "action", "refund"]], "then": "ok"},  # over-general: inconsistent with the records
    ]})
    fake = FakeLLM(answer)
    llm = LLMProposer(fake, k=4)
    wm = WorldModel(proposers=[EnumerativeProposer(), llm])
    for tr in env.stream(40, seed=1):
        wm.observe(tr)
    assert llm.calls > 0 and fake.prompts and llm.invalid >= 1  # the unsafe program was dropped at parse time
    prog = [h for h in wm.hyps.values() if h.kind == "program"]
    assert prog and wm.stats[prog[0].id].c == wm.stats[prog[0].id].n > 0  # admitted only because it fits all data
    over = [h for h in wm.hyps.values() if h.proposer == "llm" and h.kind == "rule" and len(h.lits) == 1]
    assert not over  # "refund always ok" was rejected by the mechanical gate
    p = fake.prompts[-1]
    assert "CONTRASTING RECORDED CASES" in p and "observed" in p and len(p) < 20000


def test_prequential_harness_and_learning_curve():
    env = ToyShop()
    trs = env.stream(120, seed=11)
    res = run_stream(trs, reward_delay="block", block=12)
    s = summarize(res)
    assert s["n_transitions"] == len(trs)
    n_targets = sum(len(t.outcome) for t in trs)
    assert s["n_slots"] == n_targets  # every outcome field predicted exactly once, before it was seen
    o = s["overall"]
    assert o["wm"]["acc"] > o["freq_sig"]["acc"] and o["wm"]["logloss"] < o["freq_sig"]["logloss"]
    curve = s["curve_by_k_action"]["status"]
    assert curve[-1]["wm"] >= 0.9 and curve[-1]["wm"] > curve[0]["wm"]
    # block-delayed feedback: rewards are revealed only at block ends, so none is known inside the first block
    first_block = [r for r in res["slots"] if r["group"] == "reward" and r["pos"] < 24]
    assert all(r["k_action"] == 0 for r in first_block)


def test_prequential_is_deterministic():
    env = ToyShop()
    trs = env.stream(40, seed=3)
    a = run_stream([tr for tr in trs])["slots"]
    b = run_stream(ToyShop().stream(40, seed=3))["slots"]
    assert a == b
    assert random.Random(0).random() == random.Random(0).random()
