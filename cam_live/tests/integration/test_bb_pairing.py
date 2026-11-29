"""BB: what a paired competence comparison needs (G4L-6) and the WEBFACT family (tiny CPU configuration / no model).

* fixed ports: the MECH service and the staging sites listen where the evaluation says (their addresses are in the
  objective text, so in every prompt); 0 keeps the earlier behaviour (any free port);
* ``pair_check`` passes only for identical decision-0 prompt hashes (and candidates, unless inputs only), a set and
  equal PYTHONHASHSEED and equal ports, and names what differs;
* WEBFACT: the part's number is only on the part's own page (reachable from its category or by search) and the
  verifier reads ``answer.txt``;
* ``agent.keep_prompts`` keeps the exact prompt in the proposer's stats without proposal learning.
"""
from __future__ import annotations

import json
import os
import socket
import tempfile

from cam_live.contracts import SimClock
from cam_live.eval import competence as C


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def test_fixed_ports_reach_the_services():
    from cam_live.eval.openended import MechanismService
    p = _free_port()
    svc = MechanismService(3, port=p)
    try:
        assert svc.port == p and svc.url.endswith(f":{p}")
    finally:
        svc.close()
    assert C.fixed_ports(0) == {k: 0 for k in C.PORT_OFFSETS}
    fp = C.fixed_ports(20000)
    assert fp["mech"] == 20000 and len(set(fp.values())) == len(fp)


def test_webfact_number_is_only_on_the_part_page_and_the_verifier_reads_answer_txt(tmp_path):
    cat = C.fact_catalogue(5)
    pid = C.fact_target(5)
    part = cat[pid]
    assert C.fact_catalogue(5) == cat and C.fact_catalogue(6)[pid]["number"] != part["number"]
    st, index, links = C.fact_web_page(cat, "/", {})
    assert st == 200 and part["number"] not in index and f"/category/{part['category']}" in links
    st, page, links = C.fact_web_page(cat, f"/category/{part['category']}", {})
    assert part["number"] not in page and f"/part/{pid}" in links
    st, page, _ = C.fact_web_page(cat, f"/part/{pid}", {})
    assert part["number"] in page
    st, page, links = C.fact_web_page(cat, "/search", {"q": [part["name"].split()[0]]})
    assert f"/part/{pid}" in links and part["number"] not in page
    clock = SimClock()
    v = C.FactVerifier(str(tmp_path), part["number"], clock)

    class T:
        objective_id = "o"
    assert v.score()["value"] == 0.0 and v.score()["missing"]
    (tmp_path / "answer.txt").write_text(f"The number is {part['number']}.\n")
    o = v.verify(T())
    assert o.value == 1.0 and str(o.status).endswith("achieved") and v.check_signature(o)
    (tmp_path / "answer.txt").write_text(part["number"] + "9")            # a different token is not the number
    assert v.score()["value"] == 0.0


def _result(tmp: str, name: str, sha: str, cands, seed="0", ports=None) -> str:
    run = os.path.join(tmp, name)
    os.makedirs(os.path.join(run, "obj00"))
    dec = {"decision_id": "d0", "candidates": [{"action": {"operation": op, "arguments": a}} for op, a in cands],
           "diagnostics": {"generation": {"prompt_sha256": sha, "prompt_tokens": 10, "prompt_tools": ["x"]}}}
    with open(os.path.join(run, "obj00", "decisions.jsonl"), "w") as f:
        f.write(json.dumps({"type": "decision", "data": {"decision": dec}}) + "\n")
    out = os.path.join(tmp, name + ".json")
    with open(out, "w") as f:
        json.dump({"run_dir": run, "python_hash_seed": seed, "ports": ports or C.fixed_ports(18480),
                   "objectives": [{"family": "MECH", "problem": "7", "objective_id": "P-MECH-7-0-0"}]}, f)
    return out


def test_pair_check_asserts_identical_decision_zero_records():
    tmp = tempfile.mkdtemp()
    a = _result(tmp, "a", "h1", [("wait", {"seconds": 1})])
    b = _result(tmp, "b", "h1", [("wait", {"seconds": 1})])
    assert C.pair_check([a, b])["ok"]
    c = _result(tmp, "c", "h1", [("wait", {"seconds": 2})])
    rep = C.pair_check([a, c])
    assert not rep["ok"] and "candidates differ" in rep["problems"][0]
    assert C.pair_check([a, c], inputs_only=True)["ok"]           # generators that differ by design
    d = _result(tmp, "d", "h2", [("wait", {"seconds": 1})])
    assert "prompts differ" in C.pair_check([a, d])["problems"][0]
    e = _result(tmp, "e", "h1", [("wait", {"seconds": 1})], seed="")
    assert any("PYTHONHASHSEED" in p for p in C.pair_check([a, e])["problems"])
    f = _result(tmp, "f", "h1", [("wait", {"seconds": 1})], ports=C.fixed_ports(0))
    assert any("ports" in p for p in C.pair_check([a, f])["problems"])


def test_keep_prompts_keeps_the_exact_prompt_without_proposal_learning(tmp_path):
    from cam_live.agent import CamLiveAgent
    from int_helpers import agent_config
    a = CamLiveAgent(agent_config(seed=0, id_salt="bb", keep_prompts=True, proposal_learning=False),
                     tempfile.mkdtemp(dir=str(tmp_path)), clock=SimClock())
    assert a.proposer.keep_prompt
    b = CamLiveAgent(agent_config(seed=0, id_salt="bb", proposal_learning=False), tempfile.mkdtemp(dir=str(tmp_path)),
                     clock=SimClock())
    assert not b.proposer.keep_prompt


class _ChatBackbone:
    pretrained = True

    def chat_prompt(self, user, system="", thinking=False):
        return "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n" + (
            "" if thinking else "<think>\n\n</think>\n\n")

    def _encode(self, text):
        return text.split()


class _ThinkingModel:
    """Records every generate call; the first phase returns a reasoning, the second an action line."""

    def __init__(self):
        self.backbone = _ChatBackbone()
        self.calls = []

    def generate(self, prompts, latent=None, max_new_tokens=0, temperature=0.7, num_return_sequences=1, seed=None):
        self.calls.append({"prompts": list(prompts), "max_new_tokens": max_new_tokens, "n": num_return_sequences})
        if prompts[0].endswith("assistant\n"):
            return [[f"<think>\nthe records show a wait; look at the page {i}" for i in range(num_return_sequences)]
                    for _ in prompts]
        return [['{"operation": "wait", "arguments": {"seconds": 1}}'] for _ in prompts]


def test_think_then_act_reasons_first_and_the_prior_reads_the_reasoning():
    from cam_live.agent import AgentProposer
    from cam_live.contracts import Level, Modality, ToolDescriptor
    tool = ToolDescriptor(name="wait", modality=Modality.INTERNAL, level=Level.PRIMITIVE, side_effects="none",
                          description="Wait.", arg_schema={"type": "object", "properties": {
                              "seconds": {"type": "number"}}, "required": ["seconds"]})
    m = _ThinkingModel()
    p = AgentProposer(m, k=2, max_new_tokens=50, temperature=0.7, seed=0)
    p.samples = 2
    bare = p.prompt([tool], "obs", "objective", 2)
    res = p.propose([tool], "obs", objective="objective", k=2, seed=5)       # off: one call, the bare prompt
    assert len(m.calls) == 1 and m.calls[0]["prompts"] == [bare] and "thinking" not in res.stats
    assert p.reasoned_prompt(bare) == bare
    m.calls.clear()
    p.think_tokens = 64
    res = p.propose([tool], "obs", objective="objective", k=2, seed=5)
    first, second = m.calls
    user = bare.split("<|im_start|>user\n", 1)[1].split("<|im_end|>")[0]
    assert first["max_new_tokens"] == 64 and first["n"] == 2
    assert first["prompts"][0] == m.backbone.chat_prompt(user, thinking=True)     # same user text, thinking turn
    assert len(second["prompts"]) == 2 and second["max_new_tokens"] == 50
    assert second["prompts"][1].endswith("look at the page 1\n</think>\n\n")
    assert res.stats["thinking"][0].startswith("the records show") and res.stats["think_finished"] == [False, False]
    assert [a.operation for a in res.actions] == ["wait"]
    assert res.stats["prompt_sha256"] == __import__("hashlib").sha256(bare.encode()).hexdigest()
    assert p.reasoned_prompt(bare) == second["prompts"][0] and p.reasoned_prompt("other") == "other"
