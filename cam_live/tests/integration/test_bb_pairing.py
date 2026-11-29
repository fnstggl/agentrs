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

import pytest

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


def test_strip_compares_native_prompts_without_the_flagged_digest_lines():
    """RT pair (RORN vs RORNT): native prompts carry the digest as plain lines of the last user turn; --strip drops
    those lines and the stripped prompts are compared (the inputs hash covers the very lines a flag changes)."""
    base = "<|im_start|>user\nOBSERVATION\npage: x <http://x/>\n[metric] env.actions=0\n[result] ok<|im_end|>"
    flagged = "<|im_start|>user\nOBSERVATION\n[page text] Hello\npage: x <http://x/>\n[result] ok<|im_end|>"
    assert C._strip_observation(base, ["[page text]", "[metric]"]) == \
        C._strip_observation(flagged, ["[page text]", "[metric]"])
    assert C._strip_observation(base, ["[page text]"]) != C._strip_observation(flagged, ["[page text]"])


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


def test_page_text_and_excluded_kinds_in_the_digest_only_when_switched_on(tmp_path):
    from cam_live.agent import CamLiveAgent
    from cam_live.contracts import Observation
    from int_helpers import agent_config

    def obs(kind, text, data=None, i=0):
        return Observation(obs_id=f"obs_{kind}_{i}", ts=float(i), kind=kind, text=text, data=data or {})
    page = obs("page", "Part page\nhttp://127.0.0.1:1/part/x\nCatalogue number: AB-1234-5\n-- controls --\n[e1] link",
               {"url": "http://127.0.0.1:1/part/x", "title": "Part page",
                "elements": [{"ref": "e1", "role": "link", "name": "Back", "href": "/category/c"}]}, 2)
    metric = obs("metric", "env.actions=3; exec.modality.api.p_success=0.8", i=1)
    out = {}
    for name, kw in (("off", {}), ("on", {"proposer_page_text_chars": 400, "proposer_digest_exclude": "metric"})):
        a = CamLiveAgent(agent_config(seed=0, id_salt="bb", **kw), tempfile.mkdtemp(dir=str(tmp_path)),
                         clock=SimClock())
        a._note_obs(metric)
        a._note_obs(page)
        out[name] = a._digest()
    assert "AB-1234-5" not in out["off"] and "[e1] link" in out["off"] and "[metric]" in out["off"]
    assert out["on"].startswith("[page text] Part page") and "AB-1234-5" in out["on"]
    assert "-- controls --" not in out["on"] and "[e1] link" in out["on"] and "[metric]" not in out["on"]


def test_read_text_shows_the_newest_document_in_full_only_when_switched_on(tmp_path):
    """RORN research 2: a 4000-character read reached the generator as its first 600 characters."""
    from cam_live.agent import CamLiveAgent
    from cam_live.contracts import Observation
    from int_helpers import agent_config
    body = "Contents | Characteristics\n" + "x" * 2500 + "\nBoiling point 1908 K (1635 C)\n" + "y" * 900
    older = Observation(obs_id="obs_doc_0", ts=0.0, kind="document", text="an older read " + "z" * 900, data={})
    doc = Observation(obs_id="obs_doc_1", ts=1.0, kind="document", text=body, data={})
    res = Observation(obs_id="obs_res_2", ts=2.0, kind="result", text="sandbox.write_file ok", data={})
    out = {}
    for name, kw in (("off", {}), ("on", {"proposer_read_text_chars": 3200})):
        a = CamLiveAgent(agent_config(seed=0, id_salt="bbr", **kw), tempfile.mkdtemp(dir=str(tmp_path)),
                         clock=SimClock())
        for o in (older, doc, res):
            a._note_obs(o)
        out[name] = a._digest()
    assert "Boiling point" not in out["off"] and out["off"].count("[document]") == 2
    assert "Boiling point 1908 K" in out["on"] and out["on"].count("[document]") == 2
    assert out["on"].rstrip().endswith("...") and "y" * 900 not in out["on"]      # its own bound, 3200 characters
    older_line = next(ln for ln in out["on"].splitlines() if ln.startswith("[document] an older read"))
    assert len(older_line) <= len("[document] ") + 600                               # older reads as before


def test_objective_lease_offloads_while_waiting_and_walks_the_generator_first(monkeypatch):
    """RORN: 0 offloads in four objectives (waits of 136-297 s with 18 GB resident); the objective-start wait ran
    before attach() without the offload hook. attach_lease: the wait carries gpu_cycle's waiter, what an earlier
    objective left on the host is restored before attach, and the offload walks OffloadRoot (generator at depth 1)."""
    import torch
    from cam_live.runtime import gpu_cycle as G
    calls = []

    class Lease:
        held, offload, offload_after_s = False, None, 0.0

        def acquire(self, should_abort=None, on_wait=None):
            calls.append(("acquire", on_wait is not None, type(self.offload).__name__))
            self.held = True
            return 0.0

        def status(self):
            return {}

    class Off:
        def __init__(self, root):
            self.root, self.offloaded = root, False
    monkeypatch.setattr(G, "GpuOffload", Off)
    monkeypatch.setattr(G, "_waiter", lambda rt, lease: (lambda w: None))
    monkeypatch.setattr(G, "_restore", lambda rt, lease: calls.append(("restore", lease.offload)))
    monkeypatch.setattr(G, "attach", lambda rt, lease, **kw: calls.append(("attach", kw)))

    class LM:
        def __init__(self):
            self.lm = torch.nn.Linear(2, 2)

    class Agent:
        cfg = None

        def __init__(self):
            self.proposer = type("P", (), {})()
            self.proposer.lm = LM()

    class Off:                                                   # (redefined: the scan the start logs)
        def __init__(self, root):
            self.root, self.offloaded = root, False

        def _scan(self):
            return []
    monkeypatch.setattr(G, "GpuOffload", Off)
    events = []

    class RT:
        gpu = None
        log = type("L", (), {"event": staticmethod(lambda t, d: events.append((t, d)))})()
    agent, lease = Agent(), Lease()
    C.attach_lease(RT(), lease, agent)
    assert calls[0] == ("acquire", True, "Off") and calls[1][0] == "restore" and calls[2][0] == "attach"
    assert calls[2][1]["offload"] is True
    assert isinstance(lease.offload.root, C.OffloadRoot) and lease.offload.root.generator is agent.proposer.lm.lm
    first = next(iter(vars(lease.offload.root)))
    assert first == "generator"                                  # reached first, at depth 1
    assert events and events[0][1]["what"] == "offload_scan" and "offload_root" in events[0][1]
    calls.clear()
    C.attach_lease(RT(), lease, agent)                           # the lease is still held: no wait
    assert [c[0] for c in calls] == ["restore", "attach"]


@pytest.mark.timeout(600)
def test_arm_a_with_a_frozen_generator_honours_the_bounded_hold(tmp_path, monkeypatch):
    """Arm A (the frozen generator writes every action through the proposer) under the runtime's lease: the hold
    is bounded at decision boundaries (released and re-acquired once it would pass hold_s), across the objective,
    and the objective start logs what the offload would move. CPU, workshop family, a stand-in generator that takes
    0.15 s per call."""
    import time as _t
    import torch
    from cam_live.eval import frozen as F
    from cam_live.eval import workshop as W
    from cam_live.runtime.gpu_cycle import GpuLease
    from cam_live.validation import OffsetClock
    monkeypatch.setenv("PYTHONHASHSEED", "0")

    class FakeLM:
        family = "qwen3_5"

        def __init__(self, repo, revision="", remote_code=False, device="cpu"):
            self.lm, self.repo = torch.nn.Linear(2, 2), repo

        def info(self):
            return {"repo": self.repo}

        def n_tokens(self, text):
            return len(text) // 4

        def chat(self, messages, tools=None, thinking=False):
            return "prompt"

        def sample(self, prompt, n=1, **kw):
            _t.sleep(0.15)
            return ['<tool_call>\n{"name": "workshop.ledger", "arguments": {}}\n</tool_call>'] * n
    FakeLM.__module__ = "cam_live.eval.frozen"
    monkeypatch.setattr(F, "FrozenLM", FakeLM)
    clock = OffsetClock()
    cfg = C.generator_config(0)
    cfg.device = "cpu"
    agent = C.build_arm("A", cfg, str(tmp_path / "agent"), clock, generator={"repo": "x/y", "format": "native"})
    comp = W.WorkshopComputer(0, clock, audit_every=2)
    (tmp_path / "gpu.lock").write_text("")                     # a private lock file (the test's own)
    lease = GpuLease(str(tmp_path / "gpu.lock"), hold_s=0.5, yield_s=0.05, poll_s=0.02, release_sleep_s=1e9)
    lease.acquire()
    try:
        r = C.run_one(agent, comp, "HMX", "0", 0, "o-bbl", str(tmp_path / "obj0"), clock, max_decisions=6, k=4,
                      budget_s=300, learn_budget_s=1.0, lease=lease)
        assert "error" not in r, r.get("error")
        assert r["decisions"] >= 4
        ev = [json.loads(ln) for ln in open(tmp_path / "obj0" / "events.jsonl")]
        gl = [e["data"] for e in ev if e["type"] == "gpu_lock"]
        yields = [g for g in gl if g["what"] == "released" and "bounded hold" in g["why"]]
        assert len(yields) >= 2 and lease.stats["yields"] >= 2, gl
        assert all(g["held_s"] < 0.5 + 1.0 for g in yields)       # the bound plus at most one cycle
        assert any(g["what"] == "offload_scan" for g in gl)
    finally:
        agent.close()
        comp.close()
        lease.release()


def test_oom_guard_repeats_a_gpu_call_and_counts_it():
    import torch

    class A:
        n = 0

        def propose(self, tools, k):
            A.n += 1
            if A.n == 1:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory (test)")
            return ["ok", k]

        def select(self, x):
            raise torch.cuda.OutOfMemoryError("not a guarded call")
    g = C.OomGuard(A(), retries=2, wait_s=0.0)
    assert g.propose([], 3) == ["ok", 3] and g.stats["oom:propose"] == 1
    try:
        g.select(1)
        raise AssertionError("select is not retried")
    except torch.cuda.OutOfMemoryError:
        pass


def test_set_digest_block_is_a_data_section_of_the_digest(tmp_path):
    from cam_live.agent import CamLiveAgent
    from int_helpers import agent_config
    a = CamLiveAgent(agent_config(seed=0, id_salt="bb"), tempfile.mkdtemp(dir=str(tmp_path)), clock=SimClock())
    base = a._digest()
    calls = []

    def provider():
        calls.append(1)
        return "p(action X succeeds) = 0.31 +- 0.12\n\nuncertain: result of Y"
    a.set_digest_block("predictions", provider, max_chars=200)
    a.set_digest_block("note", "static line")
    d = a._digest()
    assert "[predictions] p(action X succeeds) = 0.31 +- 0.12\n[predictions] uncertain: result of Y" in d
    assert "[note] static line" in d and calls == [1]
    a.set_digest_block("note", None)
    assert "[note]" not in a._digest()
    a.set_digest_block("predictions", lambda: 1 / 0)
    assert a._digest() == base and a.counters["digest_block_errors"] == 1
    a.set_digest_block("long", "x" * 500, max_chars=50)
    assert len([ln for ln in a._digest().split("\n") if ln.startswith("[long]")][0]) == 50
    for bad in ("task", "Bad Name"):
        try:
            a.set_digest_block(bad, "x")
            raise AssertionError(bad)
        except ValueError:
            pass


def test_grounded_answer_needs_a_retrieved_page_that_states_the_values(tmp_path):
    from cam_live.eval import research as RS
    ev = tmp_path / "events.jsonl"
    rec = {"type": "env.observation", "observation": {"kind": "page", "text": "httpx 0.28.1 released Dec 6, 2024",
                                                      "data": {"url": "https://pypi.org/project/httpx/"}}}
    ev.write_text(json.dumps(rec) + "\n")
    ws = tmp_path / "ws"
    ws.mkdir()
    src = RS.GroundedAnswerSource(str(ws), [str(ev)])
    assert src.read()[0].value == 0.0                                         # no answer yet
    (ws / "answer.txt").write_text("version 0.28.1, released Dec 6, 2024 - https://pypi.org/project/httpx/\n")
    assert src.read()[0].value == 1.0 and src.last["cited"] == "https://pypi.org/project/httpx"
    (ws / "answer.txt").write_text("version 0.29.0 - https://pypi.org/project/httpx/\n")         # not on the page
    assert src.read()[0].value == 0.0
    (ws / "answer.txt").write_text("version 0.28.1 - https://example.org/httpx\n")               # never retrieved
    assert src.read()[0].value == 0.0
    # the definition asks for the version and the date: a time of day stated beside them is not checked (RORN's
    # research 1: the time came from the release feed, the cited page had version and date); the page reached with
    # a fragment after its trailing slash is the same page
    rec2 = {"type": "env.observation", "observation": {"kind": "page", "text": "httpx 0.29.0 Released: Nov 26, 2026",
                                                       "data": {"url": "https://pypi.org/project/httpx/0.29.0/#history"}}}
    ev.write_text(json.dumps(rec) + "\n" + json.dumps(rec2) + "\n")
    (ws / "answer.txt").write_text("0.29.0\nThu, 26 Nov 2026 15:58:35 GMT\nhttps://pypi.org/project/httpx/0.29.0/\n")
    assert src.read()[0].value == 1.0 and src.last["values"] == ["0.29.0", "2026", "26"]
    pages = RS.page_texts([str(ev)])
    assert RS.grounded((ws / "answer.txt").read_text(), pages, strict_time=True)["value"] == 0.0
    (ws / "answer.txt").write_text("0.29.0, 27 Nov 2026 - https://pypi.org/project/httpx/0.29.0/\n")  # wrong date
    assert src.read()[0].value == 0.0
    # which values: as the signed task definitions say (research 1 names version and date; 2-4: every value)
    import glob
    tasks = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "..", "tasks", "research", "*.yaml")))
    if tasks:
        from cam_live.runtime.tasks import load_task
        got = {os.path.basename(t): RS.checks_every_value(load_task(t)) for t in tasks}
        assert got == {"research_readonly_1.yaml": False, "research_readonly_2.yaml": True,
                       "research_readonly_3.yaml": True, "research_readonly_4.yaml": True}, got


def test_frozen_native_format_maps_records_and_tool_calls_onto_cam_actions():
    from cam_live.contracts import Level, Modality, ToolDescriptor
    from cam_live.eval import frozen as F
    mem = ('[1] http.get {"url": "http://127.0.0.1:1/"} -> ok | returned: Parts catalogue\n'
           '[2] internal.note text: a note I wrote -> ok\n'
           '[3] browser.navigate {"url": "https://x.org/"} -> denied (missing_permission: not authorized)')
    recs = F.records_of(mem)
    assert [r["op"] for r in recs] == ["http.get", "internal.note", "browser.navigate"]
    assert recs[0]["args"] == {"url": "http://127.0.0.1:1/"} and recs[0]["response"].endswith("returned: Parts catalogue")
    assert recs[1]["args"] == {"text": "text: a note I wrote"} and "denied (missing_permission" in recs[2]["response"]
    msgs = F.native_messages("find it", mem, "page: x")
    assert [m["role"] for m in msgs] == ["user"] + ["assistant", "tool"] * 3 + ["user"]
    assert msgs[0]["content"].endswith("find it") and msgs[-1]["content"].startswith("OBSERVATION")
    xml = ("<think>x</think><tool_call>\n<function=http.get>\n<parameter=url>\nhttp://127.0.0.1:1/part/a\n"
           "</parameter>\n<parameter=timeout_s>\n5\n</parameter>\n</function>\n</tool_call>")
    assert F.native_calls(xml) == [{"operation": "http.get", "arguments": {"url": "http://127.0.0.1:1/part/a",
                                                                           "timeout_s": "5"}}]
    ids = ("<tool_call>\n<function=discord.list_channels>\n<parameter=guild_id>\n1000000000000000002\n</parameter>\n"
           "<parameter=filter>\n{\"type\": \"text\"}\n</parameter>\n</function>\n</tool_call>")
    assert F.native_calls(ids)[0]["arguments"] == {"guild_id": "1000000000000000002", "filter": {"type": "text"}}
    js = '<tool_call>\n{"name": "wait", "arguments": {"seconds": 1}}\n</tool_call>'
    assert F.native_calls(js) == [{"operation": "wait", "arguments": {"seconds": 1}}]
    t = ToolDescriptor(name="wait", modality=Modality.INTERNAL, level=Level.PRIMITIVE, side_effects="none",
                       description="Wait.", arg_schema={"type": "object", "properties": {"seconds": {"type": "number"}}})
    fn = F.native_tools([t])[0]["function"]
    assert fn["name"] == "wait" and fn["parameters"]["properties"]["seconds"]["type"] == "number"
    h = F.inputs_sha256("o", [t], mem, "obs")
    assert h == F.inputs_sha256("o", [t], mem, "obs") and h != F.inputs_sha256("o", [t], mem, "obs2")


def test_native_format_proposer_reads_tool_calls_and_keeps_the_information():
    from cam_live.agent import AgentProposer
    from cam_live.contracts import Level, Modality, ToolDescriptor

    class Tok:
        def apply_chat_template(self, msgs, tools=None, tokenize=False, add_generation_prompt=True,
                                enable_thinking=False):
            return "TOOLS " + ",".join(t["function"]["name"] for t in tools or []) + " | " + " || ".join(
                f"{m['role']}:{m.get('content', '')}{m.get('tool_calls', '')}" for m in msgs) + " | assistant:"

    class BB(_ChatBackbone):
        tok = Tok()

    class Model:
        backbone = BB()
        prompts = []

        def generate(self, prompts, latent=None, max_new_tokens=0, temperature=0.7, num_return_sequences=1,
                     seed=None):
            Model.prompts += list(prompts)
            return [['<tool_call>\n{"name": "wait", "arguments": {"seconds": 2}}\n</tool_call>'] * num_return_sequences
                    for _ in prompts]
    tool = ToolDescriptor(name="wait", modality=Modality.INTERNAL, level=Level.PRIMITIVE, side_effects="none",
                          description="Wait.", arg_schema={"type": "object", "properties": {
                              "seconds": {"type": "number"}}, "required": ["seconds"]})
    p = AgentProposer(Model(), k=2, max_new_tokens=50, temperature=0.7, seed=0)
    p.fmt, p.samples = "native", 2
    mem = '[1] wait {"seconds": 1} -> ok | returned: waited 1 seconds'
    res = p.propose([tool], "obs line", objective="the objective", k=2, seed=3, memory=mem)
    pr = Model.prompts[0]
    assert pr.startswith("TOOLS wait |") and "the objective" in pr and "tool:status: ok | returned: waited" in pr
    assert "obs line" in pr and [a.arguments for a in res.actions] == [{"seconds": 2}]
    assert res.stats["format"] == "native" and len(res.stats["inputs_sha256"]) == 64
    p.fmt = "cam"
    res2 = p.propose([tool], "obs line", objective="the objective", k=2, seed=3, memory=mem)
    assert res2.stats["inputs_sha256"] == res.stats["inputs_sha256"] and "format" not in res2.stats


def test_research_family_refuses_without_a_signed_live_task(tmp_path):
    import pytest
    from cam_live.validation import OffsetClock
    rc = C.ResearchComputer(str(tmp_path), OffsetClock(), task_path="", authorization="", operator_pub="")
    with pytest.raises(RuntimeError, match="needs --research-task"):
        rc.open("RESEARCH", "", 0, "o", max_decisions=3)
    pub = tmp_path / "op.pub"
    pub.write_text("not a key")
    staging = os.path.join(os.path.dirname(C.__file__), "..", "..", "..", "tasks", "staging",
                           "discord_100_planning_staging_web.yaml")
    rc = C.ResearchComputer(str(tmp_path), OffsetClock(), task_path=staging, authorization=str(tmp_path / "a.json"),
                            operator_pub=str(pub))
    with pytest.raises(RuntimeError, match="live"):
        rc.open("RESEARCH", "", 0, "o", max_decisions=3)


def test_config_extends_and_the_ornith_live_configuration_is_what_oc_runs(tmp_path):
    """configs/ornith_live.yaml overrides configs/qwen3_4b.yaml (``extends``; the configs/cam_live.yaml it was written
    against, renamed when Ornith became the default: tests/runtime/test_od_default_backbone.py); OBp / OC
    (eval.competence --config) run exactly the live configuration's model (backbone, core, nn, prediction sections),
    so OC's checkpoint warm-starts the live run without an architecture-signature mismatch."""
    import dataclasses
    from cam_live.config import PROJECT_ROOT, CamLiveConfig
    base = tmp_path / "base.yaml"
    base.write_text("seed: 1\nbackbone:\n  name: a\n  lora_rank: 8\nagent:\n  x: 1\n  y: 2\n")
    (tmp_path / "over.yaml").write_text("extends: base.yaml\nbackbone:\n  name: b\nagent:\n  y: 3\n")
    c = CamLiveConfig.load(str(tmp_path / "over.yaml"))
    assert c.seed == 1 and c.backbone.name == "b" and c.backbone.lora_rank == 8
    assert c.section("agent") == {"x": 1, "y": 3}
    (tmp_path / "loop.yaml").write_text("extends: loop.yaml\n")
    with pytest.raises(ValueError):
        CamLiveConfig.load(str(tmp_path / "loop.yaml"))
    path = os.path.join(PROJECT_ROOT, "configs", "ornith_live.yaml")
    live = CamLiveConfig.load(path)
    assert live.backbone.loader == "qwen3_5" and live.backbone.lora_targets_linear == ("in_proj_qkv",)
    assert live.section("agent")["selection_rule"] == "calibrated_residual"
    assert live.section("consequence")["enabled"] is True
    for arm in ("C", "Bp"):
        oc = C.arm_config(arm, 0, config=path)
        assert dataclasses.asdict(oc.backbone) == dataclasses.asdict(live.backbone)
        assert dataclasses.asdict(oc.core) == dataclasses.asdict(live.core)
        for sec in ("nn", "predict", "consequence", "la", "runtime"):
            assert oc.section(sec) == live.section(sec), sec
        a = oc.section("agent")
        for k in ("proposer_format", "proposer_page_text_chars", "proposer_read_text_chars", "proposer_digest_exclude"):
            assert a[k] == live.section("agent")[k], k
    assert C.arm_config("C", 0, config=path).section("agent")["selection_rule"] == "calibrated_residual"


def test_final_checkpoint_layout_lets_a_lifetime_warm_start_find_the_store(tmp_path):
    """OC's checkpoint saved as <run>/agent_checkpoint: resolve_warm_source found no source run and no store, so a
    lifetime warm start refused its retention replay; <run>/agent/checkpoints/final (hard links) is a run layout."""
    from cam_live.credit.checkpoint import resolve_warm_source
    from cam_live.agent import CamLiveAgent
    from int_helpers import agent_config
    run = tmp_path / "OC_s0"
    a = CamLiveAgent(agent_config(seed=0, id_salt="bbw"), str(run / "agent"), clock=SimClock())
    try:
        ck = str(run / "agent_checkpoint")
        a.save(ck)
    finally:
        a.close()
    assert resolve_warm_source(ck).store_path() == ""
    dst = C.warm_start_layout(ck, str(run / "agent"))
    src = resolve_warm_source(dst)
    assert src.source_run == str(run / "agent") and src.store_path().endswith("agent/learner/experience.sqlite")
    assert os.stat(os.path.join(dst, "MANIFEST.json")).st_ino == os.stat(os.path.join(ck, "MANIFEST.json")).st_ino


def test_each_open_ended_objective_starts_with_fresh_environment_bookkeeping(tmp_path):
    """BB0 vs BBN: SW's decision 0 (after MECH on the same computer) carried that computer's bookkeeping
    (env.actions 6 vs 8, exec.modality.* estimates), which depends on the earlier trajectory. With fresh_env (as
    eval.competence uses it) every objective gets its own environment; the default keeps one persistent computer."""
    from cam_live.contracts import ActionSpec
    from cam_live.eval.openended import OpenEndedComputer

    def actions_after_open(comp, oid):
        env, policy, verifier, task = comp.open("SW", "rle", 0, oid, max_decisions=4)
        return {q.name: q.value for q in env.get_observable_metrics()}["env.actions"], env, policy, task

    for fresh, expect_second in ((True, 0.0), (False, 1.0)):
        comp = OpenEndedComputer(str(tmp_path / f"c{int(fresh)}"), SimClock(), fresh_env=fresh)
        try:
            n0, env, policy, task = actions_after_open(comp, f"o1-{int(fresh)}")
            assert n0 == 0.0
            tool = next(t for t in env.discover_tools() if t.name == "internal.note")
            a = ActionSpec(action_id="a1", operation=tool.name, arguments={"text": "a note"}, modality=tool.modality,
                           auth_scope=tool.auth_scope)
            env.execute(a, policy.authorize(a, task, {}))
            n1, _, _, _ = actions_after_open(comp, f"o2-{int(fresh)}")
            assert n1 == expect_second, (fresh, n1)
        finally:
            comp.close()


def test_tool_reach_states_what_each_tool_reaches_from_the_task_resources(tmp_path):
    """Live attempt 5: the sandbox said 'no network', nothing said the browser may read https://* - with
    agent.proposer_tool_reach each tool's description states its reach in this run as data (no advice)."""
    from cam_live.agent import CamLiveAgent, tool_reach, with_reach
    from cam_live.contracts import ToolDescriptor
    from int_helpers import agent_config
    res = {"authorized_destinations": ["https://*", "http://*", "account:discord:1", "channel:discord:*"],
           "publishing": {"destinations": ["account:discord:1"]}}
    nav = ToolDescriptor(name="browser.navigate", modality="structured_browser", description="Load a URL.",
                         arg_schema={"type": "object", "properties": {"url": {"type": "string"}}},
                         side_effects="external_read")
    click = ToolDescriptor(name="browser.click", modality="structured_browser", description="Click.",
                           arg_schema={"type": "object", "properties": {"ref": {"type": "string"}}},
                           side_effects="external_write")
    py = ToolDescriptor(name="sandbox.python", modality="code", description="Run Python.", side_effects="local")
    send = ToolDescriptor(name="discord.send_message", modality="api", description="Post.",
                          arg_schema={"type": "object", "properties": {"channel_id": {"type": "string"}}},
                          side_effects="external_write")
    stats = ToolDescriptor(name="discord.get_guild_stats", modality="api", description="Stats.",
                           arg_schema={"type": "object", "properties": {}}, side_effects="external_read")
    note = ToolDescriptor(name="internal.note", modality="internal", description="Note.")
    assert tool_reach(nav, res) == "Reach in this run (authorized to read): https://*, http://*."
    assert "on no site" in tool_reach(click, res) and "reading: https://*, http://*" in tool_reach(click, res)
    assert tool_reach(py, res) == "Network in this run: none authorized."
    assert tool_reach(py, {**res, "code_network": ["api.github.com"]}) == "Network in this run: api.github.com."
    assert tool_reach(send, res) == "Write destinations in this run: account:discord:1, channel:discord:*."
    assert tool_reach(stats, res) == "" and tool_reach(note, res) == ""
    assert tool_reach(nav, {}) == "Reach in this run (authorized to read): no web address."
    assert with_reach(nav, res).description.endswith("https://*, http://*.") and with_reach(note, res) is note
    for word in ("should", "must", "try", "use the"):                         # data, not advice
        assert word not in " ".join(tool_reach(t, res) for t in (nav, click, py, send)).lower()
    from cam_live.agent import AgentSettings
    assert AgentSettings().proposer_tool_reach is False


def test_tool_reach_flag_reaches_the_proposer_prompt(tmp_path):
    import dataclasses
    from cam_live.agent import CamLiveAgent
    from cam_live.contracts import ToolDescriptor
    from cam_live.diagnostics.world import LabWorld, lab_task
    from int_helpers import agent_config, lab_config
    nav = ToolDescriptor(name="browser.navigate", modality="structured_browser", description="Load a URL.",
                         arg_schema={"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]},
                         side_effects="external_read", auth_scope="browser.read")
    out = {}
    for on in (False, True):
        clock = SimClock()
        a = CamLiveAgent(agent_config(seed=0, id_salt="bbreach", keep_prompts=True, proposer_tool_reach=on),
                         tempfile.mkdtemp(dir=str(tmp_path)), clock=clock)
        try:
            world = LabWorld(lab_config(300, target=30), clock)
            task = lab_task(world, "reach_0")
            task = dataclasses.replace(task, resources={**(task.resources or {}),
                                                        "authorized_destinations": ["https://*"]},
                                       interfaces=list(task.interfaces or []) + ["structured_browser"])
            a.set_objective(task)
            a.propose(list(world.discover_tools()) + [nav], 4)
            out[on] = str(((a.last.get("proposal") or {}).get("stats") or {}).get("prompt_text") or "")
        finally:
            a.close()
    assert "Reach in this run (authorized to read): https://*." in out[True], out[True][-300:]
    assert "Reach in this run" not in out[False]


def test_doctor_checks_chromium_as_the_browser_service_under_the_live_interpreter():
    """Live attempt 5: the browser service ran under .venv_ornith, whose share/cam_live/ms-playwright did not exist;
    the doctor, checking root's own Playwright download, said green. The check now looks where the service looks
    (this interpreter's prefix, the passed-through environment) as the browser uid, and fails closed."""
    import shutil
    import stat
    from cam_live.harness import users_exist
    from cam_live.runtime.doctor import browser_service_chromium_check as check
    if not users_exist():
        r = check("/nonexistent")
        assert r["ok"] is None and r["needed_for"] == "live"
        return
    r = check("/nonexistent-prefix")
    assert r["ok"] is False and r["needed_for"] == "live" and "--install-shared" in r["detail"]
    base = tempfile.mkdtemp(dir="/var/tmp")                    # searchable by other uids (a tmp_path is not)
    try:
        os.chmod(base, 0o755)
        exe = os.path.join(base, "share", "cam_live", "ms-playwright", "chromium-1", "chrome-linux64", "chrome")
        os.makedirs(os.path.dirname(exe))
        for d in (os.path.join(base, "share"), os.path.join(base, "share", "cam_live"),
                  os.path.join(base, "share", "cam_live", "ms-playwright"),
                  os.path.dirname(os.path.dirname(exe)), os.path.dirname(exe)):
            os.chmod(d, 0o755)
        with open(exe, "w") as f:
            f.write("#!/bin/sh\n")
        assert check(base)["ok"] is False                      # present but not executable by the browser uid
        os.chmod(exe, 0o755 | stat.S_IXOTH)
        r = check(base)
        assert r["ok"] is True and r["detail"].startswith(exe)
    finally:
        shutil.rmtree(base, ignore_errors=True)
