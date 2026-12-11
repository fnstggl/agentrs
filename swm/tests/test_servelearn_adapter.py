"""ServeLearnBench adapter: record parsing and cheat fences. Runs only where servelearnbench is installed."""
from __future__ import annotations

import json

import pytest

slb = pytest.importorskip("servelearnbench")

from servelearnbench import protocol  # noqa: E402
from servelearnbench.methods import EpisodeResult  # noqa: E402

from swm.adapters.servelearn import NotesMethod, SWMMethod, compact_record, parse_record  # noqa: E402
from swm.llm import ChatResult, Usage  # noqa: E402

RECORD = """INSTRUCTION: Current timestamp: 5

Card queue entry TXN-1: $546.93 at Statica (MER-137) on account ACC-1. Settle it.

[step 1]
  action: read_docs({"doc": "policy", "section": "cards"})
  observation: Electronics purchases above $500.00 are escalated with reason over_limit.

[step 2]
  action: get_case_details({"case_id": "TXN-1"})
  observation: {"case_id": "TXN-1", "kind": "card_transaction", "amount": 546.93}

[step 3]
  action: escalate_case({"case_id": "TXN-1", "reason": "over_limit"})
  observation: Case TXN-1 escalated (over_limit)

[step 4]
  action: finish({})

Score: 0/100."""


class FakeLLM:
    alias = "fake"

    def __init__(self):
        self.prompts = []

    def chat(self, messages, purpose, **kw):
        self.prompts.append(messages[0]["content"])
        if purpose == "learn_rules":
            text = json.dumps({"analysis": "a", "edits": [
                {"op": "add", "kind": "policy", "statement": "Electronics limit is above 546.93",
                 "when": "electronics card purchase", "then": "approve up to the limit", "confidence": 0.6,
                 "evidence": [5]}], "experiments": []})
        else:
            text = "- a note"
        return ChatResult(text, "", Usage(cost_usd=0.001, calls=1), {})


class Tool:
    def get_info(self):
        return {"type": "function", "function": {"name": "approve_case", "description": "approve"}}


class Secret:
    def __getattr__(self, k):  # any access to hidden material fails the test
        raise AssertionError(f"adapter touched hidden bundle field: {k}")


def bundle():
    return {"meta": {"domain": "banking", "system_prompt": "sys"}, "tools": [Tool()], "rules": Secret(),
            "serving": Secret(), "test_set": Secret()}


def result():
    return EpisodeResult(task_id="b1_secret_family_adapt_w0", instruction="Current timestamp: 5\n\nCard queue...",
                         timestamp=5, reward=0.0, record=RECORD)


def test_parse_record():
    steps = parse_record(RECORD)
    assert [s["action"] for s in steps] == ["read_docs", "get_case_details", "escalate_case", "finish"]
    assert steps[2]["args"] == {"case_id": "TXN-1", "reason": "over_limit"}
    assert "escalated" in steps[2]["obs"]
    txt = compact_record(result())
    assert "SCORE 0/100" in txt and "escalate_case" in txt


@pytest.mark.parametrize("cls", [SWMMethod, NotesMethod])
def test_fences(tmp_path, cls):
    llm = FakeLLM()
    m = cls(llm, tmp_path)
    m.setup(bundle())
    assert not hasattr(m, "bundle"), "setup() must not keep the bundle"
    before = m.context(None, "test", 3)
    m.update([result()])
    after = m.context(None, "test", 0)
    # context() is a pure function of learned state: phase/window/task do not change it
    assert m.context(None, "serving", 2) == after
    assert before == "" or before != after
    # learner prompts never contain the task id (it encodes the hidden family on some scenarios)
    assert all("secret_family" not in p for p in llm.prompts)
    # documentation the agent read is passed to the learner
    assert any("Electronics purchases above $500.00" in p for p in llm.prompts)


def test_swm_rule_rendered(tmp_path):
    m = SWMMethod(FakeLLM(), tmp_path)
    m.setup(bundle())
    m.update([result()])
    ctx = m.context(None, "test", 0)
    assert "Electronics limit is above 546.93" in ctx
    assert "last confirmed t5" in ctx
    assert (tmp_path / "swm" / "swm.json").exists()
    assert protocol.strip_timestamp(result().instruction).startswith("Card queue")


def test_swm_v2_rejects_change_claims_the_records_do_not_back(tmp_path):
    """swm_v2: a change claim is accepted only if the cited failing episode is in the block, scored < 100, actually
    contains the cited decision, and the old rule prescribed that decision. The default SWM is unaffected."""
    from swm.store import Rule
    m = SWMMethod(FakeLLM(), tmp_path, verify_changes=True, label="swm_v2")
    m.domain = "banking"
    m.swm.apply("add", "rule", "R0001", Rule(id="R0001", kind="policy", statement="electronics over 500 escalate",
                                              when="electronics", then="escalate_case(over_limit)", domain="banking"),
                episode="t1", reason="test", model="fake")
    ep = EpisodeResult(task_id="x", instruction="Current timestamp: 5\n\nq", timestamp=5, reward=0.0, record=RECORD)
    m._block = [ep]
    old = m.swm.rules["R0001"]
    ok = {"failed_with": {"t": 5, "action": "escalate_case(over_limit)"}}
    assert m._unverified_change(ok, old) == ""
    assert "never called" in m._unverified_change({"failed_with": {"t": 5, "action": "deny_case(corridor_blocked)"}}, old)
    assert "not in this block" in m._unverified_change({"failed_with": {"t": 9, "action": "escalate_case"}}, old)
    assert "no failing episode" in m._unverified_change({}, old)
    m._block = [EpisodeResult(task_id="x", instruction="q", timestamp=5, reward=1.0, record=RECORD)]
    assert "scored 100" in m._unverified_change(ok, old)
    # a rejected claim keeps the old rule active and counts the cited episodes against it
    m._block = [ep]
    done = m._apply_edits([{"op": "revise", "id": "R0001", "changed": True, "statement": "now approve",
                            "evidence": [5], "failed_with": {"t": 5, "action": "approve_case"}}], "t5")
    assert done[0]["op"] == "rejected_change" and m.swm.rules["R0001"].status != "retired"
    assert "t5" in m.swm.rules["R0001"].evidence_against
    # default SWM: same edit is applied as a change (frozen behaviour)
    m0 = SWMMethod(FakeLLM(), tmp_path / "d")
    m0.domain = "banking"
    m0.swm.apply("add", "rule", "R0001", Rule(id="R0001", kind="policy", statement="s", when="w",
                                               then="escalate_case(over_limit)", domain="banking"),
                 episode="t1", reason="test", model="fake")
    assert m0._apply_edits([{"op": "revise", "id": "R0001", "changed": True, "statement": "now approve",
                             "evidence": [5]}], "t5")[0]["op"] == "change"


def _block(t0):
    return [EpisodeResult(task_id=f"b1_f_adapt_w0_{t}", instruction=f"Current timestamp: {t}\n\nCard queue...",
                          timestamp=t, reward=0.0, record=RECORD.replace("timestamp: 5", f"timestamp: {t}"))
            for t in range(t0, t0 + 3)]


@pytest.mark.parametrize("kind", ["swm", "notes"])
def test_restore_fast_forwards_logged_blocks_without_learning(tmp_path, kind):
    def make(llm):
        if kind == "swm":
            return SWMMethod(llm, tmp_path / "mem", block_size=3)
        return NotesMethod(llm, tmp_path / "mem", block_size=3, consolidate_every=2)
    blocks = [_block(t) for t in (1, 4, 7)]
    a = make(FakeLLM())
    a.setup(bundle())
    for b in blocks[:2]:
        a.update(b)
    ctx_a = a.context(None, "serving", 0)
    assert ctx_a  # something was learned
    with (tmp_path / "mem" / "learning_log.jsonl").open("a") as f:  # a learner-call error line is not a block
        f.write(json.dumps({"error": "learn_rules: timeout", "block": "t9"}) + "\n")
    # a crash; the Runner replays the two completed blocks into a fresh learner
    llm = FakeLLM()
    b = make(llm)
    assert b.enable_restore() == 2
    b.setup(bundle())
    with pytest.raises(RuntimeError):  # serving cannot resume before the restore point
        b.context(None, "serving", 0)
    for blk in blocks[:2]:
        b.update(blk)
    assert llm.prompts == []  # nothing re-learned
    assert b.context(None, "serving", 0) == ctx_a and b.n_blocks == 2
    b.update(blocks[2])  # learning continues normally after the restore point
    assert llm.prompts and b.n_blocks == 3


def test_restore_refuses_a_replay_that_does_not_match_the_log(tmp_path):
    a = SWMMethod(FakeLLM(), tmp_path / "mem", block_size=3)
    a.setup(bundle())
    a.update(_block(1))
    b = SWMMethod(FakeLLM(), tmp_path / "mem", block_size=3)
    b.enable_restore()
    b.setup(bundle())
    with pytest.raises(RuntimeError):
        b.update(_block(4))


class EmptyFirstLLM(FakeLLM):
    """The first call for each purpose returns no answer, as when reasoning uses the whole token budget."""

    def __init__(self):
        super().__init__()
        self.calls: dict[str, int] = {}

    def chat(self, messages, purpose, **kw):
        self.calls[purpose] = self.calls.get(purpose, 0) + 1
        if self.calls[purpose] == 1:
            self.prompts.append(messages[0]["content"])
            return ChatResult("", "", Usage(cost_usd=0.001, calls=1), {})
        return super().chat(messages, purpose, **kw)


def _log(tmp_path):
    return [json.loads(x) for x in (tmp_path / "learning_log.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("retries", [0, 1])
def test_swm_learner_retry_is_opt_in(tmp_path, retries):
    llm = EmptyFirstLLM()
    m = SWMMethod(llm, tmp_path, learn_retries=retries)
    m.setup(bundle())
    m.update([result()])
    rec = [r for r in _log(tmp_path) if isinstance(r.get("block"), int)][-1]
    assert llm.calls["learn_rules"] == 1 + retries
    if retries == 0:  # default: the empty answer loses the block's update, exactly as in the registered runs
        assert rec.get("error") == "unparseable learner output"
        assert "retries" not in rec
        assert "Electronics limit" not in m.context(None, "test", 0)
    else:
        assert "error" not in rec and rec["retries"] == 1
        assert "Electronics limit is above 546.93" in m.context(None, "test", 0)
    assert m.config()["learn_retries"] == retries


@pytest.mark.parametrize("retries", [0, 1])
def test_notes_learner_retry_is_opt_in(tmp_path, retries):
    llm = EmptyFirstLLM()
    m = NotesMethod(llm, tmp_path, learn_retries=retries)
    m.setup(bundle())
    m.update([result()])
    rec = _log(tmp_path)[-1]
    assert llm.calls["learn_notes"] == 1 + retries
    if retries == 0:
        assert rec["added"] == "" and m.context(None, "test", 0) == "" and "retries" not in rec
    else:
        assert rec["added"] == "- a note" and "- a note" in m.context(None, "test", 0) and rec["retries"] == 1
    assert m.config()["learn_retries"] == retries
