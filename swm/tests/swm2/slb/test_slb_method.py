"""``SWMv2Method`` (official ServeLearnBench ``Method``) with a scripted learner on recorded banking_l1 records:
lifecycle, push-only briefing within the v1-equal budget, hidden fields never seen, the learner budget, restore
(criterion I semantics of v1's ``_RestoreMixin``). No network, no paid call. Needs ``servelearnbench``."""
from __future__ import annotations

import json

import pytest

pytest.importorskip("servelearnbench")

from slbfix import MARK, NoCallLLM, make_bundle, recording_learner, results, scan  # noqa: E402

from swm.llm import ChatResult, Usage  # noqa: E402
from swm2.knowledge.schema import approx_tokens  # noqa: E402
from swm2.slb import push  # noqa: E402
from swm2.slb.method import BlockBudgetLLM, LearnerBudgetExhausted, SWMv2Method, move_aside  # noqa: E402

KEYS = ("repo_content", "predictions", "wm_hypotheses", "context", "probe_briefings")


class Task:
    def __init__(self, instruction: str) -> None:
        self.instruction = instruction

    @property
    def task_id(self) -> str:
        raise AssertionError("context() read task_id")


def make(store, learner=None, **kw):
    kw.setdefault("l3_every_blocks", 2)
    kw.setdefault("bundle_every", 2)
    m = SWMv2Method(learner if learner is not None else recording_learner(), store, **kw)
    return m


def run(store, blocks, learner=None, **kw):
    m = make(store, learner, **kw)
    m.setup(make_bundle())
    for b in blocks:
        m.update(results(b))
    return m


def log(store):
    return [json.loads(x) for x in (store / "learning_log.jsonl").read_text().splitlines()]


def probes(blocks):
    return [d["instruction"] for b in blocks for d in b[::5]]


def served(m, blocks):
    return [m.context(Task(i), "test", 0) for i in probes(blocks)]


@pytest.fixture(scope="module")
def ref(tmp_path_factory, blocks):
    """The uninterrupted three-block run every restore test is compared with."""
    store = tmp_path_factory.mktemp("ref") / "memory"
    m = run(store, blocks)
    return {"m": m, "store": store, "log": log(store), "served": served(m, blocks)}


# ---------------------------------------------------------------------------------------------------- lifecycle
def test_empty_memory_gives_empty_context(tmp_path, blocks):
    m = make(tmp_path / "memory")
    m.setup(make_bundle())
    assert m.context(Task(blocks[0][0]["instruction"]), "serving", 0) == ""
    assert m.row_extra(Task("x"), "serving", 0) == {"swm2_blocks": 0, "swm2_active_entries": 0,
                                                     "swm2_context_tokens": 0}


def test_lifecycle(ref, blocks):
    m, store, recs = ref["m"], ref["store"], ref["log"]
    assert [r["block"] for r in recs] == [1, 2, 3] and [r["t_max"] for r in recs] == [12, 24, 96]
    for r in recs:
        for k in ("l0", "l2", "budget", "size", "briefing", "context_tokens", "context_text", "digests", "commits",
                  "learn_cost_usd", "usage_by_role", "probe_instructions_sha", "started", "finished"):
            assert k in r, k
        assert r["l0"]["commit"] in r["commits"] and r["commits"][0] == r["l0"]["commit"]
        assert r["l2"]["engine"] and r["l2"]["stopped"] in ("final", "max_turns", "tool_budget")
    assert "l3" not in recs[0] and "l3" in recs[1] and "l3" not in recs[2]  # L3 every 2 blocks here
    assert sum(r["l2"]["writes"] for r in recs) > 0
    assert all((store / "blocks" / f"b{n:03d}.json").exists() for n in (1, 2, 3))
    assert (store / "knowledge.git.bundle").exists() and (store / "knowledge_head.txt").exists()
    assert m.n_blocks == 3 and m.swm.state["t"] == 96 and m.swm.state["n_episodes"] == 36
    ep = m.swm.repo.view.peek("e-banking-t85")
    assert ep is not None and ep.kind == "episode" and ep.payload["reward"] in (0.0, 1.0)
    # every evidence id the learner cited resolves to a logged transition or an episode record
    view = m.swm.repo.view
    cited = {e for i in view.ids() for e in (view.peek(i).evidence_for or []) + (view.peek(i).evidence_against or [])}
    assert cited and all(m.swm.resolve(e) for e in cited)
    # learner usage booked under its own role, separately from the executor (which the runner meters)
    assert m.learner_usage()["learner_L2"]["calls"] > 0
    assert all(r["usage_by_role"].get("executor", {}).get("calls", 0) == 0 for r in recs)
    assert all(x is not None and x <= 32000 for x in m.learn_llm.max_tokens)
    assert m.learn_llm.tool_names[0] and all(n.startswith(("kn_", "wm_")) for n in m.learn_llm.tool_names[0])
    assert recs[-1]["context_text"] and recs[-1]["context_tokens"] <= push.v1_budget("banking_l1")


def test_config_line_is_stable(ref):
    c = ref["m"].config()
    assert c["method"] == "swm2" and c["push_only"] is True and c["learn_max_tokens"] == 32000
    assert c["block_learn_tokens"] == 32000 and c["briefing_tokens"] == 1939
    json.dumps(c)


# ---------------------------------------------------------------------------------------------------- push-only
def test_context_is_pure_push_only_and_within_budget(tmp_path, blocks):
    m = run(tmp_path / "memory", blocks, briefing_tokens=400)
    head, n_tr = m.swm.repo.head, len(m.swm.wm.store)
    for instr in probes(blocks):
        text = m.context(Task(instr), "test", 0)
        assert text and approx_tokens(text) <= 400
        assert not push.mentions_pull(text) and "wm(" not in text
        assert text == m.context(Task(instr), "serving", 3)  # phase and window are ignored
        body = instr.split("\n", 2)[-1]
        assert text == m.context(Task(f"Current timestamp: 999\n\n{body}"), "test", 0)  # timestamp-insensitive
        assert m.row_extra(Task(instr), "test", 0)["swm2_context_tokens"] == approx_tokens(text)
    assert m.swm.repo.head == head and len(m.swm.wm.store) == n_tr
    assert not any(hasattr(m, a) for a in ("tools", "extra_tools", "agent_tools"))  # no tool for the executor


# ---------------------------------------------------------------------------------------------------- fences
def test_learner_never_sees_hidden_fields(ref):
    """Results whose task_id raises and carry the marker in hidden-looking attributes, a bundle whose hidden fields
    raise on any use and whose meta carries the marker: the marker reaches no prompt and no file."""
    assert ref["m"].learn_llm.prompts
    assert not any(MARK in p for p in ref["m"].learn_llm.prompts)
    assert scan(ref["store"]) == []
    for p in ref["m"].learn_llm.prompts:  # the learner gets records, scores and read documents, nothing else
        assert "task_id" not in p and "bank_" not in p


# ---------------------------------------------------------------------------------------------------- budget
class Hungry:
    """Always calls a tool and spends every output token it is offered."""
    alias = "hungry"
    wants_structured = False

    def __init__(self) -> None:
        self.offered: list[int] = []

    def chat(self, messages, **kw):
        self.offered.append(kw["max_tokens"])
        tc = [{"id": f"c{len(self.offered)}", "type": "function",
               "function": {"name": "kn_index", "arguments": json.dumps({"scope": "banking"})}}]
        return ChatResult("", "", Usage(prompt_tokens=100, completion_tokens=min(kw["max_tokens"], 20000), calls=1),
                          {"choices": [{"message": {"content": ""}}]}, tc)


def test_block_budget_llm_clamps_and_stops():
    u = Usage()
    b = BlockBudgetLLM(Hungry(), u, per_call=32000, per_block=40000)
    b.start()
    b.chat([], max_tokens=32000)
    b.chat([], max_tokens=32000)
    assert b.llm.offered == [32000, 20000] and b.clamped == 1 and b.used == 40000 and u.completion_tokens == 40000
    with pytest.raises(LearnerBudgetExhausted):
        b.chat([], max_tokens=32000)
    b.start()
    assert b.used == 0 and b.chat([], max_tokens=500) and b.llm.offered[-1] == 500


def test_block_budget_ends_the_l2_session(tmp_path, blocks):
    h = Hungry()
    m = run(tmp_path / "memory", blocks[:1], learner=h, l2_max_turns=8, l2_max_tool_calls=50)
    r = log(tmp_path / "memory")[0]
    assert r["l2"]["stopped"] == "block_budget"
    assert r["budget"]["output_tokens_used"] == 32000 and r["budget"]["calls"] == 2
    assert r["budget"]["clamped_calls"] == 1 and h.offered == [32000, 12000]
    assert m.usage.completion_tokens == 32000


def test_e1_engine(tmp_path, blocks):
    m = run(tmp_path / "memory", blocks[:1], engine="E1")
    r = log(tmp_path / "memory")[0]
    assert r["l2"]["engine"] and r["l2"]["turns"] == 1 and m.config()["engine"] == "E1"


# ---------------------------------------------------------------------------------------------------- restore
def _same_as_ref(m, ref, blocks):
    recs = log(m.store_dir)
    assert [r["block"] for r in recs] == [1, 2, 3]
    for k in KEYS:
        assert recs[-1]["digests"][k] == ref["log"][-1]["digests"][k], k
    assert recs[-1]["context_text"] == ref["log"][-1]["context_text"]
    assert served(m, blocks) == ref["served"]


def test_restore_continues_without_relearning(tmp_path, blocks, ref):
    store = tmp_path / "memory"
    run(store, blocks[:2])
    learner = recording_learner()
    m = make(store, learner)
    assert m.enable_restore() == 2
    m.setup(make_bundle())
    m.update(results(blocks[0]))
    with pytest.raises(RuntimeError, match="serving resumed"):
        m.context(Task("x"), "serving", 0)
    m.update(results(blocks[1]))
    assert learner.prompts == []  # fast-forwarded: no learner call
    m.update(results(blocks[2]))  # learned normally
    assert learner.prompts
    _same_as_ref(m, ref, blocks)


def test_restore_after_kill_between_checkpoint_and_log_line(tmp_path, blocks, ref):
    store = tmp_path / "memory"
    run(store, blocks[:2])
    lines = (store / "learning_log.jsonl").read_text().splitlines()
    (store / "learning_log.jsonl").write_text(lines[0] + "\n")  # block 2 checkpointed, its log line lost
    m = make(store, recording_learner())
    assert m.enable_restore() == 1
    m.setup(make_bundle())  # writes block 2's line from the checkpoint
    assert len(log(store)) == 2
    for b in blocks:
        m.update(results(b))
    _same_as_ref(m, ref, blocks)


def test_restore_after_kill_inside_update(tmp_path, blocks, ref):
    store = tmp_path / "memory"
    m0 = run(store, blocks[:2])

    def boom(note=""):
        raise KeyboardInterrupt("killed")
    m0.swm.save = boom
    with pytest.raises(KeyboardInterrupt):
        m0.update(results(blocks[2]))  # block 3's commits are made, its checkpoint and log line are not
    assert m0.swm.repo.head != log(store)[-1]["digests"]["repo_head"]
    m = make(store, recording_learner())
    assert m.enable_restore() == 2
    m.setup(make_bundle())  # the repository is brought back to the checkpoint's tree
    for b in blocks:
        m.update(results(b))
    _same_as_ref(m, ref, blocks)


def test_restore_refusals(tmp_path, blocks):
    store = tmp_path / "memory"
    run(store, blocks[:2])
    with pytest.raises(RuntimeError, match="already holds a checkpoint"):
        make(store).setup(make_bundle())
    m = make(store, NoCallLLM(), briefing_tokens=999)
    m.enable_restore()
    with pytest.raises(RuntimeError, match="configuration differs"):
        m.setup(make_bundle())
    m = make(store, NoCallLLM())
    m.enable_restore()
    m.setup(make_bundle())
    with pytest.raises(RuntimeError, match="does not match the logged block"):
        m.update(results(blocks[1]))
    # a log that does not match the checkpoint
    recs = log(store)
    recs[-1]["digests"]["repo_content"] = "0" * 64
    (store / "learning_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    m = make(store, NoCallLLM())
    m.enable_restore()
    m.setup(make_bundle())
    m.update(results(blocks[0]))
    with pytest.raises(RuntimeError, match="does not reproduce the logged digests"):
        m.update(results(blocks[1]))


def test_move_aside(tmp_path, blocks):
    store = tmp_path / "memory"
    run(store, blocks[:1])
    moved = move_aside(store)
    assert moved and moved.exists() and not store.exists() and (moved / "learning_log.jsonl").exists()
    assert move_aside(store) is None
