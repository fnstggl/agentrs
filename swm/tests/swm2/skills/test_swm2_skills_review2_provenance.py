"""Review 2, fix 4: provenance regressions N6a (control), N6b, N7a, N7b, plus the failed-call claim rule.

Source: ``swm/archaeology/raw/P2_review2_skills/provenance.py`` (the reviewer's script; read, not modified) and
``swm/archaeology/P2_review2_skills.md`` §3.3. PRODUCTION mode (``allow_fake=False``) throughout.

* N6: a real ``swm.llm.LLMClient`` whose HTTP transport is stubbed (no socket, no spend) writes its own ledger row
  into a temp file (never results/cost_ledger.jsonl), with the top-level ``response_sha256`` of b48e8a8.
* N7: COPIES of the smoke's call log (legacy records: no hash chain, no nonce); the real ledger is read only.

    cd /home/user/agentrs && /home/user/swm_ext/venvs/swm/bin/python -m pytest -q \\
        swm/tests/swm2/skills/test_swm2_skills_review2_provenance.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

TRACK = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TRACK / "src"))

from swm2.skills import LLMCallLog, SkillLibrary  # noqa: E402
from swm2.skills.library import ProvenanceError  # noqa: E402
from swm2.skills.llmlog import _line_sha, _rec_hash  # noqa: E402
from swm2.skills.record import Provenance, SkillRecord  # noqa: E402
from swm2.skills.synthesis import call_logged  # noqa: E402

SMOKE = TRACK / "archaeology" / "raw" / "P2_skills_impl" / "p2dev_skills_smoke"
LEDGER = TRACK / "results" / "cost_ledger.jsonl"
REAL_ID = "llm-b7847735f1b4c70b"
FAILED_ID = "llm-eb5dc6450e251e5e"
RUN = "p2review2_offline"
REAL_CODE = "def ok_skill(x: str) -> dict:\n    return {\"x\": x}\n"
HAND_CODE = "def ok_skill(x: str) -> dict:\n    return {\"x\": x, \"hand_written\": True}\n"


def _text(code: str) -> str:
    return json.dumps({"name": "ok_skill", "doc": "d", "code": code, "replay_args": {"x": "a"}})


def offline_client(monkeypatch, ledger: Path, text: str, finish: str = "stop"):
    """A real LLMClient (its own chat -> _record path writes the ledger row); only the transport is canned."""
    from swm.llm import LLMClient
    monkeypatch.setenv("DEEPSEEK_API_KEY", "dummy-not-used")
    c = LLMClient("ds-flash", run_id=RUN, ledger=ledger)
    data = {"choices": [{"message": {"content": text}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 1234, "completion_tokens": 567}}
    monkeypatch.setattr(c, "_post", lambda body: (data, 0.01))
    monkeypatch.setattr(c, "_check_budget", lambda: None)
    return c


def _rec(code: str, cid: str, run: str = RUN) -> SkillRecord:
    return SkillRecord("ok_skill", 1, code, provenance=Provenance(run, ["trace:t#1"], [cid], "llm", origin="live"))


def _rebuild_chain(path: Path) -> None:
    """What any writer with file access can do: the chain is an unkeyed sha256 chain."""
    out, prev = [], ""
    for line in [x for x in path.read_text().splitlines() if x.strip()]:
        r = json.loads(line)
        if "hash" in r:
            r["prev"] = prev
            r["hash"] = _rec_hash(r)
            line = json.dumps(r, default=str)
        out.append(line)
        prev = _line_sha(line)
    path.write_text("\n".join(out) + "\n")


@pytest.fixture()
def n6(tmp_path, monkeypatch):
    ledger = tmp_path / "ledger_offline.jsonl"
    log = LLMCallLog(tmp_path / "calls.jsonl")
    client = offline_client(monkeypatch, ledger, _text(REAL_CODE))
    status, _, ids, _, _ = call_logged(client, log, [{"role": "user", "content": "unit prompt (offline test)"}],
                                       purpose="skill_synthesize", learner_run=RUN)
    assert status == "ok"
    return {"tmp": tmp_path, "ledger": ledger, "log": log, "cid": ids[-1]}


def test_N6a_control_offline_live_call_is_verified(n6):
    row = json.loads(n6["ledger"].read_text().splitlines()[-1])
    assert row.get("response_sha256")                                   # top level, written by swm.llm itself
    lib = SkillLibrary.open(n6["tmp"] / "lib", n6["log"], ledger=n6["ledger"])
    assert lib.call_verdict(n6["cid"]) == ("live", "")
    lib.propose(_rec(REAL_CODE, n6["cid"]))
    assert lib.current("ok_skill") is not None


def test_N6b_text_swapped_and_chain_rebuilt_is_refused(n6):
    path = n6["tmp"] / "calls.jsonl"
    lines = path.read_text().splitlines()
    r = json.loads(lines[-1])
    r["text"] = _text(HAND_CODE)
    import hashlib
    r["response_sha256"] = hashlib.sha256(r["text"].encode()).hexdigest()   # the log's own digest, recomputed
    lines[-1] = json.dumps(r, default=str)
    path.write_text("\n".join(lines) + "\n")
    _rebuild_chain(path)
    n6["log"].refresh()
    assert n6["log"].chain()[n6["cid"]] == "ok"                         # the unkeyed chain cannot tell
    lib = SkillLibrary.open(n6["tmp"] / "lib_b", n6["log"], ledger=n6["ledger"])
    kind, why = lib.call_verdict(n6["cid"])
    assert kind == "" and "response_sha256 differs" in why
    with pytest.raises(ProvenanceError, match="response_sha256 differs"):
        lib.propose(_rec(HAND_CODE, n6["cid"]))


def test_ok_line_cannot_take_over_the_ledger_row_of_a_failed_call(tmp_path, monkeypatch):
    """Claims count calls of every status (library.py ``_ledger_claims``): a forged "ok" record that copies a
    truncated call's nonce, prompt, usage AND text (so even the response digest matches) is refused, because the
    failed call already backs that ledger row."""
    ledger = tmp_path / "ledger.jsonl"
    log = LLMCallLog(tmp_path / "calls.jsonl")
    client = offline_client(monkeypatch, ledger, _text(REAL_CODE), finish="length")   # logged as truncated
    status, _, ids, _, _ = call_logged(client, log, [{"role": "user", "content": "p"}], purpose="skill_synthesize",
                                       learner_run=RUN, retry_budget=100)
    first = log.get(ids[0])
    assert first["status"] in ("truncated", "failed")
    forged = log.record(purpose=first["purpose"], model=first["model"], messages=first["messages"],
                        max_tokens=first["max_tokens"], text=first["text"], finish="stop", usage=first["usage"],
                        status="ok", learner_run=RUN, meta=first["meta"], llm_run_id=first["llm_run_id"],
                        tool_calls=first.get("tool_calls"))
    lib = SkillLibrary.open(tmp_path / "lib", log, ledger=ledger)
    kind, why = lib.call_verdict(forged)
    assert kind == "" and "already backs call" in why, (kind, why)
    with pytest.raises(ProvenanceError):
        lib.propose(_rec(REAL_CODE, forged))


smoke_only = pytest.mark.skipif(not ((SMOKE / "llm_calls.jsonl").exists() and LEDGER.exists()),
                                reason="smoke call log / cost ledger absent")


@smoke_only
def test_N7a_legacy_text_edited_in_place_is_unverifiable(tmp_path):
    p = tmp_path / "edited.jsonl"
    hand = "def send_gmail_message(to: list) -> dict:\n    return {}\n"
    out = []
    for line in (SMOKE / "llm_calls.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["call_id"] == REAL_ID:
            r["text"] = json.dumps({"name": "send_gmail_message", "code": hand})
            line = json.dumps(r)
        out.append(line)
    p.write_text("\n".join(out) + "\n")
    log = LLMCallLog(p)
    assert log.chain()[REAL_ID] == "legacy"
    lib = SkillLibrary.open(tmp_path / "lib", log, ledger=LEDGER)
    assert lib.call_verdict(REAL_ID)[0] == "unverifiable"
    rec = SkillRecord("send_gmail_message", 1, hand, provenance=Provenance("p2dev_skills_smoke", ["trace:t#1"],
                                                                           [REAL_ID], "llm"))
    with pytest.raises(ProvenanceError, match="unverifiable"):
        lib.propose(rec)


@smoke_only
def test_N7b_new_legacy_ok_line_on_a_failed_calls_row_is_refused(tmp_path):
    p = tmp_path / "appended.jsonl"
    shutil.copy(SMOKE / "llm_calls.jsonl", p)
    failed = next(json.loads(x) for x in p.read_text().splitlines() if json.loads(x)["call_id"] == FAILED_ID)
    hand = "def send_gmail_message(to: list) -> dict:\n    return {}\n"
    forged = {"call_id": "llm-0ddba11c0ddba11c", "ts": failed["ts"], "purpose": "skill_synthesize",
              "model": failed["model"], "learner_run": "p2dev_skills_smoke", "status": "ok",
              "usage": failed["usage"], "messages": failed["messages"], "max_tokens": 24000,
              "text": json.dumps({"name": "send_gmail_message", "code": hand}), "finish_reason": "stop",
              "meta": failed.get("meta") or {}}
    with p.open("a") as f:
        f.write(json.dumps(forged) + "\n")
    log = LLMCallLog(p)
    lib = SkillLibrary.open(tmp_path / "lib", log, ledger=LEDGER)
    assert lib.call_verdict("llm-0ddba11c0ddba11c")[0] != "live"
    rec = SkillRecord("send_gmail_message", 1, hand, provenance=Provenance("p2dev_skills_smoke", ["trace:t#1"],
                                                                           ["llm-0ddba11c0ddba11c"], "llm"))
    with pytest.raises(ProvenanceError):
        lib.propose(rec)
