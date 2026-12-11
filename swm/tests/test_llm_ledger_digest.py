"""Phase II: every ledger row carries response_sha256 (and request_sha256), so provenance claims can be checked."""
import json

from swm.llm import LLMClient


def test_ledger_row_has_response_and_request_digest(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "dummy")
    ledger = tmp_path / "ledger.jsonl"
    c = LLMClient("ds-flash", run_id="t_digest", ledger=ledger)
    data = {"choices": [{"message": {"content": "hello", "tool_calls": []}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1}}
    monkeypatch.setattr(c, "_post", lambda body: (data, 0.01))
    monkeypatch.setattr(c, "_check_budget", lambda: None)
    res = c.chat([{"role": "user", "content": "hi"}], purpose="test")
    rows = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["response_sha256"] == LLMClient.response_sha256(res)
    assert len(rows[0]["request_sha256"]) == 64
    # a different response gives a different digest
    res.text = "hellp"
    assert rows[0]["response_sha256"] != LLMClient.response_sha256(res)
