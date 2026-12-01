"""Operator notices: information CAM did not ask for, delivered once as an operator-labelled observation."""
from cam_live.contracts import Trust
from cam_live.harness.internal import InternalExecutor
from cam_live.harness.operator_requests import OperatorRequests


def test_a_notice_is_delivered_once_under_the_operator_label(tmp_path):
    reqs = OperatorRequests(str(tmp_path))
    rec = reqs.notify("the browser interface was repaired; direct navigation works")
    assert rec["status"] == "notice" and rec["request_id"].startswith("ntc_")
    assert reqs.open_requests() == []                         # nothing waits on the operator
    ex = InternalExecutor(str(tmp_path))
    got = reqs.undelivered_answers()
    assert [r["request_id"] for r in got] == [rec["request_id"]] and reqs.undelivered_answers() == []
    obs = ex.answer_events(got[0], 0.0)
    assert len(obs) == 1 and obs[0].provenance.trust == Trust.OPERATOR
    assert "operator notice" in obs[0].text and "browser interface was repaired" in obs[0].text
