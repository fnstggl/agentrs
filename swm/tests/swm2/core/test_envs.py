"""swm2.envs: toy dev env (hidden mechanics, drift) and the AutomationBench action-key mapping (pure Python)."""
import pytest

from swm2.envs.ab import ReservedTaskError, ab_action_key, is_dev, reservation
from swm2.envs.protocol import feedback_text, scalar_feedback
from swm2.envs.toy import Request, ToyShopDev


def test_toy_mechanics_and_scalar_feedback():
    dev = ToyShopDev(n_tasks=6, seed=3)
    ref = dev.add_task("toy-manual-0001", [Request("O-1", "delivered", 300.0, 250.0)])
    env, task = dev.make(ref, t=0)
    assert "O-1" in task.instruction and "$250" in task.instruction
    assert task.instruction.count("threshold") == 0 and "200" not in task.instruction  # hidden mechanic
    ok, obs = env.execute("refund", {"order_id": "O-1", "amount": 250.0})
    assert obs.startswith("Error") and "approval limit" in obs
    fb = dev.evaluate(ref, env)
    assert fb.success is False and fb.reward == 0.0
    ok, obs = env.execute("escalate", {"order_id": "O-1", "amount": 250.0})
    fb = dev.evaluate(ref, env)
    assert fb.success is True and fb.score == 1.0 and fb.text == feedback_text(True, 1.0)
    # the feedback object carries no rubric, only the scalar protocol
    assert set(fb.as_dict()) == {"success", "score", "text"}
    assert scalar_feedback(False, 0.5).text == feedback_text(False, 0.5)


def test_toy_drift_switch():
    dev = ToyShopDev(n_tasks=4, seed=1, threshold=200, drift_at=10, threshold_after=100)
    ref = dev.add_task("toy-manual-0002", [Request("O-2", "delivered", 300.0, 150.0)])
    env, _ = dev.make(ref, t=5)
    assert not env.execute("refund", {"order_id": "O-2", "amount": 150.0})[1].startswith("Error")
    env, _ = dev.make(ref, t=11)
    assert "approval limit" in env.execute("refund", {"order_id": "O-2", "amount": 150.0})[1]
    assert dev.expected(Request("O-2", "delivered", 300.0, 150.0), 11) == "escalate"


@pytest.mark.parametrize("name,args,key", [
    ("api_fetch", {"method": "GET", "url": "https://gmail.googleapis.com/gmail/v1/users/me/messages/msg_fac_011"},
     "get_gmail/gmail/v1/users/{id}/messages/{id}"),
    ("api_fetch", {"method": "post", "url": "https://app.asana.com/api/1.0/tasks?opt=1"}, "post_asana/api/1.0/tasks"),
    ("api_fetch", {"method": "GET", "url": "https://yoursubdomain.freshdesk.com/api/v2/tickets/1001"},
     "get_freshdesk/api/v2/tickets/{id}"),
    ("api_fetch", {"method": "POST", "url": "https://sheets.googleapis.com/v4/spreadsheets/abc123/values/Sheet1!A1:append"},
     "post_sheets/v4/spreadsheets/{id}/values/{id}:append"),
    ("api_search", {"query": "send email"}, "search_api"),
    ("base64_encode", {"text": "x"}, "get_base64"),
])
def test_ab_action_keys(name, args, key):
    k, wargs = ab_action_key(name, args)
    assert k == key
    assert "url" not in wargs


def test_ab_args_parsed_and_reads_vs_writes():
    from swm2.wm.features import is_read_action
    k, a = ab_action_key("api_fetch", {"method": "PATCH", "url": "https://api.hubapi.com/crm/v3/objects/contacts/123",
                                       "body": "{\"properties\": {\"stage\": \"won\"}}", "params": "{}"})
    assert k == "patch_hubapi/crm/v3/objects/contacts/{id}" and a["body"]["properties"]["stage"] == "won"
    assert a["path"] == {"p0": "123"} and a["service"] == "hubapi" and a["method"] == "patch"
    assert not is_read_action(k) and is_read_action("get_gmail/x") and is_read_action("search_api")


def test_reservation_partition():
    reserved, dev = reservation()
    assert len(dev) == 431 + 13 and not (dev & reserved)
    some_reserved = sorted(reserved)[0]
    assert not is_dev(some_reserved)
    from swm2.envs.ab import ABDev
    with pytest.raises(ReservedTaskError):
        ABDev([some_reserved])


def test_lenient_rule_literals():
    from swm2.learner.tools import hypothesis_from_spec
    a = hypothesis_from_spec({"target": "status", "when": [["eq", "args.service", "hubapi"]], "then": "ok"})
    b = hypothesis_from_spec({"target": "status", "when": [["args.service", "eq", "hubapi"]], "then": {"status": "ok"}})
    c = hypothesis_from_spec({"target": "status", "when": [{"op": "eq", "feature": "args.service", "value": "hubapi"}],
                              "then": "ok"})
    assert a.lits == b.lits == c.lits and a.pred == b.pred == c.pred


def test_ab_is_read_by_http_method_and_wired_into_the_world_model(tmp_path):
    from swm2.core import SWMConfig, SWMv2
    from swm2.envs.ab import ABDev, ab_action_key, ab_is_read
    get = ab_action_key("api_fetch", {"method": "GET", "url": "https://app.asana.com/api/1.0/tasks/123"})[0]
    post = ab_action_key("api_fetch", {"method": "POST", "url": "https://app.asana.com/api/1.0/tasks"})[0]
    head = ab_action_key("api_fetch", {"method": "HEAD", "url": "https://api.hubapi.com/crm/v3/objects"})[0]
    assert ab_is_read(get) and ab_is_read(head) and not ab_is_read(post)
    assert ab_is_read("search_api") and ab_is_read("get_base64") and not ab_is_read("send_email")
    assert ABDev.is_read(get) and not ABDev.is_read(post)
    swm = SWMv2(tmp_path / "s", SWMConfig(l3_every=0), is_read=ab_is_read)
    assert swm.wm.is_read(head) and not swm.wm.is_read(post)  # default prefix rule would call HEAD a write
    swm.save()
    back = SWMv2.load(tmp_path / "s", is_read=ab_is_read)
    assert back.wm.is_read(head)
    assert SWMv2.close_all() >= 2
