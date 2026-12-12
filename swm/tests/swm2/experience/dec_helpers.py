"""Synthetic DECISION tasks in two trace formats (invented data; no benchmark task text):

* ``ab``  -- AutomationBench-shaped: ``api_search`` documentation lookups and ``api_fetch`` REST calls;
* ``slb`` -- ServeLearnBench-shaped: named tools with keyword arguments, ``read_docs``, a terminal ``finish``
  (``swm2.envs.slb`` key / read rules).

The task: look up a case, then take ONE of two writes. The right write depends on what the lookup shows (a
``level`` enum; a ``flagged`` boolean; an ``amount`` against a limit named in the request). The case id is given in
the request, so no value of the lookup flows into the write: the old dependency slice dropped the lookup.
"""
import json

from swm2.envs.ab import ab_action_key, ab_is_read
from swm2.envs.slb import slb_action_key, slb_is_read
from swm2.experience import build_raw

HOST = "https://api.fakedesk.com/v2"
CITY = "Tromso"          # an instance value that is enum-shaped and never named in a request
WRITES = {"ab": {"approve": "post_fakedesk/v2/approvals", "escalate": "post_fakedesk/v2/escalations"},
          "slb": {"approve": "approve_case", "escalate": "escalate_case"}}
LOOKUP = {"ab": "get_fakedesk/v2/cases/{id}", "slb": "get_case_details"}
SCOPE = {"ab": "desk/cases", "slb": "slb/banking"}


def cid(n):
    return f"CASE-{4100 + n}"


def instruction(n, limit=None):
    extra = f" Amounts above {limit} need a second reviewer." if limit is not None else ""
    return f"Please settle the open request on case {cid(n)} for the customer Ingrid Solberg.{extra} Reply when done."


def _record(n, level, flagged, amount, city):
    return {"case_id": cid(n), "level": level, "flagged": flagged, "amount": amount, "city": city,
            "customer": "Ingrid Solberg", "note": f"Customer wrote in about transfer {7000 + n} on a Tuesday."}


def steps(fmt, n, write, *, level="low", flagged=False, amount=120.0, docs=False, city=CITY, account=False):
    rec = _record(n, level, flagged, amount, city)
    out = []
    if fmt == "ab":
        if docs:
            out.append({"action": "api_search", "args": {"query": "case level"}, "ok": True, "observation": json.dumps(
                {"results": [{"id": "desk.cases.get", "returns": {"level": ["low", "high"], "flagged": "boolean"}}]})})
        out.append({"action": "api_fetch", "args": {"method": "GET", "url": f"{HOST}/cases/{cid(n)}"}, "ok": True,
                    "observation": json.dumps(rec)})
        route = {"approve": "approvals", "escalate": "escalations"}[write]
        out.append({"action": "api_fetch", "args": {"method": "POST", "url": f"{HOST}/{route}",
                                                    "body": json.dumps({"case_id": cid(n)})}, "ok": True,
                    "observation": json.dumps({"id": f"D-{9000 + n}", "ok": True})})
    else:
        if docs:
            out.append({"action": "read_docs", "args": {"topic": "cases"}, "ok": True,
                        "observation": "get_case_details returns case_id, level (low | high), flagged (boolean)."})
        out.append({"action": "get_case_details", "args": {"case_id": cid(n)}, "ok": True,
                    "observation": json.dumps(rec)})
        if account:   # a second lookup that only some runs make (another decision-context shape)
            out.append({"action": "get_account_details", "args": {"account_id": f"ACC-{5200 + n}"}, "ok": True,
                        "observation": json.dumps({"account_id": f"ACC-{5200 + n}", "frozen": False})})
        out.append({"action": f"{write}_case", "args": {"case_id": cid(n)}, "ok": True,
                    "observation": json.dumps({"case_id": cid(n), "decision": "recorded"})})
        out.append({"action": "finish", "args": {}, "ok": True, "observation": "The episode has ended."})
    return out


def episode(fmt, n, write, score=1.0, *, limit=None, **kw):
    keyer, is_read = (ab_action_key, ab_is_read) if fmt == "ab" else (slb_action_key, slb_is_read)
    trs = [{**c, "step": i, "source": "llm", "turn": i} for i, c in enumerate(steps(fmt, n, write, **kw))]
    return build_raw(episode_id=f"{fmt}:ep{n:04d}", env=fmt, ref=f"case-task-{n}", t=n, scope=SCOPE[fmt],
                     instruction=instruction(n, limit), transitions=trs,
                     feedback={"success": score >= 1.0, "score": score, "text": "checked"}, final="done",
                     stopped="final", keyer=keyer, is_read=is_read)


def lookup_obs(n, **kw):
    """The observation of the lookup for case ``n`` (what a running task would see)."""
    return json.dumps(_record(n, kw.get("level", "low"), kw.get("flagged", False), kw.get("amount", 120.0),
                              kw.get("city", CITY)))


INSTANCE_VALUES = ("CASE-", "Ingrid", "Solberg", CITY, "Tuesday", "7001", "7002", "D-90")
