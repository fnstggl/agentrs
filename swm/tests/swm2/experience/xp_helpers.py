"""Synthetic episodes and a bare pipeline harness (knowledge repository with the write policy enforced)."""
import json

from swm2.envs.ab import ab_action_key, ab_is_read
from swm2.experience import ExperiencePipeline, all_experiences, build_raw
from swm2.knowledge import Entry, Repository, Scope

ENV, SCOPE, HOST = "crm", "crm/deals", "https://api.fakecrm.com/v3"


def call(method, path, *, params=None, body=None, ok=True, obs=None):
    args = {"method": method, "url": f"{HOST}/{path}"}
    if params is not None:
        args["params"] = json.dumps(params)
    if body is not None:
        args["body"] = json.dumps(body)
    return {"action": "api_fetch", "args": args, "ok": ok, "observation": json.dumps(obs if obs is not None else {})}


def search(query):
    return {"action": "api_search", "args": {"query": query}, "ok": True,
            "observation": json.dumps({"results": [{"id": "crm.tasks.create", "method": "POST", "priority": "HIGH"}]})}


def raw(n, instruction, calls, score, *, t=None):
    ev = f"{ENV}:ep{n:04d}"
    trs = [{**c, "step": i, "source": "llm", "turn": i} for i, c in enumerate(calls)]
    return build_raw(episode_id=ev, env=ENV, ref=f"task-{n}", t=n if t is None else t, scope=SCOPE,
                     instruction=instruction, transitions=trs,
                     feedback={"success": score >= 1.0, "score": score, "text": "checked"}, final="done",
                     stopped="final", keyer=ab_action_key, is_read=ab_is_read)


PEOPLE = {
    "a": dict(name="Dana Whitfield", email="dana.whitfield@northwind.example", contact="C_90412", account="ACC_77812",
              owner="U_5521", due="2026-03-04", task="T_33001", company="Northwind"),
    "b": dict(name="Marek Oyelaran", email="m.oyelaran@bluefjord.example", contact="C_11877", account="ACC_20455",
              owner="U_7003", due="2026-04-19", task="T_33977", company="Bluefjord"),
    "c": dict(name="Priya Castellanos", email="priya.c@harborline.example", contact="C_45210", account="ACC_66120",
              owner="U_8108", due="2026-05-02", task="T_34555", company="Harborline"),
}


def instruction(p, what="Create a follow-up task"):
    return (f"{what} for the contact {p['name']} ({p['email']}) of {p['company']} on account {p['account']}, "
            f"due {p['due']}. Reply done when finished.")


def lookup(p):
    return call("GET", "contacts", params={"email": p["email"]},
                obs={"results": [{"id": p["contact"], "name": p["name"], "owner": p["owner"]}]})


def account(p):
    return call("GET", f"accounts/{p['account']}", obs={"id": p["account"], "tier": "gold", "owner": p["owner"]})


def task_ok(p):
    return call("POST", "tasks", body={"contact_id": p["contact"], "subject": f"Follow up with {p['name']}",
                                       "due": p["due"], "priority": "HIGH"}, obs={"id": p["task"], "status": "open"})


def task_bad(p):
    return call("POST", "tasks", body={"contact": p["contact"], "subject": f"Follow up with {p['name']}",
                                       "due": p["due"], "priority": "HIGH"}, ok=False,
                obs={"error": {"code": 422, "message": f"Unknown field 'contact' for contact {p['contact']}"}})


def note_ok(p):
    return call("POST", "notes", body={"contact_id": p["contact"], "text": f"Spoke with {p['name']} about renewal"},
                obs={"id": "N_" + p["task"][2:], "ok": True})


def ep_task(n, who, score=1.0, extra=()):
    """search, contact lookup, [exploration], create task"""
    p = PEOPLE[who]
    return raw(n, instruction(p), [search("crm tasks create"), lookup(p), account(p), *extra, task_ok(p)], score)


def ep_note(n, who, score=1.0):
    p = PEOPLE[who]
    return raw(n, instruction(p, "Log a note"), [lookup(p), note_ok(p)], score)


def ep_fix(n, who, score):
    """the task write fails once (wrong field) and succeeds with the corrected field"""
    p = PEOPLE[who]
    return raw(n, instruction(p), [lookup(p), task_bad(p), task_ok(p)], score)


class Harness:
    def __init__(self, root, **kw):
        self.root = root
        self.kw = kw
        kdir = root / "knowledge"
        self.repo = Repository.open(kdir) if (kdir / "repo.json").exists() else \
            Repository.init(kdir, config={"write_policy": "enforce"})
        self.xp = ExperiencePipeline(root, self.repo, known=lambda ev: True, **kw)

    def restart(self, **kw):
        return Harness(self.root, **{**self.kw, **kw})

    def l0(self, r):
        """what SWMv2's L0 writes for the episode: the evidence record the outcome gate reads the score from"""
        eid = f"e-{r['episode']}"
        if eid in self.repo:
            return
        with self.repo.transaction(f"L0 {r['episode']}", t=r["t"], author="learner/L0") as tx:
            tx.add(Entry(id=eid, kind="episode", status="confirmed", scope=Scope(paths=[r["scope"]]),
                         brief=f"Episode {r['episode']}", derived_from=[r["feedback"]["id"], r["episode_id"]],
                         payload_type="swm2.episode/1", payload={"evidence_id": r["episode_id"]},
                         meta={"score": r["feedback"]["score"], "t": r["t"]}))

    def run(self, r):
        self.l0(r)
        self.xp.record(r)
        return self.xp.drain()

    def exps(self, polarity=None):
        return [e for e in all_experiences(self.repo, None) if polarity in (None, e.payload["polarity"])]

    def jobs(self):
        return self.xp.files.jobs()
