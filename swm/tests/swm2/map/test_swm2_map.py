"""swm2.map (round 3, Team MAP): L0 map, error -> fix, dependency edges, card cap, store, L3 port, plugin, SWMv2
wiring, determinism, leakage guards. Fakes only ($0); the replay smoke reads existing dev episode files read-only."""
import ast
import base64
import json
from pathlib import Path

import pytest

from swm2.knowledge.schema import approx_tokens
from swm2.map import (MapBuilder, MapConsolidator, MapPlugin, MapStore, ScriptedMapSummarizer, arg_diff, id_shape,
                      map_card, map_size, mask_error, render_card, render_markdown, select_services,
                      update_from_traces, value_format, value_like_tokens)
from swm2.map.semantic import SEMANTIC_UPDATE_TEMPLATE, build_messages, check_summary
from swm2.map.traces import load_dev_traces, trace_from_episode_file
from swm2.skills.capture import Trace, TraceStep
from swm2.skills.llmlog import LLMCallLog

SRC = Path(__file__).resolve().parents[3] / "src" / "swm2" / "map"
TRACK = Path(__file__).resolve().parents[3]

CRM = "https://api.crmapp.example/v2"
CHAT = "https://api.chatapp.example/api"
SECRET_WORDS = "zebracorn quintessential lighthouse"   # instruction text that must never reach the map


# ------------------------------------------------------------------------------------------------ fake stream
def _f(method, url, params=None, body=None):
    a = {"method": method, "url": url}
    if params is not None:
        a["params"] = json.dumps(params)
    if body is not None:
        a["body"] = json.dumps(body)
    return "api_fetch", a


def _trace(tid, n, *, with_error=True, outcome=None):
    """A two-app episode: list contacts (CRM), read one, post its email to a chat channel. The first post omits a
    required field and fails (error -> fix on the same route); a wrong CRM object route fails and is followed by
    the right one (other-route fix)."""
    email = f"person{n}@acme{n}.example"
    cid = f"ct_{1000 + n}"
    chan = f"C0{n}ABCDEF"
    steps = []

    def add(action_args, ok, obs, source="llm"):
        action, args = action_args
        steps.append(TraceStep(len(steps), action, args, ok, obs if isinstance(obs, str) else json.dumps(obs), source,
                               len(steps)))

    add(("api_search", {"query": "crm contacts list"}), True, {"results": [{"id": "crm.contacts.list"}]})
    add(_f("GET", f"{CRM}/contacts", params={"limit": 10}), True,
        {"results": [{"id": cid, "email": email, "name": "P"}, {"id": "ct_9999", "email": "x@y.example", "name": "Q"}],
         "next_cursor": "abc", "total": 2})
    if with_error:
        add(_f("GET", f"{CRM}/objects/Leadz"), False, {"error": {"code": 404, "message": f"Object 'Leadz' {cid} not found"}})
        add(_f("GET", f"{CRM}/objects/Leads"), True, {"results": []})
    add(_f("GET", f"{CRM}/contacts/{cid}"), True, {"id": cid, "email": email, "owner_id": "u_77", "tags": ["a"]})
    add(_f("GET", f"{CHAT}/conversations.list"), True, {"ok": True, "channels": [{"id": chan, "name": "general"}]})
    if with_error:
        add(_f("POST", f"{CHAT}/chat.postMessage", body={"text": f"contact {email} {SECRET_WORDS}"}), False,
            {"ok": False, "error": "missing_channel"})
    add(_f("POST", f"{CHAT}/chat.postMessage", body={"channel": chan, "text": f"contact {email}", "mention": email}),
        True,
        {"ok": True, "ts": f"17000{n}.0001", "channel": chan})
    return Trace(tid, "fakeab", f"fake.task_{n}", f"Tell the team about the newest contact. {SECRET_WORDS}", steps,
                 outcome or {}, "test")


def _stream(k=3, **kw):
    return [_trace(f"fake/ep{n}", n, **kw) for n in range(1, k + 1)]


def _build(traces, scope="ab/sales"):
    b = MapBuilder("fakeab")
    for tr in traces:
        b.observe(tr, scope=scope)
    return b


@pytest.fixture(scope="module")
def built():
    return _build(_stream(3)).payloads()


# ------------------------------------------------------------------------------------------------ L0 map
def test_fake_stream_builds_expected_map(built):
    assert set(built) == {"crmapp", "chatapp"}
    crm = built["crmapp"]
    assert crm["schema"] == "swm2.map.service/1" and crm["n_episodes"] == 3 and crm["episodes"] == [
        "fake/ep1", "fake/ep2", "fake/ep3"]
    assert crm["scopes"] == {"ab/sales": 3} and crm["hosts"] == {"api.crmapp.example": 12}
    r = crm["routes"]["get_crmapp/v2/contacts"]
    assert (r["method"], r["read"], r["calls"], r["ok"], r["err"], r["episodes"]) == ("GET", True, 3, 3, 0, 3)
    assert r["args"]["params.limit"]["types"] == {"int": 3} and r["args"]["params.limit"]["n"] == 3
    assert r["response"]["keys"] == {"next_cursor": 3, "results": 3, "total": 3}
    assert set(r["response"]["items"]["results"]) == {"id", "email", "name"}
    assert r["response"]["ids"]["results[].id"] == {"ct_N": 3}
    assert set(r["response"]["paging"]) == {"next_cursor", "total"}
    one = crm["routes"]["get_crmapp/v2/contacts/{id}"]
    assert one["args"]["path.p0"]["fmt"] == {"id:ct_N": 3} and one["evidence"][:1] == ["trace:fake/ep1#4"]
    post = built["chatapp"]["routes"]["post_chatapp/api/chat.postMessage"]
    assert (post["calls"], post["ok"], post["err"]) == (6, 3, 3) and not post["read"]
    assert post["args"]["body.channel"]["n"] == 3 == post["ok"]          # required-looking: in every ok call
    assert list(post["errors"]) == ["missing_channel"] and post["errors"]["missing_channel"]["fixed"] == 3
    sz = map_size(built)
    assert sz["services"] == 2 and sz["routes"] == 6 and sz["error_fix"] == 2 and sz["edges"] >= 3


def test_error_fix_detected(built):
    fixes = list(built["chatapp"]["error_fix"].values())
    assert len(fixes) == 1
    f = fixes[0]
    assert f["kind"] == "same_route" and f["error"] == "missing_channel" and f["n"] == 3
    assert f["fix"]["added"] == ["body.channel", "body.mention"] and f["fix"]["changed"] == ["body.text"]
    assert f["evidence"][0] == "trace:fake/ep1#6"
    crm = list(built["crmapp"]["error_fix"].values())
    assert len(crm) == 1 and crm[0]["kind"] == "other_route" and crm[0]["then"] == "get_crmapp/v2/objects/Leads"
    assert crm[0]["error"] == "404 Object 'Leadz' <id> not found"     # the record id is masked
    assert arg_diff({"body": {"a": 1}}, {"body": {"a": 1}}) == {"added": [], "removed": [], "changed": [],
                                                                  "same_args": True}
    assert arg_diff({"body": {"a": 1}}, {"body": {"a": "1"}})["changed"] == ["body.a:int->str"]


def test_dependency_edges_found(built):
    chat = built["chatapp"]
    edges = {(e["from"], e["field"], e["to"], e["at"]): e for e in chat["edges"].values()}
    e = edges[("get_chatapp/api/conversations.list", "channels[].id", "post_chatapp/api/chat.postMessage",
               "body.channel")]
    assert e["kind"] == "read->write" and e["episodes"] == 3 and e["n"] == 3 and e["from_service"] == "chatapp"
    assert e["evidence"][0] == "trace:fake/ep1#5>7"
    crm_edges = {(e["from"], e["field"], e["to"], e["at"]) for e in built["crmapp"]["edges"].values()}
    assert ("get_crmapp/v2/contacts", "results[].id", "get_crmapp/v2/contacts/{id}", "path.p0") in crm_edges
    # the value used in the chat message (an email from the CRM list) is a cross-service read -> write edge; text the
    # agent composed around it ("contact <email>") has no single origin and gives no edge
    cross = [e for e in chat["edges"].values() if e["from_service"] == "crmapp"]
    assert cross and all(e["kind"] == "read->write" for e in cross)
    assert {(e["field"], e["at"]) for e in cross} == {("results[].email", "body.mention")}


def test_value_reduction_and_masking():
    assert id_shape("msg_fac_011") == "msg_a_N" and id_shape("59480b1e-44c5-43af-9a28-91d3c01f7fa4") == "uuid"
    assert id_shape("12345") == "digits(5)" and id_shape("a@b.example") == "email"
    raw = base64.urlsafe_b64encode(b"To: a@b.example\nSubject: Hi\n\nbody text").decode()
    assert value_format(raw) == "base64-mime" and value_format("2026-01-02") == "date"
    assert value_format("public_channel,private_channel") is None and value_format("C0123ABC") == "id:aNa"
    assert mask_error('{"error": "Spreadsheet with id \'ws_proposal_rules\' not found"}') == \
        "Spreadsheet with id '<value>' not found"
    assert mask_error('{"error": {"code": 400, "message": "Unable to parse range: Sheet1!A1:Z100"}}') == \
        "400 Unable to parse range: <id>"
    assert mask_error('{"error": "INVALID_TYPE: Unknown object type: EmailMessage"}') == \
        "INVALID_TYPE: Unknown object type: EmailMessage"
    assert "<email>" in mask_error('{"error": "no user bob@x.example"}')
    assert value_like_tokens("GET data/v61.0/query .records[].Id @path.p0 (10 ep)") == []
    assert set(value_like_tokens("msg_fac_011 a@b.example 48213 Sheet1!A1")) == {"msg_fac_011", "a@b.example",
                                                                                 "48213", "Sheet1!A1"}


# ------------------------------------------------------------------------------------------------ leakage
def test_map_carries_no_task_text_values_or_outcome(built):
    blob = json.dumps(built)
    md = "".join(render_markdown(p) for p in built.values())
    card, _ = render_card(list(built.values()), 2000)
    for text in (blob, md, card):
        assert "zebracorn" not in text and "lighthouse" not in text      # instruction text
        assert "acme1.example" not in text and "ct_1001" not in text and "C01ABCDEF" not in text   # values
        assert not value_like_tokens(text.replace("trace:fake/", "trace:"))
    # the outcome bit never changes the map
    a = _build(_stream(3, outcome={"success": True, "score": 1.0})).payloads()
    b = _build(_stream(3, outcome={"success": False, "score": 0.0})).payloads()
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True) == json.dumps(built, sort_keys=True)


def test_episode_file_trace_drops_feedback(tmp_path):
    ep = {"episode": "ep0001", "evidence_id": "automationbench:ep0001", "ref": "x.y", "scope": "ab/x",
          "instruction": "do it", "feedback": {"success": True, "score": 1.0, "text": "graded"},
          "transitions": [{"env": "automationbench", "step": 0, "action": "api_search", "args": {"query": "q"},
                           "ok": True, "observation": "{}", "source": "llm", "turn": 0}]}
    p = tmp_path / "ep0001.json"
    p.write_text(json.dumps(ep))
    tr, ref, scope = trace_from_episode_file(p, label="L")
    assert tr.outcome == {} and tr.trace_id == "L/automationbench:ep0001" and (ref, scope) == ("x.y", "ab/x")


def test_reserved_task_guard(tmp_path):
    from swm2.envs.ab import ReservedTaskError
    b = MapBuilder.for_ab()
    tr = _trace("t/1", 1)
    tr.instance_ref = "nodomain.not_a_dev_task_name"
    with pytest.raises(ReservedTaskError):
        b.observe(tr)
    assert not b.maps
    d = tmp_path / "run" / "episodes"
    d.mkdir(parents=True)
    (d / "ep0001.json").write_text(json.dumps({"ref": "nodomain.not_a_dev_task_name", "transitions": []}))
    traces, counts = load_dev_traces([("R", tmp_path / "run")])
    assert traces == [] and counts == {"files": 1, "loaded": 0, "refused_not_dev": 1}


def test_no_grader_or_hidden_state_in_package():
    banned = ("rubric", "partial_credit", "task_completed_correctly", "audit_snapshot", "audit_diff", ".evaluate(",
              "env.state(", "world.model_dump")
    for py in sorted(SRC.glob("*.py")):
        src = py.read_text()
        tree = ast.parse(src)
        mods = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)] + \
               [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        assert not any(m.startswith("automationbench") for m in mods), py.name
        code = "\n".join(line for line in src.splitlines() if not line.strip().startswith(("#", '"', "*")))
        for b in banned:
            assert b not in code, (py.name, b)


# ------------------------------------------------------------------------------------------------ card + plugin
def _big_payload(n_routes=40):
    b = MapBuilder("fakeab")
    for k in range(n_routes):
        steps = [TraceStep(0, *_f("GET", f"{CRM}/thing{chr(97 + k % 26)}{k}/items", params={f"field_{j}": j for j in
                                                                                          range(8)}), True,
                               json.dumps({f"key_{j}": j for j in range(12)}), "llm", 0)]
        b.observe(Trace(f"big/{k}", "fakeab", f"f.{k}", "x", steps, {}, "test"), scope="ab/big")
    return b.payloads()


@pytest.mark.parametrize("budget", [600, 250, 120, 60, 10])
def test_card_respects_token_cap(built, budget):
    big = _big_payload()
    for pays in ([*built.values()], [*big.values()], [*built.values(), *big.values()]):
        text, info = render_card(pays, budget)
        assert approx_tokens(text) <= budget
        if text:
            assert text.startswith("=== Map of the software") and info["services"]
    text, _ = render_card([*built.values()], 600)
    assert "[crmapp]" in text and "fix:" in text and "flow:" in text


def test_selection_by_scope_and_by_retrieval(built):
    chosen, info = select_services(built, instruction="post to the chat channel", scope="ab/sales")
    assert info["mode"] == "scope" and set(chosen) == set(built)
    assert chosen[0] != "crmapp"                                   # the instruction is about the chat service
    chosen, info = select_services(built, instruction="list crm contacts", scope="ab/marketing")
    assert info["mode"] == "retrieval" and chosen[0] == "crmapp"
    chosen, info = select_services(built, instruction="", scope="ab/unknown")
    assert chosen == [] and map_card(built, instruction="", scope="ab/unknown")[0] == ""


def test_plugin_brief_and_trace(built):
    from swm.agent import Task
    tr = {}
    p = MapPlugin(built, "ab/sales", budget_tokens=300, trace=tr)
    text = p.brief(Task(id="t", instruction="message the channel about a crm contact", domain="sales"))
    assert approx_tokens(text) <= 300 and tr["tokens"] <= 300 and tr["mode"] == "scope" and tr["services"]
    assert p.tools(None) == [] and p.after_action(None, None) is None


def test_plugin_off_by_default_and_switchable(tmp_path):
    from swm.agent import Task
    from swm2.core import SWMConfig, SWMv2
    from swm2.core.fakes import ScriptedL2, ScriptedToyExecutor
    from swm2.envs.toy import ToyShopDev
    cfg = SWMConfig()
    assert (cfg.map_plugin, cfg.map_learn, cfg.map_l3) == (False, False, False) and cfg.map_tokens == 600
    dev = ToyShopDev(n_tasks=2, seed=0)
    env, task = dev.make(dev.task_refs()[0], 0)
    off = SWMv2(tmp_path / "off", SWMConfig(), executor_llm=ScriptedToyExecutor(), learner_llm=ScriptedL2())
    assert off.map_store is None and not (tmp_path / "off" / "map").exists()
    assert not any(isinstance(p, MapPlugin) for p in off.plugins(task, dev=dev, env=env))
    on = SWMv2(tmp_path / "on", SWMConfig(map_plugin=True), executor_llm=ScriptedToyExecutor(),
               learner_llm=ScriptedL2())
    assert any(isinstance(p, MapPlugin) for p in on.plugins(task, dev=dev, env=env))
    off.close()
    on.close()
    del Task


# ------------------------------------------------------------------------------------------------ store
def test_store_roundtrip_versioned_and_scoped(tmp_path, built):
    st = MapStore.open(tmp_path / "map")
    c1 = st.write(built, message="L0 map test", t=3)
    assert c1 and st.payloads("fakeab") == json.loads(json.dumps(built))
    ents = st.entries("fakeab")
    assert {e.kind for e in ents} == {"mechanism"} and {e.owner for e in ents} == {"map"}
    e = st.view.peek("map-fakeab-crmapp")
    assert e.scope.paths == ["ab/sales"] and e.derived_from == ["fake/ep1", "fake/ep2", "fake/ep3"]
    assert (tmp_path / "map" / "entries" / "mechanism" / "map-fakeab-crmapp.md").exists()
    assert (tmp_path / "map" / "entries" / "mechanism" / "map-fakeab-crmapp.payload.json").exists()
    assert e.body.startswith("# crmapp (fakeab)") and len(e.brief) <= 300
    assert st.write(built, message="again", t=4) is None            # nothing changed: no commit
    j = st.repo.journal()[-1]
    assert j["author"] == "learner/L0-map" and j["git_author"].startswith("learner:L0-map")
    # incremental update through the store: a new episode adds evidence, the old commit stays readable
    rep = update_from_traces(st, "fakeab", [(_trace("fake/ep4", 4), "fake.task_4", "ab/sales")], message="ep4",
                             builder=MapBuilder("fakeab", maps=st.payloads("fakeab")))
    assert rep["commit"] and st.payloads("fakeab")["crmapp"]["n_episodes"] == 4
    assert MapStore(st.repo.view_at(c1)).payloads("fakeab")["crmapp"]["n_episodes"] == 3
    out = st.export_files(tmp_path / "export", "fakeab")
    assert "crmapp.json" in out and "crmapp.md" in out


def test_rebuild_is_deterministic(tmp_path):
    a = _build(_stream(4)).payloads()
    b = _build(_stream(4)).payloads()
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    c = _build(list(reversed(_stream(4)))).payloads()       # counts, evidence and shapes do not depend on order
    assert json.dumps(a, sort_keys=True) == json.dumps(c, sort_keys=True)
    s1, s2 = MapStore.open(tmp_path / "m1"), MapStore.open(tmp_path / "m2")
    s1.write(a, message="build", t=1)
    s2.write(c, message="build", t=1)
    assert s1.repo.content_digest() == s2.repo.content_digest()
    assert render_card(list(a.values()), 600) == render_card(list(c.values()), 600)
    bb = _build(_stream(4))
    assert bb.observe(_stream(4)[0]) == set() and bb.stats.skipped_duplicate == 1      # idempotent per trace


def test_bounded_maps_keep_most_frequent_keys_in_any_order():
    from swm2.map.l0 import _inc, bound_payload, top_keys
    # k19 is the most frequent key and the LARGEST name: the old smallest-keys bound dropped it
    keys = [f"k{i:02d}" for i in range(20)] + ["k19"] * 4 + ["k07"] * 2 + ["k12"] * 2
    out = []
    for order in (keys, list(reversed(keys)), sorted(keys, key=lambda k: (hash(k) % 7, k))):
        d = {}
        for k in order:
            _inc(d, k)
        out.append(top_keys(d, 4))
    assert out[0] == out[1] == out[2] == {"k00": 1, "k07": 3, "k12": 3, "k19": 5}    # ties: the smaller key
    assert top_keys({"b": {"n": 2}, "a": {"n": 2}, "c": {"n": 9}}, 2) == {"a": {"n": 2}, "c": {"n": 9}}
    assert top_keys({"p": {"x": 1, "y": 7}, "q": {"z": 3}}, 1) == {"p": {"x": 1, "y": 7}}  # a map of counts: its max
    # a payload is bounded on the way out; the builder keeps every count while folding
    many = {f"f{i:03d}": {"n": 1, "types": {"str": 1}, "fmt": {}} for i in range(80)}
    many["zz_hot"] = {"n": 50, "types": {"str": 50}, "fmt": {}}
    pay = {"hosts": {}, "error_fix": {}, "edges": {},
           "routes": {"r": {"args": many, "mime": {}, "errors": {}, "response": {
               "kinds": {}, "keys": {}, "items": {}, "ids": {}, "paging": {}}}}}
    b = bound_payload(pay)
    assert len(b["routes"]["r"]["args"]) == 60 and "zz_hot" in b["routes"]["r"]["args"]
    assert len(pay["routes"]["r"]["args"]) == 81                                    # input unchanged


def test_other_route_fix_needs_same_api_or_named_followup():
    from swm2.map.l0 import api_of, names_followup
    drive, cal = "get_googleapis/drive/v3/files", "get_googleapis/calendar/v3/calendars/{id}/events"
    assert api_of(drive, "googleapis") != api_of(cal, "googleapis")
    assert api_of("get_crmapp/v2/objects/Leadz", "crmapp") == api_of("get_crmapp/v2/contacts", "crmapp")
    assert names_followup("Unknown object; use events", cal, {}) and not names_followup("401 not connected", cal, {})
    assert names_followup("missing field orderBy", drive, {"params": {"orderBy": "x"}})
    assert not names_followup("401 No gmail account is connected", "get_salesforce/services/data/v61.0/sobjects/"
                              "Account/{id}", {})                                  # case-sensitive: prose is not a name

    def tr(err_text):
        GA = "https://www.googleapis.com"
        steps = [TraceStep(0, "api_fetch", {"method": "GET", "url": f"{GA}/drive/v3/files"}, False,
                           json.dumps({"error": {"code": 401, "message": err_text}}), "llm", 0),
                 TraceStep(1, "api_fetch", {"method": "GET", "url": f"{GA}/calendar/v3/calendars/primary/events"},
                           True, json.dumps({"items": []}), "llm", 1)]
        return Trace(f"g/{len(err_text)}", "fakeab", "fake.task_g", "x", steps, {}, "test")

    b = MapBuilder("fakeab")
    b.observe(tr("No drive account is connected to this workspace"))      # the agent moved on to another app
    assert b.payloads()["googleapis"]["error_fix"] == {}
    b.observe(tr("Drive is read-only here, list calendar events instead"))  # the error names the follow-up
    fx = list(b.payloads()["googleapis"]["error_fix"].values())
    assert len(fx) == 1 and fx[0]["kind"] == "other_route" and fx[0]["then"] == "get_googleapis/calendar/v3/calendars/primary/events"


def test_unknown_hosts_are_refused_and_counted():
    from swm2.map.l0 import AB_SERVICES
    assert {"gmail", "salesforce", "slack", "sheets", "googleapis", "zendesk"} <= AB_SERVICES
    assert "example" not in AB_SERVICES and "crmapp" not in AB_SERVICES
    b = MapBuilder("fakeab", known_services={"chatapp"})
    for t in _stream(2):
        b.observe(t, scope="ab/sales")
    pays = b.payloads()
    assert set(pays) == {"chatapp"} and b.stats.refused_hosts == {"crmapp": 2 * 4}
    # a refused host is never the source of an edge either
    assert not [e for e in pays["chatapp"]["edges"].values() if e["from_service"] == "crmapp"]


# ------------------------------------------------------------------------------------------------ L3 (SkillWeaver port)
def test_semantic_update_port_and_logging(tmp_path, built):
    assert "Make sure to not leave out things that previously existed in the knowledge base" in \
        SEMANTIC_UPDATE_TEMPLATE and "Do not include any Python code in your knowledge base!" in \
        SEMANTIC_UPDATE_TEMPLATE
    msgs = build_messages(built["crmapp"])
    assert "zebracorn" not in msgs[1]["content"] and "<observations>" in msgs[1]["content"]
    st = MapStore.open(tmp_path / "map")
    st.write(built, message="L0", t=1)
    log = LLMCallLog(tmp_path / "calls.jsonl")
    fake = ScriptedMapSummarizer()
    rep = MapConsolidator(fake, log).run(st, env="fakeab", t=2)
    assert rep["commit"] and {v["status"] for v in rep["services"].values()} == {"updated"} and rep["cost_usd"] == 0
    p = st.payloads("fakeab")["crmapp"]
    assert p["l3"]["origin"] == "fake" and p["l3"]["call_ids"] and "Pitfall" in p["l3"]["text"]
    assert set(log.chain().values()) == {"ok"} and log.get(p["l3"]["call_ids"][0])["purpose"] == "map_semantic_update"
    assert st.repo.journal()[-1]["author"] == "consolidation:L3-map"
    assert "Summary (L3)" in st.view.peek("map-fakeab-crmapp").body
    # unchanged L0: no new call; the previous summary is passed back in (whole-document update)
    rep2 = MapConsolidator(fake, log).run(st, env="fakeab", t=3)
    assert rep2["calls"] == 0 and rep2["commit"] is None
    msgs = build_messages(st.payloads("fakeab")["crmapp"])
    assert p["l3"]["text"].splitlines()[1] in msgs[1]["content"]
    # a summary carrying a value is refused and the old one kept
    rep3 = MapConsolidator(ScriptedMapSummarizer(leak="owner is person1@acme1.example"), log).run(
        st, env="fakeab", t=4, force=True)
    assert {v["status"] for v in rep3["services"].values()} == {"refused"} and rep3["commit"] is None
    assert st.payloads("fakeab")["crmapp"]["l3"]["text"] == p["l3"]["text"]
    assert check_summary("def f():\n  pass", max_tokens=100) and check_summary("x " * 500, max_tokens=50)
    card, _ = render_card([st.payloads("fakeab")["crmapp"]], 600)
    assert "notes:" in card


def test_live_model_refused_without_allow_live(tmp_path):
    from swm.llm import LLMClient
    live = object.__new__(LLMClient)          # never called: only its type matters to the $0 guard
    with pytest.raises(PermissionError):
        MapConsolidator(live, LLMCallLog(tmp_path / "c.jsonl"))


# ------------------------------------------------------------------------------------------------ SWMv2 wiring
def test_swmv2_learns_serves_checkpoints_map(tmp_path):
    from swm2.core import SWMConfig, SWMv2
    from swm2.core.fakes import ScriptedL1, ScriptedL2, ScriptedToyExecutor
    from swm2.envs.toy import ToyShopDev
    dev = ToyShopDev(n_tasks=4, seed=0)
    root = tmp_path / "sys"

    class Learner(ScriptedL2):                    # the L2 fake, plus the map summariser for the map L3 prompt
        def chat(self, messages, **kw):
            if kw.get("purpose") == "map_semantic_update":
                return ScriptedMapSummarizer().chat(messages, **kw)
            return super().chat(messages, **kw)

    cfg = SWMConfig(engine="E4", l3_every=3, map_learn=True, map_plugin=True, map_l3=True, map_tokens=300)
    swm = SWMv2(root, cfg, executor_llm=ScriptedToyExecutor(), learner_llm=Learner(), l1_llm=ScriptedL1())
    recs = swm.run_stream(dev, dev.task_refs()[:4], stream="s")
    assert all(r["map_l0"]["commit"] for r in recs)
    pays = swm.map_store.payloads("toyshop")
    assert pays and sum(p["n_episodes"] for p in pays.values()) >= 4
    tr = json.loads((root / "episodes" / "ep0004.json").read_text())
    assert tr["map"]["tokens"] <= 300 and tr["map"]["services"] and tr["map_l0"]["services"]
    kinds = [j["kind"] for j in swm.journal()]
    assert kinds.count("map_l0") == 4 and kinds.count("map_l3") == 1
    l3 = json.loads(Path(recs[2]["l3"]["path"]).read_text())
    assert l3["map_l3"]["calls"] >= 1 and (root / "map_llm_calls.jsonl").exists()
    # the knowledge repository holds no map entry: the map is its own repository
    assert not [i for i in swm.repo.view.ids() if i.startswith("map-")]
    head = swm.map_store.head
    swm.save()
    # a commit after the checkpoint is discarded on resume, like the knowledge repository's
    swm.map_store.write({k: {**v, "n_calls": 0} for k, v in pays.items()}, message="after checkpoint")
    assert swm.map_store.head != head
    swm.close()
    back = SWMv2.load(root, executor_llm=ScriptedToyExecutor(), learner_llm=Learner())
    assert back.map_store.head == head and back.config.map_plugin
    back.close()


# ------------------------------------------------------------------------------------------------ replay smoke
A_LIVE = TRACK / "results" / "p2_dev" / "acceptance" / "A" / "ab_live" / "system"


@pytest.mark.skipif(not (A_LIVE / "episodes").is_dir(), reason="live A episodes not on disk")
def test_replay_live_dev_traces_smoke():
    traces, counts = load_dev_traces([("A", A_LIVE)])
    assert counts["refused_not_dev"] == 0 and counts["loaded"] >= 5
    b = MapBuilder.for_ab()
    for tr, ref, scope in traces[:8]:
        b.observe(tr, scope=scope, ref=ref)
    pays = b.payloads()
    assert "gmail" in pays or "salesforce" in pays
    shingles = set()
    for tr, _, _ in traces[:8]:
        w = tr.instruction.lower().split()
        shingles |= {" ".join(w[i:i + 5]) for i in range(len(w) - 4)}
    text, _ = map_card(pays, instruction=traces[0][0].instruction, scope="ab/sales")
    md = "\n".join(render_markdown(p) for p in pays.values()).lower()
    assert approx_tokens(text) <= 600 and not [s for s in shingles if s in md or s in text.lower()]
