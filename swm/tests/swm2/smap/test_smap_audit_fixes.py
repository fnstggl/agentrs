"""Regression tests for the round-1 audit of the structural map (results/swm3/audit/part_smap.json): one group per
finding, plus the audit's surviving mutants (M02 M04 M05 M07 M09 M15 M16 M17 M18 M20 M24 M28 M37 M39). No LLM."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from smap_toys import TrackrAPI, api_training, gui_training, run_script
from swm2.smap import AutoAdapter, MapQuery, Session, SMap, SMapStore, confidence, replay
from swm2.smap.adapters import route_of, screen_signature, unwrap
from swm2.smap.agent import navigate
from swm2.smap.build import build
from swm2.smap.check import check
from swm2.smap.model import Learner, explain_split
from swm2.smap.query import DOC_P

SRC = str(Path(__file__).resolve().parents[3] / "src")
HERE = str(Path(__file__).resolve().parent)
H = "https://api.depot.test"
CLOSE = "post_trackr/v1/tasks/{id}/close"
PATCH = "patch_trackr/v1/tasks/{id}"
GOAL = "set:trackr:tasks.status=done"


def api(method, path, obs, ok=True, host=H, **kw):
    a = {"method": method, "url": host + path}
    for k in ("params", "body"):
        if k in kw:
            a[k] = json.dumps(kw[k])
    return ("api_fetch", a, ok, json.dumps(obs))


def docs(*rows, host=H):
    return ("api_search", {"query": "x"}, True, json.dumps({"results": [
        {"method": m, "url": host + u, "description": d, "parameters": {}} for m, u, d in rows]}))


def err(code, msg):
    return {"error": {"code": code, "message": msg}}


def fresh(*steps, ep="e"):
    m = SMap()
    replay(m, ep, list(steps))
    return m


def executed(m):
    return sorted(o for o, x in m["operations"].items() if x["ev"]["n_for"] + x["ev"]["n_against"])


def api_map(**kw):
    m = SMap()
    for ep, steps in api_training(0, **kw):
        replay(m, ep, steps)
        m["episodes"].append(ep)
    return m


def cli(*args):
    return subprocess.run([sys.executable, "-m", *args], capture_output=True, text=True,
                          env={"PYTHONPATH": SRC, "PATH": "/usr/bin:/bin"})


# ================================================================================================ 3. path segments
def test_collection_names_with_underscore_or_digit_are_literals_ids_need_evidence():
    m = fresh(api("GET", "/work_orders", {"work_orders": [{"id": "wo_1"}]}),
              api("GET", "/price_lists", {"price_lists": [{"id": "pl_1"}]}),
              api("GET", "/oauth2/tokens", {"tokens": [{"id": "t_1"}]}),
              api("GET", "/work_orders/wo_1", {"id": "wo_1", "state": "open"}),          # seen before + id format
              api("GET", "/deals", {"deals": [{"id": "opp_acme"}, {"id": "opp_globex"}]}),
              api("GET", "/deals/opp_acme", {"id": "opp_acme"}),                         # seen in a prior observation
              api("GET", "/deals/opp_initech", {"id": "opp_initech"}),                   # id prefix seen as a value
              api("GET", "/deals/opp_acme/line_items", {"line_items": []}))
    assert executed(m) == ["get_depot/deals", "get_depot/deals/{id}", "get_depot/deals/{id}/line_items",
                           "get_depot/oauth2/tokens", "get_depot/price_lists", "get_depot/work_orders",
                           "get_depot/work_orders/{id}"]
    assert {"depot:work_orders", "depot:price_lists", "depot:deals", "depot:tokens"} <= set(m["entities"])
    # WITHOUT a map (no routing at all) the stateless pre-map convention is unchanged (format-based; not a map id)
    assert route_of(H + "/deals/opp_acme")[0] == "depot/deals/opp_acme"
    assert route_of(H + "/deals/dl_77/notes") == ("depot/deals/{id}/notes", ["dl_77"])
    assert route_of(H + "/v2/meetings/1/registrants")[0] == "depot/v2/meetings/{id}/registrants"   # not a version
    # with a map and no evidence, FORMAT ALONE NEVER makes a segment an id (audit round 2, SM2-R1): a number-bearing
    # token and a bare number stay literal and the operation is provisional
    assert route_of(H + "/deals/dl_77/notes", SMap().routing) == ("depot/deals/dl_77/notes", [])
    assert route_of(H + "/v2/meetings/1/registrants", SMap().routing)[0] == "depot/v2/meetings/1/registrants"
    assert route_of(H + "/v61.0/sobjects/Lead")[0] == "depot/v61.0/sobjects/Lead"
    assert route_of(H + "/deals/opp_acme", m.routing)[0] == "depot/deals/{id}"                     # the map's knowledge


def test_documented_templates_take_precedence_and_documented_literals_are_never_ids():
    d = docs(("GET", "/scheduled_events", "List events."), ("GET", "/scheduled_events/{uuid}", "One event."),
             ("GET", "/scheduled_events/{uuid}/invitees", "Invitees."), ("GET", "/event_types", "Types."),
             ("POST", "/users/{userId}/messages/send", "Send."), ("GET", "/users/{userId}/messages/{id}", "Read."),
             ("PATCH", "/sobjects/Lead/{id}", "Update a lead."), ("GET", "/sobjects/{sObjectType}/{id}", "Read any."),
             ("POST", "/sheets/{sheetId}/values/{range}:append", "Append."))
    m = fresh(d,
              api("GET", "/scheduled_events", {"collection": []}), api("GET", "/event_types", {"collection": []}),
              api("GET", "/scheduled_events/evt_maria_locked", {"resource": {"uri": "u/evt_maria_locked"}}),
              api("GET", "/scheduled_events/evt_maria_locked/invitees", {"collection": []}),
              api("POST", "/users/me/messages/send", {"id": "m_1"}, body={"raw": "x"}),
              api("GET", "/users/me/messages/draftlike", {"id": "draftlike"}),
              api("GET", "/sobjects/User/sf_sarah", {"Id": "sf_sarah"}),
              api("GET", "/sobjects/Lead/lead_new", {"Id": "lead_new"}),
              api("POST", "/sheets/tab_one/values/Sheet1!A1:B2:append", {"updates": {"n": 1}}, body={"values": []}))
    assert executed(m) == [
        "get_depot/event_types", "get_depot/scheduled_events", "get_depot/scheduled_events/{id}",
        "get_depot/scheduled_events/{id}/invitees", "get_depot/sobjects/Lead/{id}", "get_depot/sobjects/User/{id}",
        "get_depot/users/{id}/messages/{id}", "post_depot/sheets/{id}/values/{id}:append",
        "post_depot/users/{id}/messages/send"]
    assert "get_depot/scheduled_events/{id}" in m["operations"] and m["operations"]["get_depot/event_types"]["n_doc"] == 1
    call = m["operations"]["post_depot/sheets/{id}/values/{id}:append"]["call"]
    assert call["url"] == H + "/sheets/{p0}/values/{p1}:append"                       # re-issuable template


def test_templates_migrate_on_rebuild_and_hosts_are_aliased_to_the_service(tmp_path):
    G = "https://mailer.googleapis.com"
    ep1 = [api("GET", "/deals/opp_acme", {"id": "opp_acme"}),                          # before any evidence
           api("GET", "/v1/items", err(404, "Unknown API URL"), ok=False, host="https://depot.example.com")]
    ep2 = [docs(("GET", "/mailer/v1/users/{userId}/messages", "List mail."), host=G),
           api("GET", "/mailer/v1/users/me/messages", {"messages": [{"id": "m_1"}]}, host=G),
           api("GET", "/mailer/v1/users/me/messages", {"messages": [{"id": "m_2"}]}, host="https://www.googleapis.com"),
           api("GET", "/deals", {"deals": [{"id": "opp_acme"}, {"id": "opp_globex"}]}),
           api("GET", "/deals/opp_globex", {"id": "opp_globex"})]
    online = SMap()
    for i, ep in enumerate((ep1, ep2)):
        replay(online, f"e{i}", ep)
    # online (audit round 2): the first call is PROVISIONAL (no evidence that opp_acme is an id); its own answer
    # returns that value as the record's id, so the provisional operation is re-keyed into the template at once
    assert "get_depot/deals/opp_acme" not in online["operations"]
    assert online["operations"]["get_depot/deals/{id}"]["ev"]["n_for"] == 2
    assert online.d["rekeyed"][0]["from"] == "get_depot/deals/opp_acme" and online.d["rekeyed"][0]["basis"] == ["seen"]
    root = tmp_path / "sys"
    (root / "episodes").mkdir(parents=True)
    for i, ep in enumerate((ep1, ep2)):
        (root / "episodes" / f"e{i}.json").write_text(json.dumps({"episode": f"e{i}", "transitions": [
            {"action": a, "args": g, "ok": ok, "observation": obs} for a, g, ok, obs in ep]}))
    build(root, tmp_path / "out")
    m = SMapStore(tmp_path / "out").load()
    assert "get_depot/deals/opp_acme" not in m["operations"]             # migrated: one operation for both episodes
    assert m["operations"]["get_depot/deals/{id}"]["ev"]["n_for"] == 2
    assert sorted(m["apps"]) == ["depot", "mailer"]                      # no 'example', no 'googleapis' app
    assert m["operations"]["get_mailer/mailer/v1/users/{id}/messages"]["ev"]["n_for"] == 2
    assert m["operations"]["get_depot/v1/items"]["ev"]["n_against"] == 1
    assert check(m, tmp_path / "out", root / "episodes")["ok"] is False  # (too small to be a map; it must not crash)


# ================================================================================================ 4-6. entities
def test_envelopes_are_unwrapped_by_shape_not_by_a_list_of_names():
    assert unwrap({"ok": True, "zork": {"id": "z_1", "n": 1}})[:2] == ([{"id": "z_1", "n": 1}], "zork")
    assert unwrap({"payload": {"things": [{"id": "a"}, {"id": "b"}]}}) == ([{"id": "a"}, {"id": "b"}], "payload.things[]", "things")
    assert unwrap({"ok": True, "messages": {"total": 2, "matches": [{"ts": "1"}]}})[1] == "messages.matches[]"
    assert unwrap({"resource": {"booking_url": "u", "owner": "o"}})[0] == [{"booking_url": "u", "owner": "o"}]
    assert unwrap({"id": "t_1", "snippet": "s", "messages": [{"id": "m_1"}]})[0][0]["id"] == "t_1"   # own id: the record
    assert unwrap({"request_id": "r_1", "items": [{"id": "i_1"}]})[0] == [{"id": "i_1"}]            # not its own id
    assert unwrap({"envelopes": [], "resultSetSize": "0"})[0] == [] and unwrap({})[0] == []
    assert unwrap({"registrants": [], "participants": [{"id": "p_1"}]}, "registrants")[2] == "participants"
    m = fresh(api("POST", "/channels.create", {"ok": True, "channel": {"id": "C_123", "name": "x"}}, body={"name": "x"}),
              api("GET", "/channels.list", {"ok": True, "channels": [{"id": "C_123"}, {"id": "C_124"}]}),
              api("GET", "/meetings/mt_1/registrants", {"registrants": [], "participants": [{"user": "u_1"}]}))
    o = m["operations"]["post_depot/channels.create"]
    assert o["creates"] == {"depot:channels": 1} and o["yields"] == {"depot:channels.id": 1}   # one type for both
    assert m["entities"]["depot:channels"]["id_field"] == "id" and "depot:participants" in m["entities"]
    assert "depot:registrants" not in m["entities"]


def test_id_field_case_child_vs_parent_and_foreign_keys():
    m = fresh(api("GET", "/sobjects/Lead/L_001", {"Id": "L_001", "Status": "Open"}),
              api("POST", "/sobjects/Lead", {"id": "L_002", "success": True}, body={"Company": "x"}),
              api("PATCH", "/sobjects/Lead/L_002", {}, body={"Status": "Closed"}),
              api("POST", "/owners/own_77/widgets", {"id": "wdg_1", "owner_id": "own_77"}, body={"name": "x"}),
              api("GET", "/tasks/tk_1", {"id": "tk_1", "status": "open"}),
              api("POST", "/tasks/tk_1/close", {"id": "tk_1", "status": "done"}),
              api("POST", "/meetings/mt_9/registrants", {"registrant_id": "rg_1", "id": "mt_9"}, body={"email": "e"}),
              api("POST", "/chat.post", {"ok": True, "message": {"bot_id": "B_1", "text": "hi"}}, body={"text": "hi"}),
              api("GET", "/chat.history", {"ok": True, "messages": [{"bot_id": "B_1", "text": "a"},
                                                                    {"bot_id": "B_1", "text": "b"}]}))
    ops, ents = m["operations"], m["entities"]
    assert ops["post_depot/sobjects/Lead"]["creates"] == {"depot:Lead": 1}
    assert ops["post_depot/sobjects/Lead"]["yields"] == {"depot:Lead.Id": 1}                 # one fact for Id / id
    assert "depot:Lead.Id" in ops["patch_depot/sobjects/Lead/{id}"]["params"]["path.p0"]["sources"]   # value flow
    w = ops["post_depot/owners/{id}/widgets"]
    assert w["creates"] == {"depot:widgets": 1} and "depot:owners" not in ents
    assert ops["post_depot/tasks/{id}/close"]["creates"] == {}                               # the item itself
    assert m["transitions"]["depot/tasks/{id}/close|post_depot/tasks/{id}/close|path.p0"]["side_effects"] == {
        "depot:tasks.status: open->done": 1}
    r = ops["post_depot/meetings/{id}/registrants"]
    assert r["creates"] == {"depot:registrants": 1} and ents["depot:registrants"]["id_field"] == "registrant_id"
    assert not any("same_id" in x["basis"] for x in m["relations"].values())
    assert ents["depot:messages"]["id_field"] is None                                        # bot_id repeats: a foreign key


# ================================================================================================ polymorphic endpoints
def poly_steps():
    q = lambda obj, recs: api("GET", "/query", {"records": recs, "done": True},  # noqa: E731
                              params={"q": f"SELECT Id, Name FROM {obj} WHERE Name != null"})
    return [docs(("GET", "/query", "Run a query."), ("PATCH", "/sobjects/Lead/{id}", "Update a lead."),
                 ("PATCH", "/sobjects/Account/{id}", "Update an account.")),
            q("Account", [{"Id": "001AAA000000001", "Name": "Acme"}, {"Id": "001AAA000000002", "Name": "Globex"}]),
            q("Lead", [{"Id": "00QAAA000000001", "Name": "Ann", "AccountId": "001AAA000000001"}]),
            q("Lead", [{"Id": "00QAAA000000002", "Name": "Bob", "AccountId": "001AAA000000002"}]),
            api("PATCH", "/sobjects/Lead/00QAAA000000001", {}, body={"Status": "Working"}),
            api("PATCH", "/sobjects/Lead/00QAAA000000002", {}, body={"Status": "Working"}),
            api("PATCH", "/sobjects/Account/001AAA000000001", {}, body={"Tier": "Gold"})]


def test_polymorphic_query_endpoint_types_records_by_their_own_evidence():
    m = fresh(*poly_steps())
    ents, qop = m["entities"], m["operations"]["get_depot/query"]
    assert ents["depot:query"]["poly"] and set(ents["depot:query"]["members"]) == {"depot:Account", "depot:Lead"}
    assert {"Id", "Name", "AccountId"} <= set(ents["depot:Lead"]["fields"]) and "AccountId" not in ents["depot:Account"]["fields"]
    assert qop["yields"] == {"depot:Account.Id": 1, "depot:Lead.Id": 2, "depot:query.Id": 3}
    assert qop["yields_when"]["depot:Lead.Id"]["basis"] == "query:query.q"
    rel = m["relations"]["depot:Lead.AccountId->depot:Account"]                      # attached to the real entity
    assert rel["basis"]["value_match"] == 2 and rel["via_poly"] == 2 and m.relation_status(rel) == "observed"
    assert not any(r["src"] == "depot:query" or r["dst"] == "depot:query" for r in m["relations"].values())
    assert m.counts()["relations_polymorphic"] == 1
    q = MapQuery(m)
    r = q.how_to_reach("patch_depot/sobjects/Lead/{id}")
    assert [s["op"] for s in r["steps"]] == ["get_depot/query", "patch_depot/sobjects/Lead/{id}"]
    assert r["steps"][0]["entity_constraint"] == {"depot:Lead": "query.q must name Lead"}
    assert "depot:Lead.Id" in r["steps"][1]["params"]["path.p0"]
    # an Account id is not a Lead id: holding one does not shorten the route; the union fact follows from a member
    held = q.how_to_reach("patch_depot/sobjects/Lead/{id}", have=["depot:Account.Id"])
    assert [s["op"] for s in held["steps"]] == ["get_depot/query", "patch_depot/sobjects/Lead/{id}"]
    assert q.how_to_reach("have:depot:query.Id", have=["depot:Lead.Id"])["steps"] == []
    # other evidence kinds: a discriminator field, then the id prefix / field set for an untyped answer
    m2 = fresh(*poly_steps(),
               api("GET", "/search", {"hits": [{"attributes": {"type": "Lead"}, "Id": "00QAAA000000003", "Name": "Cy"}]},
                   params={"term": "cy"}),
               api("GET", "/query", {"records": [{"Id": "00QAAA000000009", "Name": "Di"}]}, params={"q": "recent"}),
               api("GET", "/query", {"records": [{"Id": "701AAA000000001", "Name": "Spring"}]},
                   params={"q": "SELECT Id FROM Campaign"}))                         # an object no route / doc names
    assert m2["operations"]["get_depot/search"]["typed"] == {"discriminator": 1}
    assert m2["operations"]["get_depot/query"]["typed"] == {"query": 5, "id_prefix": 1}
    assert m2["entities"]["depot:Campaign"]["id_field"] == "Id" and "depot:Campaign" in m2["entities"]["depot:query"]["members"]
    assert "depot:search" in m2["entities"] and m2["entities"]["depot:search"]["poly"]
    # free text that merely contains "from <word>" does not invent a type
    m3 = fresh(api("GET", "/notes", {"notes": [{"id": "n_1"}]}, params={"q": "notes from john about pricing"}))
    assert sorted(m3["entities"]) == ["depot:notes"]


def test_relations_by_name_or_id_format_only_are_hypotheses_never_planner_facts():
    m = fresh(api("GET", "/users", {"users": [{"id": "usr_1"}, {"id": "usr_2"}]}),
              api("GET", "/teams", {"teams": [{"id": "tm_1", "user_id": "usr_9", "lead": "usr_8"}]}))
    r = m["relations"]["depot:teams.user_id->depot:users"]
    assert set(r["basis"]) == {"name"} and r["ev"]["n_for"] == 0 and m.relation_status(r) == "hypothesis"
    lead = m["relations"]["depot:teams.lead->depot:users"]
    assert set(lead["basis"]) == {"id_format"} and m.relation_status(lead) == "hypothesis"
    q = MapQuery(m)
    assert "hypothesis" in q.describe("depot:teams")["entity"]["relations"][0]
    assert not [e for e in q.edges() if e["op"] is None]                             # no id-equivalence edge
    r["basis"]["same_id"] = 1                                                        # even if labelled same_id:
    assert not [e for e in q.edges() if e["op"] is None]                             # no observation, no edge
    assert q.how_to_reach("have:depot:users.id", have=["depot:teams.user_id"])["steps"][0]["op"] == "get_depot/users"


# ================================================================================================ 7-9, 11. planner
def test_unknown_named_target_is_unknown_and_free_text_stays_inside_the_named_service():
    S, G = "https://chatter.test", "https://mailbox.test"
    m = fresh(docs(("POST", "/api/chat.delete", "Deletes a message."), ("POST", "/api/chat.postMessage", "Sends a message."),
                   host=S),
              docs(("DELETE", "/v1/messages/{id}", "Deletes a message."), ("POST", "/v1/messages/send", "Send an email."),
                   host=G),
              api("POST", "/api/chat.postMessage", {"ok": True, "message": {"ts": "1.1"}}, host=S, body={"text": "x"}),
              api("GET", "/api/users.lookupByEmail", {"ok": True, "user": {"id": "U_1"}}, host=S, params={"email": "e"}),
              api("GET", "/v1/messages", {"messages": [{"id": "m_1"}]}, host=G),
              api("DELETE", "/v1/messages/m_1", {}, host=G),
              api("POST", "/v1/messages/send", {"id": "m_2"}, host=G, body={"raw": "x"}))
    q = MapQuery(m)
    assert q.how_to_reach("delete a chatter message")["goal"] == "done:post_chatter/api/chat.delete"
    assert q.how_to_reach("delete a mailbox message")["goal"] == "done:delete_mailbox/v1/messages/{id}"
    assert q.how_to_reach("send an email")["goal"] == "done:post_mailbox/v1/messages/send"
    assert q.which_operation("delete a chatter message")["candidates"][0]["op"] == "post_chatter/api/chat.delete"
    assert all(c["op"].split("_", 1)[1].startswith("chatter/") for c in q.which_operation("chatter message")["candidates"])
    u = q.how_to_reach("archive a chatter invoice")                                  # the service has no such thing
    assert u["status"] == "unknown" and "chatter" in u["reason"]
    for target in ("chatter/api/teleport", "post_chatter/api/chat.teleport", "mailbox:invoices", "press:teleport",
                   "chatter/api/chat.delete~x"):
        r = q.how_to_reach(target)
        assert r["status"] == "unknown" and "steps" not in r and "not a resource" in r["reason"], target
    # ties between equally named operations are broken by evidence
    m2 = fresh(api("GET", "/a/reports", {"reports": [{"id": "r_1"}]}), api("GET", "/b/reports", {"reports": [{"id": "r_1"}]}),
               api("GET", "/b/reports", {"reports": [{"id": "r_2"}]}), api("GET", "/b/reports", {"reports": [{"id": "r_3"}]}))
    ranked = MapQuery(m2).rank_operations("reports")
    assert [op for _, op in ranked][0] == "get_depot/b/reports"


def test_known_failing_state_is_routed_around_and_flags_apply_only_where_observed():
    g = SMap()
    for ep, steps in gui_training(0):
        replay(g, ep, steps, AutoAdapter(app="gui"))
    q = MapQuery(g, AutoAdapter(app="gui"))
    order = next(k for k in g["resources"] if k.startswith("gui/order-{id}~"))
    refund = f"click:refund@{order}"
    ok = q.how_to_reach(refund, at=order, flags={"status": "shipped"})
    assert [s["op"] for s in ok["steps"]] == [refund] and ok["steps"][0]["p"] > 0.6
    bad = q.how_to_reach(refund, at=order, flags={"status": "open"})                # known to fail right here
    assert bad["status"] == "known" and bad["steps"][0]["op"] != refund and bad["steps"][-1]["op"] == refund
    assert len(bad["steps"]) >= 3 and bad["confidence"] >= 0.1 and bad["steps"][-1]["cond"] == {"flag": "status", "ok": ["shipped"]}
    edges = {e["id"]: e for e in q.edges({"status": "open"}, at=order)}
    assert f"arr:{order}" in edges[f"{order}|{refund}|"]["pre"] and f"at:{order}" not in edges[f"{order}|{refund}|"]["pre"]
    orders = next(k for k in g["resources"] if k.startswith("gui/orders~"))
    far = {e["id"]: e for e in q.edges({"status": "open"}, at=orders)}             # a flag seen elsewhere says nothing
    assert far[f"{order}|{refund}|"]["pre"][0] == f"at:{order}" and far[f"{order}|{refund}|"]["p"] == 0.6
    # M09 (API): a flag value known to make the step fail gives it p = 0.02 and the route avoids it
    solid = MapQuery(api_map())
    locked = {e["op"]: e for e in solid.edges({"status": "locked"})}
    assert locked[CLOSE]["p"] == 0.02 and locked[CLOSE]["cost"] > 40
    assert {e["op"]: e for e in solid.edges({"status": "open"})}[CLOSE]["p"] > 0.6
    assert solid.how_to_reach(GOAL, have=["trackr:tasks.id"])["steps"][0]["op"] == CLOSE
    assert solid.how_to_reach(GOAL, have=["trackr:tasks.id"], flags={"status": "locked"})["steps"][0]["op"] == PATCH


def test_route_follower_honours_learned_flag_conditions_and_recovers_from_an_expected_failure():
    from smap_toys import ShopGUI
    g = SMap()
    for ep, steps in gui_training(0):
        replay(g, ep, steps, AutoAdapter(app="gui"))
    for seed in (1, 2, 3):
        env = ShopGUI(seed)
        assert next(iter(env.orders.values()))["status"] == "open"                  # the first listed order would fail
        res = navigate(env, "click:refund", lambda e: any(o["status"] == "refunded" for o in e.orders.values()),
                       smap=g.copy(), budget=6, adapter=AutoAdapter(app="gui"))
        assert res["success"] and res["invalid"] == 0, (seed, res)
    # already standing on a record the step fails for (an open order): the failure is explained by the state, so the
    # edge is NOT banned; the record is remembered as bad and the follower re-enters with another one
    from swm2.smap.agent import RoutePolicy
    env, ad = ShopGUI(4), AutoAdapter(app="gui")
    pol = RoutePolicy(g.copy(), adapter=ad)
    order = next(k for k in pol.m["resources"] if k.startswith("gui/order-{id}~"))
    orders = next(k for k in pol.m["resources"] if k.startswith("gui/orders~"))
    oid = env.oid("open")
    for act in (("look", {}), ("click", {"control": "orders"}), ("click", {"control": "open_order", "order_id": oid})):
        pol.observe(*act, *env.execute(*act), {})
    pol.last_bound = (f"{orders}#rows", oid)
    edge = f"{order}|click:refund@{order}|"
    act = ("click", {"control": "refund"})
    pol.observe(*act, *env.execute(*act), {"step": {"edge": edge}})
    assert pol.log[-1]["ok"] is False and pol.failed == set() and pol.bad_records == {(f"{orders}#rows", oid)}
    for _ in range(6):
        act, plan = pol.next_action("click:refund")
        assert act is not None and act[1].get("order_id") != oid, plan
        pol.observe(*act, *env.execute(*act), plan)
        if any(o["status"] == "refunded" for o in env.orders.values()):
            break
    assert any(o["status"] == "refunded" for o in env.orders.values()) and env.orders[oid]["status"] == "open"
    # an unexplained failure still bans the edge
    pol.observe("click", {"control": "nope"}, *env.execute("click", {"control": "nope"}), {"step": {"edge": "x|y|"}})
    assert pol.failed == {"x|y|"}


def test_edge_ranking_prefers_the_heavily_verified_edge_and_the_confidence_model():
    good = lambda i: api("GET", "/query", {"records": [{"id": f"a_{i}"}]}, params={"q": f"all {i}"})  # noqa: E731
    bad = api("GET", "/query", err(400, "MALFORMED_QUERY: unexpected token"), ok=False, params={"q": "sel"})
    steps = [good(i) for i in range(30)] + [bad, api("GET", "/search", {"records": [{"id": "a_99"}]}, params={"q": "x"}),
                                           api("PATCH", "/records/a_1", {}, body={"x": 1})]
    m = fresh(*steps)
    tq = m["transitions"]["depot/query|get_depot/query|query.q"]
    ts = m["transitions"]["depot/search|get_depot/search|query.q"]
    assert tq["n_arg"] == 1 and not tq["regressed"] and tq["recent"] == "1111" and not m["changes"]
    assert confidence(tq) > 0.95 > 0.67 > confidence(ts) - 0.01                      # 30 ok + 1 arg failure vs once
    assert confidence({"ev": {"n_for": 30, "n_against": 1}, "n_arg": 1}) > confidence({"ev": {"n_for": 30, "n_against": 1}})
    r = MapQuery(m).how_to_reach("have:depot:query.id")
    assert r["steps"][0]["op"] == "get_depot/query" and "warning" not in r["steps"][0]
    by_op = {e["op"]: e for e in MapQuery(m).edges()}
    assert by_op["get_depot/query"]["cost"] < 1.1 < by_op["get_depot/search"]["cost"] and not by_op["get_depot/query"]["regressed"]
    # M05: recent environment-class failures pull the confidence below the lifetime average ...
    t = {"ev": {"n_for": 20, "n_against": 2}, "recent": "1100"}
    assert confidence(t) == 0.5 < confidence({"ev": {"n_for": 20, "n_against": 2}}) == round(21 / 24, 4)
    assert confidence({"ev": {"n_for": 20, "n_against": 0}, "recent": "1111"}) == round(21 / 22, 4)   # ... never above
    # failures recorded as "service not connected" are not evidence against the edge
    assert confidence({"ev": {"n_for": 5, "n_against": 3}, "n_avail": 3, "recent": "1111"}) == round(6 / 7, 4)
    # M07: an operation known only from documentation is an edge with p = DOC_P, never verified, never "known"
    solid = MapQuery(api_map())
    doc_edges = [e for e in solid.edges() if not e["verified"]]
    assert doc_edges and all(e["p"] == DOC_P == 0.4 and e["cost"] == 2.5 for e in doc_edges)
    d = solid.how_to_reach("delete_trackr/v1/tasks/{id}")
    assert d["status"] == "unverified" and d["steps"][-1]["p"] == 0.4 and d["confidence"] < 0.4


def test_value_flow_preconditions_are_edges_of_the_planning_graph():
    """M24: a parameter fed by an earlier response is a precondition fact of every edge that needs it."""
    q = MapQuery(api_map())
    by_op = {}
    for e in q.edges():
        by_op.setdefault(e["op"], []).append(e)
    base = lambda e: {f.split("@", 1)[0] for f in e["pre"]}  # noqa: E731  (facts are producer-specific: fact@producer)
    assert all("have:trackr:tasks.id" in base(e) for e in by_op[CLOSE] + by_op[PATCH])
    assert "have:trackr:projects.id@get_trackr/v1/projects" in by_op["get_trackr/v1/projects/{id}/tasks"][0]["pre"]
    assert any("have:trackr:projects.id" in base(e) for e in by_op["post_trackr/v1/tasks"])
    assert by_op["get_trackr/v1/projects"][0]["pre"] == []
    yielders = {"get_trackr/v1/projects/{id}/tasks", "get_trackr/v1/search", "post_trackr/v1/tasks"}
    banned = {e["id"] for e in q.edges() if e["op"] in yielders}
    no_ids = q.how_to_reach(GOAL, banned=banned)                                    # nothing left that yields a task id
    assert no_ids["status"] == "unknown" and "have:trackr:tasks.id" in no_ids["reason"]


# ================================================================================================ 10. change detection
def q_ok(i):
    return api("GET", "/query", {"records": [{"id": f"a_{i}"}]}, params={"q": f"select {i}"})


def test_argument_dependent_failures_are_failure_modes_not_regressions():
    """(a) validation / parse / unknown-field errors, and errors that name a parameter or a value (M04)."""
    for msg, par in (("INVALID_TYPE: Unknown object type: Foo", "q"), ("MALFORMED_QUERY: unexpected token", "q"),
                     ("Unable to parse range: Z9", "q"), ("the filter went sideways", "filter"),   # names a parameter
                     ("no row for 'zz9'", "q")):                                                   # names a value
        ok_i = lambda i: api("GET", "/query", {"records": [{"id": f"a_{i}"}]}, params={par: f"select {i}"})  # noqa: E731,B023
        m = fresh(ok_i(1), ok_i(2), ok_i(3), api("GET", "/query", err(400 if "INVALID" in msg else 409, msg), ok=False,
                                                params={par: "select Foo"}), ok_i(4))
        t = m["transitions"][f"depot/query|get_depot/query|query.{par}"]
        assert m["changes"] == [] and not t["regressed"] and t["n_arg"] == 1 and t["recent"] == "1111", msg
        f = next(iter(m["operations"]["get_depot/query"]["failures"].values()))
        assert f["class"] == "arg" and f["fixes"] == {f"change query.{par}": 1}        # the failure mode and its fix
        assert m.d["reclassified"] == {"argument": 1, "availability": 0} and m.counts()["regressions"] == 0
        wh = MapQuery(m).what_happens("get_depot/query")
        assert next(iter(wh["failure_modes"].values()))["class"] == "arg"
    get = lambda i: api("GET", f"/accounts/ac_{i}", {"id": f"ac_{i}"})  # noqa: E731
    m = fresh(get(1), get(2), get(3), api("GET", "/accounts/ac_9", err(404, "Account not found"), ok=False))
    assert m["changes"] == [] and m.d["reclassified"]["argument"] == 1              # the record, not the route
    # an unexplained failure is flagged at once, and RE-classified when the same operation + argument names succeed
    # again with other values (it was the argument after all); with the SAME values it is a recovery (M28)
    gone = api("GET", "/query", err(500, "it broke"), ok=False, params={"q": "select 9"})
    m = fresh(q_ok(1), q_ok(2), q_ok(3), gone, q_ok(4))
    assert [c["kind"] for c in m["changes"]] == ["transition_regressed", "regression_reclassified"]
    t = m["transitions"]["depot/query|get_depot/query|query.q"]
    assert m["changes"][1]["regressed_ref"] == "e:3" and not t["regressed"] and t["n_arg"] == 1
    assert m.counts()["regressions"] == 0 and len(t["history"]) == 2
    same = api("GET", "/query", {"records": [{"id": "a_9"}]}, params={"q": "select 9"})
    m = fresh(q_ok(1), q_ok(2), q_ok(3), gone, same)
    assert [c["kind"] for c in m["changes"]] == ["transition_regressed", "transition_recovered"]
    t = m["transitions"]["depot/query|get_depot/query|query.q"]
    assert m["changes"][1]["ref"] == "e:4" and not t["regressed"] and t["ev"]["version"] == 3 and "reg" not in t
    assert m.counts()["regressions"] == 1


def test_availability_is_a_per_episode_condition_keyed_by_the_first_call():
    """(b) "401 no account connected" for a whole episode is an availability condition, not a regression."""
    no_acct = err(401, "No depot account is connected to this workspace")
    m = SMap()
    replay(m, "e1", [q_ok(1), q_ok(2), q_ok(3), api("GET", "/items", {"items": [{"id": "i_1"}]})])
    s2 = replay(m, "e2", [api("GET", "/query", no_acct, ok=False, params={"q": "select 1"}),
                          api("GET", "/items", no_acct, ok=False)])
    replay(m, "e3", [q_ok(5)])
    assert m["changes"] == [] and s2.svc == {"depot": "unavailable"}
    t = m["transitions"]["depot/query|get_depot/query|query.q"]
    assert not t["regressed"] and t["n_avail"] == 1 and t["recent"] == "1111" and confidence(t) == round(5 / 6, 4)
    av = m["apps"]["depot"]["avail"]["depot"]
    assert (av["connected"], av["unavailable"], av["intermittent"]) == (2, 1, 0) and av["refs"] == ["e2:0"]
    assert m.counts()["availability_conditions"] == 1 and m.counts()["availability_failures"] == 2
    assert m.d["reclassified"] == {"argument": 0, "availability": 1}
    q = MapQuery(m)
    for op in ("get_depot/query", "get_depot/items"):                                # the "when available" answer
        (line,) = q.availability(op)
        assert "only when depot is connected in this workspace" in line and "1 of 3 episodes" in line and "401" in line
    assert q.what_happens("get_depot/query")["availability"] and q.op_card("get_depot/items")["availability"]
    r = q.how_to_reach("have:depot:query.id")
    assert r["steps"][0]["available_when"] == "depot is connected in this workspace" and r["steps"][0]["p"] > 0.8
    assert "known_failure" not in r["steps"][0]
    down = q.how_to_reach("have:depot:query.id", flags={"svc:depot": "unavailable"})  # the episode's observed flag
    assert down["steps"][0]["p"] == 0.02 and down["confidence"] < 0.05
    # connected first, 401 later in the same episode: not a property of the workspace -> an ordinary contradiction
    m2 = fresh(q_ok(1), q_ok(2), q_ok(3), api("GET", "/query", no_acct, ok=False, params={"q": "select 4"}))
    assert [c["kind"] for c in m2["changes"]] == ["transition_regressed"] and m2.counts()["availability_conditions"] == 0
    # 401 first, success later in the same episode: counted as intermittent, no condition
    m3 = fresh(api("GET", "/query", no_acct, ok=False, params={"q": "select 1"}), q_ok(1))
    av3 = m3["apps"]["depot"]["avail"]["depot"]
    assert (av3["connected"], av3["unavailable"], av3["intermittent"]) == (0, 0, 1) and not MapQuery(m3).availability("get_depot/query")
    # products of a gateway host are separate scopes
    G = "https://www.googleapis.com"
    m4 = fresh(api("GET", "/drive/v3/files", no_acct, ok=False, host=G), api("GET", "/calendar/v3/events", {"events": []}, host=G))
    assert {k: (v["connected"], v["unavailable"]) for k, v in m4["apps"]["googleapis"]["avail"].items()} == {
        "googleapis/drive": (0, 1), "googleapis/calendar": (1, 0)}


def test_genuine_environment_change_is_a_regression_confirmed_across_episodes():
    """(c) a reliable operation + argument pattern fails with valid arguments, persistently."""
    store_steps = api_training(0)
    m = SMap()
    for ep, steps in store_steps:
        replay(m, ep, steps)
    tkey = "trackr/v1/tasks/{id}/close|" + CLOSE + "|path.p0"
    for i, seed in enumerate((3, 4)):
        env = TrackrAPI(seed, retired_close=True)
        tid = env.tid("Apollo")
        replay(m, f"drift{i}", run_script(env, [env.get(f"/v1/tasks/{tid}"), env.send("POST", f"/v1/tasks/{tid}/close")]))
    kinds = [(c["kind"], c["ref"]) for c in m["changes"]]
    assert kinds == [("transition_regressed", "drift0:1"), ("regression_confirmed", "drift1:1")]
    t = m["transitions"][tkey]
    assert t["regressed"] and t["reg"]["episodes"] == ["drift0", "drift1"] and confidence(t) <= 0.5
    assert m["operations"][CLOSE]["failures"]["410 this endpoint was retired"]["class"] == "env"
    assert m.counts()["regressions"] == 1
    # schema change: a field every earlier response carried disappears; a different record type is not a drift
    get = lambda i, rec: api("GET", f"/users/usr_{i}", rec)  # noqa: E731
    # (audit round 2, SM2-F2: ONE response without a field seen 3 times is an optional field, not a schema change;
    # the field must have been in >= 5 responses and then be missing from 3 consecutive ones in >= 2 episodes)
    m2 = fresh(*[get(i, {"id": f"usr_{i}", "name": "A", "role": "x"}) for i in range(3)], get(3, {"id": "usr_3", "name": "B"}))
    assert m2["changes"] == []
    m2 = fresh(*[get(i, {"id": f"usr_{i}", "name": "A", "role": "x"}) for i in range(5)], get(5, {"id": "usr_5", "name": "B"}))
    replay(m2, "e2", [get(6, {"id": "usr_6", "name": "B"}), get(7, {"id": "usr_7", "name": "B"})])
    assert [c["missing"] for c in m2["changes"] if c["kind"] == "schema_changed"] == [["role"]]
    m3 = fresh(*[get(i, {"id": f"usr_{i}", "name": "A", "role": "x"}) for i in range(3)], get(3, {"code": "x", "detail": "y"}))
    assert m3["changes"] == []


def test_purity_gate_of_the_state_split():
    """M02: a flag value whose outcomes are mixed below PURITY does not define a state; one contradiction does not
    undo a split."""
    assert explain_split({"s=a": {"ok": 3, "err:x": 2}, "s=b": {"err:x": 4}}, 9) is None
    assert explain_split({"s=a": {"ok": 5, "err:x": 1}, "s=b": {"err:x": 4}}, 10)[:2] == ("s", {"a": "ok", "b": "err:x"})
    assert explain_split({"s=a": {"ok": 4, "err:x": 2}, "s=b": {"err:x": 4}}, 10) is None        # 4/6 < PURITY


def test_screen_signature_distinguishes_screens_by_their_field_keys():
    """M20: same title, different field keys -> different views (and nodes); same keys, other values -> one view."""
    a = screen_signature("gui", {"title": "Order 12", "fields": {"status": "open", "total": 5}})
    b = screen_signature("gui", {"title": "Order 13", "fields": {"status": "done", "total": 9}})
    c = screen_signature("gui", {"title": "Order 14", "fields": {"status": "open", "carrier": "x"}})
    assert a == b and a != c and a[1] == c[1] == "order-{id}"
    view = lambda t, f: json.dumps({"title": t, "fields": f, "controls": []})  # noqa: E731
    m = SMap()
    replay(m, "g", [("look", {}, True, view("Order 12", {"status": "open", "total": 5})),
                    ("look", {}, True, view("Order 13", {"status": "done", "total": 9})),
                    ("look", {}, True, view("Order 14", {"status": "open", "carrier": "x"}))], AutoAdapter(app="gui"))
    assert sorted(r for r, x in m["resources"].items() if x["kind"] == "screen" and x["ev"]["n_for"]) == sorted({a[0], c[0]})


# ================================================================================================ 13. locking
WORKER = """
import json, sys
sys.path.insert(0, {here!r})
from smap_toys import api_training
from swm2.smap import SMapStore
store, i = SMapStore(sys.argv[1]), int(sys.argv[2])
eps = api_training(0)
ep, steps = eps[i % 3]
print(json.dumps(store.merge_episode(f"{{ep}}-w{{i}}", steps)))
"""


def test_concurrent_merges_from_real_processes_lose_nothing(tmp_path):
    script = tmp_path / "worker.py"
    script.write_text(WORKER.format(here=HERE))
    store = tmp_path / "smap"
    n = 8
    procs = [subprocess.Popen([sys.executable, str(script), str(store), str(i)], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True, env={"PYTHONPATH": SRC, "PATH": "/usr/bin:/bin"})
             for i in range(n)]
    outs = [p.communicate(timeout=120) for p in procs]
    assert all(p.returncode == 0 for p in procs), [e for _, e in outs]
    assert all(json.loads(o)["merged"] is True for o, _ in outs)
    m = SMapStore(store).load()
    assert sorted(m["episodes"]) == sorted(f"t{i % 3 + 1}-w{i}" for i in range(n)) and m.d["version"] == n
    versions = [json.loads(x)["version"] for x in (store / "versions.jsonl").read_text().splitlines()]
    assert versions == list(range(1, n + 1))                                         # every save saw the previous one
    assert sum(x["n"] for x in m.obs.values()) == m.d["clock"] == sum(len(s) for _, s in api_training(0)) * 2 + \
        sum(len(api_training(0)[i][1]) for i in range(2))
    assert not list(store.glob("*.tmp*")) and cli("swm2.smap.check", str(store)).returncode == 0


# ================================================================================================ 14. call template
def test_reissuable_call_uses_the_argument_name_the_agent_used():
    view = lambda t, ctl: json.dumps({"title": t, "fields": {}, "controls": [  # noqa: E731
        {"id": c, "kind": "press", "label": c} for c in ctl]})
    m = SMap()
    replay(m, "g", [("look", {}, True, view("Hall", ["door", "attic"])),               # advertised before any press
                    ("press", {"target": "door"}, True, view("Room", ["hall", "safe"]))], AutoAdapter(app="g"))
    calls = {o.split("@")[0]: x["call"] for o, x in m["operations"].items() if x["located"]}
    assert calls["press:door"] == {"tool": "press", "args": {"target": "door"}}
    assert calls["press:attic"]["args"] == {"target": "attic"} and calls["press:safe"]["args"] == {"target": "safe"}
    assert m["apps"]["g"]["ctl_key"] == "target"


# ================================================================================================ 1-2, 15. checker
def good_store(tmp_path, name="good"):
    root = tmp_path / name
    (root / "episodes").mkdir(parents=True)
    store = SMapStore(root / "smap")
    for ep, steps in api_training(0):
        store.merge_episode(ep, steps)
        (root / "episodes" / f"{ep}.json").write_text(json.dumps({"episode": ep, "transitions": [
            {"action": a, "args": g, "ok": ok, "observation": obs} for a, g, ok, obs in steps]}))
    return root


def edit(root, fn):
    p = root / "smap" / "map.json"
    d = json.loads(p.read_text())
    fn(d)
    p.write_text(json.dumps(d))


def test_checker_verifies_evidence_against_log_and_episodes_and_referential_integrity(tmp_path):
    root = good_store(tmp_path)
    ok = cli("swm2.smap.check", str(root / "smap"))
    rep = json.loads(ok.stdout)
    assert ok.returncode == 0 and rep["ok"] and rep["errors"] == [] and rep["dangling_references"] == 0
    assert rep["evidence"]["source"] == "map + versions log + episodes directory"      # ../episodes found
    assert rep["evidence"]["refs_unresolved"] == 0 and rep["evidence"]["observed_steps"] == 31
    assert rep["evidence"]["steps_reparsed"] == rep["evidence"]["steps_reparsed_matching"] > 10
    tkey = "trackr/v1/tasks/{id}/close|" + CLOSE + "|path.p0"

    def case(name, fn, needle, rc=1):
        r2 = good_store(tmp_path, name)
        edit(r2, fn)
        out = cli("swm2.smap.check", str(r2 / "smap"))
        assert out.returncode == rc and "Traceback" not in out.stderr, (name, out.stdout[-300:], out.stderr[-300:])
        assert needle in out.stdout, (name, out.stdout[-600:])

    def ref_to_nothing(d):
        d["transitions"][tkey]["outcomes"]["ok->trackr/v1/tasks/{id}/close"]["refs"][0] = "t9:99"

    def ref_past_the_episode(d):
        d["transitions"][tkey]["ev"]["refs"][0] = "t2:400"

    def forged_episode(d):                       # self-consistent inside the map, absent from the episodes directory
        d["obs"]["zz"] = {"n": 0, "max": 5}
        d["transitions"][tkey]["ev"]["refs"][0] = "zz:3"
    case("ref_nothing", ref_to_nothing, "resolve to no observed step")
    case("ref_past", ref_past_the_episode, "resolve to no observed step")
    case("forged_ep", forged_episode, "are not in")
    case("clock", lambda d: d.update(clock=d["clock"] + 5), "does not match the clock")
    case("edited", lambda d: d["relations"].pop(next(iter(d["relations"]))), "map.json was edited")
    case("version", lambda d: d.update(version=7), "not the last logged version")
    case("dangling_op", lambda d: d["operations"][CLOSE].update(resource="trackr/v1/nowhere"), "is not in the map")
    case("dangling_rel", lambda d: d["relations"]["trackr:tasks.project_id->trackr:projects"].update(dst="trackr:ghost"),
         "is not in the map")
    case("dangling_src", lambda d: d["operations"][CLOSE]["params"]["path.p0"]["sources"].update({"trackr:ghost.id": 1}),
         "names no entity")
    case("dangling_dst", lambda d: d["transitions"][tkey]["outcomes"]["ok->trackr/v1/tasks/{id}/close"].update(dst="x/y"),
         "is not in the map")
    case("no_obs", lambda d: d.pop("obs"), "nothing was learned from an episode")
    # steps on disk that are not the operations the map says they evidence
    r3 = good_store(tmp_path, "swapped")
    for f in sorted((r3 / "episodes").glob("*.json")):
        d = json.loads(f.read_text())
        for tr in d["transitions"]:
            tr["args"] = {"method": "GET", "url": "https://api.trackr.test/v1/other"} if "url" in tr["args"] else tr["args"]
        f.write_text(json.dumps(d))
    out = cli("swm2.smap.check", str(r3 / "smap"))
    assert out.returncode == 1 and "NOT what the builder derives from the recorded steps" in out.stdout
    (r3 / "smap" / "versions.jsonl").unlink()
    assert "was not written by the store" in cli("swm2.smap.check", str(r3 / "smap")).stdout
    # malformed stores: a message and exit 2, never a traceback (finding 15)
    case("no_basis", lambda d: [r.pop("basis") for r in d["relations"].values()], "missing keys", rc=2)
    case("no_ev", lambda d: d["operations"][CLOSE].pop("ev"), "no evidence record", rc=2)
    case("bad_type", lambda d: d.update(transitions=[]), "not an object", rc=2)
    case("bad_outcome", lambda d: d["transitions"][tkey]["outcomes"].update(x=3), "malformed", rc=2)
    case("bad_params", lambda d: d["operations"][CLOSE].update(params=None), "missing keys", rc=2)


def test_checker_requires_minimum_structure(tmp_path):
    def missing(fn):
        m = api_map()
        fn(m)
        rep = check(m)
        assert rep["ok"] is False
        return rep["missing_kinds"]
    assert check(api_map())["ok"] is True

    def drop_params(m):                                                              # M37
        for o in m["operations"].values():
            o["params"] = {}
    assert "operations_with_params" in missing(drop_params)

    def empty_schemas(m):
        for o in m["operations"].values():
            for p in o["params"].values():
                p["types"], p["n_ok"] = {}, 0
    assert "operations_with_params" in missing(empty_schemas)

    def drop_preconditions(m):                                                       # M17
        for o in m["operations"].values():
            o["requires_ops"] = {}
            for p in o["params"].values():
                p["sources"] = {}
    assert missing(drop_preconditions) == ["preconditions"]

    def self_fed_only(m):                                # a value flow is multi-step only if ANOTHER operation yields it
        for o in m["operations"].values():
            o["yields"] = {}
    assert "preconditions" in missing(self_fed_only)

    def no_success_evidence(m):                                                      # M18
        for t in m["transitions"].values():
            for oc in t["outcomes"].values():
                oc["refs"] = []
    assert missing(no_success_evidence) == ["transitions_with_evidence"]

    def single_step_evidence(m):
        for t in m["transitions"].values():
            for oc in t["outcomes"].values():
                oc["refs"] = oc["refs"][:1]
    assert missing(single_step_evidence) == ["transitions_with_evidence"]

    def never_succeeded(m):
        for t in m["transitions"].values():
            t["ev"]["n_for"] = 0
    assert "transitions_with_evidence" in missing(never_succeeded)

    def untyped_fields(m):
        for e in m["entities"].values():
            e["fields"] = {k: {} for k in e["fields"]}
    assert "entity_schemas" in missing(untyped_fields)

    def no_basis(m):
        for r in m["relations"].values():
            r["basis"] = {}
    assert "relationships" in missing(no_basis)


def test_checker_executes_every_query_kind_and_validates_the_answers(monkeypatch):
    m = api_map()
    assert check(m)["queries"] == dict.fromkeys(
        ("where_am_i", "how_to_reach", "which_operation", "what_happens", "replan", "describe"), True)
    real = {k: getattr(MapQuery, k) for k in ("how_to_reach", "replan_event", "describe", "what_happens",
                                              "which_operation", "locate")}

    def broken(name, fn):
        with monkeypatch.context() as mp:
            mp.setattr(MapQuery, name, fn)
            rep = check(m)
        assert rep["ok"] is False, name
        return rep["queries"], rep["errors"]
    unknown = {"status": "unknown", "reason": "x"}
    # M39 / M16: "unknown" for a reachable target is not an answer
    assert broken("how_to_reach", lambda self, *a, **k: dict(unknown))[0]["how_to_reach"] is False
    # ... and a route to a target that is not in the map is not one either
    def always_known(self, target, **k):
        return real["how_to_reach"](self, "trackr/v1/projects", **k)
    assert broken("how_to_reach", always_known)[0]["how_to_reach"] is False
    # M15: replan is executed and checked (must locate, report the failed operation, avoid the failed edge)
    assert broken("replan_event", lambda self, *a, **k: {})[0]["replan"] is False

    def replan_same_edge(self, goal, e, loc, **k):
        out = real["replan_event"](self, goal, e, loc, **k)
        out["route"] = {"status": "known", "steps": [{"op": e.op, "edge": f"{e.src}|{e.op}|"}]}
        return out
    assert broken("replan_event", replan_same_edge)[0]["replan"] is False
    for name in ("describe", "what_happens", "which_operation"):                     # M16: every kind is required
        qs, _ = broken(name, lambda self, *a, **k: dict(unknown, candidates=[]))
        assert qs[name] is False and sum(qs.values()) == 5, name
    assert broken("locate", lambda self, *a, **k: {"recognized": False})[0]["where_am_i"] is False
    assert broken("locate", lambda self, *a, **k: {"recognized": True, "resource": a[0]})[0]["where_am_i"] is False

    # documented-only operations must never be reported as known
    def doc_known(self, op, args=None):
        out = real["what_happens"](self, op, args)
        return dict(out, status="known") if out.get("status") == "unverified" else out
    assert any("never-executed" in e for e in broken("what_happens", doc_known)[1])

    def route_known(self, target, **k):
        out = real["how_to_reach"](self, target, **k)
        return dict(out, status="known") if out.get("status") == "unverified" else out
    assert any("never-executed" in e for e in broken("how_to_reach", route_known)[1])


@pytest.mark.parametrize("name", ["round2A", "R1"])
def test_rebuilt_real_maps_pass_the_checker_if_present(name):
    root = Path(__file__).resolve().parents[3] / "results" / "swm3" / "smap_v2" / name
    if not (root / "map.json").exists():
        pytest.skip("real map absent")
    m = SMapStore(root).load()
    rep = check(m, root)
    assert rep["ok"], rep["errors"]
    assert not [a for a in m["apps"] if a in ("example", "googleapis") and any(
        o["app"] == a and "gmail" in o["resource"] for o in m["operations"].values())]
    assert m.counts()["regressions"] == 0 and m.counts()["availability_conditions"] > 0
