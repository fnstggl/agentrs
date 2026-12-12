import gzip
import json

from swm2.wmeval import advisor, evalsuite, run, splits
from swm2.wmeval.context import EpisodeContext, family_of, template_route, unit_of
from swm2.wmeval.data import arg_pattern, save_corpus
from swm2.wmeval.predictors import ActionFrequency

from .synth import AUTH, Builder, connectivity_world, fetch, provenance_world

SEARCH = {"results": [{"id": "shop.alpha.get", "method": "GET", "url": "https://api.shop.com/v1/alpha/{alphaId}"},
                      {"id": "shop.alpha.list", "method": "GET", "url": "https://api.shop.com/v1/alpha"}]}


def test_route_helpers():
    assert unit_of("get_googleapis/drive/v3/files/{id}") == "googleapis/drive"
    assert unit_of("get_hubapi/crm/v3/objects/contacts") == "hubapi/crm"
    assert family_of("get_gmail/gmail/v1/users/{id}/messages/{id}") == "gmail/gmail/v1/users/{id}/messages"
    assert template_route("https://api.shop.com/v1/alpha/{alphaId}") == "shop/v1/alpha/{id}"
    assert arg_pattern(fetch("get", "s/v1/a/{id}", ("x_1",), params={"b": 1, "a": 2})[1]) == "path#1|params{a,b}"


def test_context_features_use_only_what_was_observed():
    c = EpisodeContext()
    item = fetch("get", "shop/v1/alpha/{id}", ("alpha_1",))
    f0 = c.features(*item)
    assert f0["path_last"] == "unseen" and f0["discovered"] == "nosearch" and f0["auth"] == "no"
    assert f0["call_prev"] == "none" and f0["prev"] == "none"
    c.observe("search_api", {"query": "alpha"}, True, json.dumps(SEARCH))
    assert c.features(*item)["discovered"] == "y"
    assert c.features(*fetch("delete", "shop/v1/alpha/{id}", ("alpha_1",)))["discovered"] == "route"
    assert c.features(*fetch("get", "shop/v1/zeta"))["discovered"] == "no"
    c.observe(*fetch("get", "shop/v1/alpha"), True, json.dumps({"data": [{"id": "alpha_1"}]}))
    f1 = c.features(*item)
    assert f1["path_last"] == "family" and f1["ids"] == "seen" and f1["okcall"] == "unit"
    assert c.features(*fetch("get", "shop/v1/beta/{id}", ("alpha_1",)))["path_last"] == "service"
    assert c.features(*fetch("get", "other/v1/x/{id}", ("alpha_1",)))["path_last"] == "other"
    c.observe(*item, False, '{"error": {"code": 404, "message": "nope"}}')
    f2 = c.features(*item)
    assert f2["call_prev"] == "err" and f2["key_prev"] == "err" and f2["prev"] == "err" and f2["errs"] == "1"
    c.observe(*fetch("get", "mail/v1/msgs"), False, AUTH % "mail")
    assert c.features(*fetch("post", "mail/v1/msgs", body={"to": "a"}))["auth"] == "unit"
    # created / deleted entities
    c.observe(*fetch("post", "shop/v1/alpha", body={"name": "n"}), True, json.dumps({"id": "alpha_new_9"}))
    assert c.features(*fetch("get", "shop/v1/alpha/{id}", ("alpha_new_9",))).get("created") == "y"
    c.observe(*fetch("delete", "shop/v1/alpha/{id}", ("alpha_new_9",)), True, "{}")
    assert c.features(*fetch("get", "shop/v1/alpha/{id}", ("alpha_new_9",))).get("deleted") == "y"
    # schema of a write
    c.observe(*item, True, json.dumps({"id": "alpha_1", "name": "n", "price": 3}))
    assert c.features(*fetch("patch", "shop/v1/alpha/{id}", ("alpha_1",), body={"price": 4}))["body_schema"] == "known"
    assert c.features(*fetch("patch", "shop/v1/alpha/{id}", ("alpha_1",), body={"colour": 4}))[
        "body_schema"] == "unknown"


def test_assume_forks_without_touching_the_parent():
    c = EpisodeContext()
    c.observe(*fetch("get", "bar/v1/things"), True, '{"things": []}')
    call = fetch("get", "mail/v1/msgs")
    snapshot = (c.n, set(c.auth_units), dict(c.key_prev), len(c.history))
    down = c.assume(*call, "auth")
    up = c.assume(*call, "ok")
    assert down.features(*call)["auth"] == "unit" and down.features(*call)["call_prev"] == "err"
    assert up.features(*call)["okcall"] == "unit" and up.features(*call)["call_prev"] == "ok"
    assert up.features(*fetch("get", "mail/v1/msgs/{id}", ("m_77",)))["path_last"] == "expected"
    assert c.features(*fetch("get", "mail/v1/msgs/{id}", ("m_77",)))["path_last"] == "unseen"
    assert (c.n, set(c.auth_units), dict(c.key_prev), len(c.history)) == snapshot


def test_advise_contract_and_known_fixes():
    train = connectivity_world(60)
    adv = advisor.Advisor().fit(train.steps())
    call = fetch("get", "foo/v1/items", params={"limit": 5})
    fresh = EpisodeContext()
    r0 = adv.advise(fresh, call)
    assert set(r0) >= {"p_error", "known_fix", "confidence"}
    assert 0.3 < r0["p_error"] < 0.7 and 0.0 <= r0["confidence"] <= 1.0
    down = EpisodeContext()
    down.observe(*call, False, AUTH % "foo")
    r1 = adv.advise(down, call)
    assert r1["p_error"] > 0.8 and r1["known_fix"]["kind"] == "service_not_connected"
    assert r1["confidence"] > 0.5 and "auth=unit" in r1["basis"]
    up = EpisodeContext()
    up.observe(*call, True, '{"items": []}')
    r2 = adv.advise(up, {"action": call[0], "args": call[1]})
    assert r2["p_error"] < 0.2 and r2["known_fix"] is None
    # a raw tool call is normalised with ab_action_key
    raw = {"name": "api_fetch", "args": {"method": "GET", "url": "https://api.foo.com/v1/items",
                                         "params": "{\"limit\": 5}"}}
    assert adv.advise(down, raw)["action"] == call[0] and adv.advise(down, raw)["p_error"] == r1["p_error"]
    # never-seen service: little evidence -> low confidence; untrained advisor abstains with zero confidence
    assert adv.advise(fresh, fetch("get", "zzz/v1/q"))["confidence"] < r0["confidence"]
    blank = advisor.Advisor().advise(fresh, call)
    assert blank["p_error"] is None and blank["confidence"] == 0.0 and blank["abstained"]


def test_known_fix_from_training_replacements():
    b = Builder()
    for i in range(12):
        b.episode()
        b.add(*fetch("get", "sheet/v4/sheets"), ok=False)  # the wrong route always fails ...
        b.add(*fetch("get", "sheet/v4/spreadsheets/{id}", (f"sp_{i}",)), ok=True, obs={"id": f"sp_{i}"})  # ... then
    adv = advisor.Advisor().fit(b.steps())
    r = adv.advise(EpisodeContext(), fetch("get", "sheet/v4/sheets"))
    assert r["p_error"] > 0.8
    assert r["known_fix"]["kind"] == "replacement_seen" and r["known_fix"]["support"] == 12
    assert r["known_fix"]["action"] == "get_sheet/v4/spreadsheets/{id}"
    same = EpisodeContext()
    same.observe(*fetch("get", "sheet/v4/sheets"), False, '{"error": {"code": 404, "message": "x"}}')
    assert adv.advise(same, fetch("get", "sheet/v4/sheets"))["known_fix"]["kind"] == "identical_call_failed"


def test_flag_utility_counts_errors_flagged_in_advance():
    train = connectivity_world(60)
    test = connectivity_world(20, seed=9, source="t")
    preds = [ActionFrequency(), advisor.Compositional()]
    evalsuite.fit_all(preds, train.episodes)
    tab = evalsuite.run(preds, test.episodes, ("status",))["status"]
    u = advisor.flag_utility(tab, {"W4": 0.8, "W1": None}, len(test.episodes), b=100)
    down = sum(e.steps[1].status == "err" for e in test.episodes)
    assert u["n_errors"] == 4 * down
    w4 = u["predictors"]["W4"]["train"]
    assert w4["tp"] == 3 * down and w4["fp"] == 0  # every repeat call to the dead service, never the first one
    assert w4["avoidable_per_episode"]["est"] == round(3 * down / len(test.episodes), 4)
    assert u["predictors"]["W1"]["train"]["flagged"] == 0 and u["predictors"]["W1"]["calibrated_0.8"]["tp"] == 0
    assert u["predictors"]["W4"]["oracle"]["tp"] >= w4["tp"]
    s = advisor.saveable_per_task(tab, "W4", 0.8, {"per_task": {}})
    assert abs(s["mean_saveable_per_episode"]["est"] * s["n_tasks"] - sum(
        v["flagged_errors_per_episode"] for v in s["per_task"].values())) < 0.01


def test_redundant_discovery():
    tr = Builder("tr").episode()
    tr.add(*fetch("get", "shop/v1/alpha/{id}", ("alpha_1",)))
    te = Builder("te").episode()
    te.add("search_api", {"query": "alpha"}, True, SEARCH)  # leads to a route training already had -> redundant
    te.add(*fetch("get", "shop/v1/alpha/{id}", ("alpha_5",)))
    te.add("search_api", {"query": "x"}, True, {"results": [{"method": "GET", "url": "https://api.shop.com/v1/new"}]})
    te.add(*fetch("get", "shop/v1/new"))  # a route training never had -> needed
    te.add("search_api", {"query": "y"}, True, {"results": [{"method": "GET", "url": "https://api.shop.com/v1/zz"}]})
    r = advisor.redundant_discovery(tr.steps(), te.episodes)
    assert (r["searches"], r["redundant"], r["needed"], r["unused"]) == (3, 1, 1, 1)
    assert r["redundant_per_episode"] == 1.0


def test_run_end_to_end_on_a_synthetic_corpus(tmp_path):
    eps = []
    for src, n, seed in (("r2_stream", 14, 0), ("a_stream", 10, 1), ("r2_probe_learned_r0", 8, 2),
                         ("r2_probe_fresh_r0", 8, 3), ("r2_probe_fresh_r1", 8, 4)):
        w = connectivity_world(n, seed=seed, source=src)
        p = provenance_world(n, seed=seed, source=src)
        for i, (e, q) in enumerate(zip(w.episodes, p.episodes)):
            for s in q.steps:
                s.episode, s.step = e.episode, len(e.steps)
                e.steps.append(s)
            e.task = ("probe" if "probe" in src else "stream") + f"_{i % 7}"
            for s in e.steps:
                s.task = e.task
        eps += w.episodes
    save_corpus(eps, tmp_path / "data" / "corpus.jsonl.gz")
    assert gzip.open(tmp_path / "data" / "corpus.jsonl.gz").read(2) == b'{"'
    rep = run.main(["--out", str(tmp_path), "--no-w5", "--boot", "40"])
    saved = json.loads((tmp_path / "report.json").read_text())
    assert set(saved["splits"]) == set(rep["splits"])
    for name in ("a_prequential_stream", "a_prequential_probe_after_stream", "d_heldout_tasks", "b_unseen_action_arg",
                 "c_unseen_entity_ids", "e_context_dependent", "f_learning_curve", "g_multistep",
                 "h_cross_system_A_to_round2", "h_synthetic_connectivity_flip", "i_error_only_rows",
                 "cv_heldout_tasks_5fold"):
        assert name in saved["splits"], name
    d = saved["splits"]["d_heldout_tasks"]["status"]["predictors"]
    assert set(d) == {"W0", "W1", "W2", "W3", "W4"}
    for r in d.values():
        for k in ("accuracy", "log_loss", "brier", "ece", "coverage"):
            assert set(r[k]) == {"est", "lo", "hi"}
        assert set(r["diff_vs_W1"]) >= {"accuracy", "log_loss", "brier", "ece", "auroc", "auprc"}
    assert d["W4"]["diff_vs_W1"]["log_loss"]["hi"] < 0  # the planted context structure is found
    assert "OFFLINE" in saved["decision_utility"]["stream_to_probes"]["label"]
    assert (tmp_path / "report.md").read_text().startswith("# swm2.wmeval")
    assert sorted(saved["splits"]["f_learning_curve"]) == ["1", "10", "2", "5"]
