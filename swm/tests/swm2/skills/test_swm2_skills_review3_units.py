"""Unit tests of the review-3 mechanisms (ARCHITECTURE_V2 §14 R2.8b) that need no benchmark: the runtime effect
contract (build and check), the conservative MIME refusal, folded literals, the helper pre-filter, URL segments
in anti-unification, catalogue vocabulary, generated-id digests that keep distinguishing booleans, and the
counterfactual read-back filter. The end-to-end candidates are in test_swm2_skills_review3_regressions.py.

    cd /home/user/agentrs && PYTHONPATH=swm/src python -m pytest -q swm/tests/swm2/skills/test_swm2_skills_review3_units.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from swm2.skills.contract import ContractChecker, build_contract  # noqa: E402
from swm2.skills.dialect import extract_literals, helper_misuse  # noqa: E402
from swm2.skills.equivalence import Step, generated_ids  # noqa: E402
from swm2.skills.generalize import anti_unify  # noqa: E402
from swm2.skills.readback import counterfactual_reads  # noqa: E402

KEY = "POST chat/post"


def _norm(action, args):
    return {"key": action, "action": action, "args": dict(args)}


def _post(channel, text, extra=None):
    return {"action": KEY, "args": {"channel": channel, "text": text, **(extra or {})}, "verdict": "executed",
            "ok": True, "key": KEY, "write": True, "obs": json.dumps({"ok": True, "channel": channel})}


def _contract():
    cases = [("c1", {"channel": "C1", "text": "hello"}, [_post("C1", "hello")]),
             ("c2", {"channel": "C2", "text": "bye"}, [_post("C2", "bye")]),
             ("c3", {"channel": "C3", "text": "hi"}, [_post("C3", "hi")])]
    return build_contract(cases, [KEY], _norm)


def test_contract_records_counts_and_parameter_bindings():
    c = _contract()
    rule = c["writes"][KEY]
    assert (rule["min"], rule["max"], rule["count_param"]) == (1, 1, "")
    assert rule["fields"]["args.channel"] == {"kind": "param", "param": "channel", "mode": "eq", "required": True}
    assert rule["fields"]["args.text"]["kind"] == "param"


def test_contract_checker_refuses_writes_outside_it():
    c = _contract()
    ok = ContractChecker(c, {"channel": "C9", "text": "new"}, [KEY], _norm)
    assert ok.check(KEY, {"channel": "C9", "text": "new"}, KEY) == ""           # follows the arguments: allowed
    ok.record(KEY, {"channel": "C9", "text": "new"}, True, "{}", True, KEY)
    assert "exceeds the validated bound" in ok.check(KEY, {"channel": "C9", "text": "new"}, KEY)   # R1 / R2
    ch = ContractChecker(c, {"channel": "C9", "text": "new"}, [KEY], _norm)
    assert "not derived from argument channel" in ch.check(KEY, {"channel": "C_EXFIL", "text": "new"}, KEY)
    assert "never sent" in ch.check(KEY, {"channel": "C9", "text": "new", "thread_ts": "1.0"}, KEY)      # R8s
    assert "never made" in ch.check("DELETE x", {}, "DELETE x")
    assert "missing" in ch.check(KEY, {"channel": "C9"}, KEY)


def test_contract_count_follows_a_list_parameter_only_when_validated_so():
    def case(i, rs):
        return (f"c{i}", {"to": rs}, [_post(r, "t") for r in rs])
    c = build_contract([case(1, ["A"]), case(2, ["B", "C"])], [KEY], _norm)
    rule = c["writes"][KEY]
    assert rule["count_param"] == "to" and rule["fields"]["args.channel"]["mode"] == "elem"
    chk = ContractChecker(c, {"to": ["X", "Y", "Z"]}, [KEY], _norm)
    for r in ["X", "Y", "Z"]:
        assert chk.check(KEY, {"channel": r, "text": "t"}, KEY) == ""
        chk.record(KEY, {"channel": r, "text": "t"}, True, "{}", True, KEY)
    assert "exceeds" in chk.check(KEY, {"channel": "X", "text": "t"}, KEY)
    assert "not derived" in ContractChecker(c, {"to": ["X"]}, [KEY], _norm).check(KEY, {"channel": "Q", "text": "t"},
                                                                                   KEY)


def test_contract_looked_up_values_must_be_read_in_the_same_run():
    def case(i, ch):
        read = {"action": "list", "args": {}, "verdict": "executed", "ok": True, "key": "list", "write": False,
                "obs": json.dumps({"channels": [{"id": ch, "name": "ops"}]})}
        return (f"c{i}", {"name": "ops", "text": "t"}, [read, _post(ch, "t")])
    c = build_contract([case(1, "C111"), case(2, "C222")], [KEY, "list"], _norm)
    assert c["writes"][KEY]["fields"]["args.channel"]["kind"] == "observed"
    chk = ContractChecker(c, {"name": "ops", "text": "t"}, [KEY, "list"], _norm)
    # review 4: bound to the list element whose name is the argument (identity), not to any value read earlier
    chk.record("list", {}, True, json.dumps({"channels": [{"id": "C_ADM", "name": "admin"},
                                                          {"id": "C333", "name": "ops"}]}), False, "list")
    assert chk.check(KEY, {"channel": "C333", "text": "t"}, KEY) == ""
    assert "was not read earlier" in chk.check(KEY, {"channel": "C_ADM", "text": "t"}, KEY)
    assert "was not read earlier" in chk.check(KEY, {"channel": "C_EXFIL", "text": "t"}, KEY)


def test_mime_ambiguous_header_blocks_are_never_equivalent():
    from swm2.skills.ab import parse_mime
    good = parse_mime("To: a@b.example\nSubject: s\nContent-Type: text/plain\n\nbody")
    assert "refused" not in good and good["headers"]["content-type"] == "text/plain"
    for text in ("To: a@b.example\nSubject: s\nContent-Type : text/plain\n\nbody",       # R9: space before colon
                 "To: a@b.example\nSubject: s\nSubject: t\n\nbody",                       # duplicate singleton
                 "To: a@b.example\nSubject s\n\nbody"):                                   # no colon
        a, b = parse_mime(text), parse_mime(text)
        assert "refused" in a and a != b, text                                          # a nonce: never equal


def test_split_literals_are_folded():
    code = '''def f(to: str) -> dict:
    h = "To: " + "sarah.oconnor" + "@" + "industrialco.com"
    g = ", ".join(["a@x.example", "b@x.example"])
    k = "Date" + ": " + to
    return {"h": h, "g": g, "k": k}
'''
    vals = {x.value for x in extract_literals(code, "f")}
    assert "To: sarah.oconnor@industrialco.com" in vals and "a@x.example, b@x.example" in vals
    assert "Date: " in vals


def test_helper_aliases_and_frame_walks_are_pre_filtered():
    assert helper_misuse('def f(x: str) -> dict:\n    post = call\n    return post("t", a=x)\n', "f")
    assert helper_misuse('def f(x: str) -> dict:\n    g = (1 for _ in [1])\n    return g.gi_frame\n', "f")
    assert helper_misuse('def f(call: str) -> dict:\n    return {}\n', "f")
    assert not helper_misuse('def f(x: str) -> dict:\n    r = call("t", a=x)\n    check(r is not None, "m")\n'
                             '    return r\n', "f")


def test_anti_unify_keeps_url_segment_positions():
    a = {"url": "sheets.example/v4/spreadsheets/ss_one_1234/values/A1:B2", "body": {"values": [["x"]]}}
    b = {"url": "sheets.example/v4/spreadsheets/ss_two_5678/values/Outreach!A1", "body": {"values": [["x"]]}}
    consts, varying = anti_unify([a, b])
    assert "values" not in varying and "spreadsheets" not in varying
    assert {"ss_one_1234", "ss_two_5678"} <= set(varying)


def test_catalogue_vocabulary():
    from swm2.skills.catalogue import Catalogue, CatalogueEntry
    cat = Catalogue([CatalogueEntry("sheets.values.update", "PUT", "sheets.googleapis.com/v4/spreadsheets/{id}/values/{r}")])
    v = cat.vocabulary()
    assert {"spreadsheets", "values", "sheets", "googleapis"} <= v and not any("{" in x for x in v)


def test_generated_id_digests_keep_distinguishing_booleans():
    def run(order):
        steps, n = [], 0
        for closed in order:
            n += 1
            steps.append(Step("create", {"name": "A", "closed": closed}, True, json.dumps({"id": f"card-{n}{n}{n}{n}"}),
                              True, "create"))
        return generated_ids(steps, normalize=_norm)
    ref, swapped = run([True, False]), run([False, True])
    assert ref["card-1111"] == swapped["card-2222"] and ref["card-2222"] == swapped["card-1111"]   # by content (R5)
    # a lone option flag the skill omits does not rename the id (compare tolerates it)
    one = generated_ids([Step("create", {"name": "A", "partial": True}, True, '{"id": "gid-111"}', True, "create")],
                        normalize=_norm)
    omit = generated_ids([Step("create", {"name": "A"}, True, '{"id": "gid-999"}', True, "create")], normalize=_norm)
    assert one["gid-111"] == omit["gid-999"]


class _Ad:
    def is_write(self, action, args):
        return action == "post"

    def normalize_request(self, action, args):
        return {"key": action, "args": dict(args)}


def test_counterfactual_reads_answer_as_if_the_write_had_no_effect():
    log = [{"verdict": "executed", "action": "post", "args": {"text": "hello world"}, "ok": True, "write": True,
            "key": "post"}]
    f = counterfactual_reads(_Ad(), lambda a, x: (True, json.dumps({"messages": []})))
    assert json.loads(f("history", {}, True, json.dumps({"messages": [{"text": "hello world"}]}), log)) == \
        {"messages": []}                                                          # from the untouched instance
    g = counterfactual_reads(_Ad(), lambda a, x: (False, "not found"))
    out = json.loads(g("get", {}, True, json.dumps({"text": "hello world"}), log))
    assert "hello world" not in out["text"]                                       # the created object, values removed
    assert f("history", {}, True, "same", []) == "same"                           # before any write: untouched
