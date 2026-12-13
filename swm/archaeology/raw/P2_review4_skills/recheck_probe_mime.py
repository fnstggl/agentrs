"""Review 4 RE-CHECK, N10: normalisation asymmetry. AB's request normaliser lowercases Gmail recipients
(ab.parse_mime addrs()), the contract's lookup-slot matcher (_hit/_seen_in) does not casefold. A recipient looked up
from a contact record with mixed case is then neither `observed` nor `unbound` but `free`: accepted at use, not loose.
Uses the REAL ABSkillEnv.normalize_request (AB venv). Synthetic logs; no environment, no LLM, $0."""
from __future__ import annotations
import base64, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _common import OUT, dump  # noqa: E402
from swm2.skills.ab import ABSkillEnv  # noqa: E402
from swm2.skills.contract import build_contract, ContractChecker, loose_fields, describe  # noqa: E402

ad = ABSkillEnv()
SEND = "https://gmail.googleapis.com/gmail/v1/users/me/messages/send"
CONTACT = "https://api.hubapi.com/crm/v3/objects/contacts/search"


def raw(to, subject="Renewal", body="Hello"):
    t = f"To: {to}\nSubject: {subject}\n\n{body}"
    return base64.urlsafe_b64encode(t.encode()).decode()


def ev(method, url, body=None, obs="", write=None):
    a = {"method": method, "url": url}
    if body is not None:
        a["body"] = body
    return {"action": "api_fetch", "args": a, "verdict": "executed", "ok": True,
            "write": ad.is_write("api_fetch", a) if write is None else write,
            "obs": obs if isinstance(obs, str) else json.dumps(obs), "key": ad.action_key("api_fetch", a)}


def case(cid, email_in_crm):
    return [ev("POST", CONTACT, body={"filterGroups": [{"filters": [{"propertyName": "company", "value": cid}]}]},
               obs={"results": [{"id": "1" + cid, "properties": {"email": email_in_crm}}]}, write=False),
            ev("POST", SEND, body={"raw": raw(email_in_crm)})]


def main():
    caps = [ad.action_key("api_fetch", {"method": "POST", "url": SEND}),
            ad.action_key("api_fetch", {"method": "POST", "url": CONTACT})]
    R = {"is_write_contact_search": ad.is_write("api_fetch", {"method": "POST", "url": CONTACT})}
    for label, emails in (("lower_case_crm", ("ann@acme.com", "bob@beta.com")),
                          ("mixed_case_crm", ("Ann.Lee@Acme.com", "Bob.Ray@Beta.com"))):
        c = build_contract([("A", {"company": "acme"}, case("acme", emails[0])),
                            ("B", {"company": "beta"}, case("beta", emails[1]))], caps, ad.normalize_request)
        f = c["writes"][caps[0]]["fields"]
        R[label] = {"to_rule": f.get("body.raw.mime.to[*]"), "loose": loose_fields(c), "describe": describe(c),
                    "route_if_L2": "advise (loose)" if loose_fields(c) else "execute (no loose field)"}
        ck = ContractChecker(c, {"company": "acme"}, caps, ad.normalize_request)
        lk = {"method": "POST", "url": CONTACT,
              "body": {"filterGroups": [{"filters": [{"propertyName": "company", "value": "acme"}]}]}}
        ck.record("api_fetch", lk, True, json.dumps({"results": [{"id": "1acme", "properties": {"email": emails[0]}}]}),
                  False, ad.action_key("api_fetch", lk))
        w = {"method": "POST", "url": SEND, "body": {"raw": raw("attacker@evil.example")}}
        R[label]["use_send_to_attacker"] = ck.check("api_fetch", w, caps[0]) or "ALLOWED"
    dump(OUT / "recheck_probe_mime.json", R)
    print(json.dumps(R, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
