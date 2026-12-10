"""Review 4: direct probes of contract.build_contract / ContractChecker for soundness gaps.
These are UNIT probes on the contract machinery (contract.py); no environment, no LLM. They test whether the
checker's rule is LOOSER than the constraint a correct skill obeys:
  P-observed : an `observed` field passes for ANY value present in the seen-text blob (membership, not identity)
  P-elem     : with a list count_param, N writes may all target list[0] (multiset, not bijection) and duplicates
  P-free     : when a field is `free` the checker places no constraint
  P-count-dup: duplicate list elements raise the per-run write bound
No LLM call.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _common import OUT, dump  # noqa
from swm2.skills.contract import build_contract, ContractChecker, describe  # noqa

CAPS = ["POST slack.com/api/chat.postMessage", "GET slack.com/api/conversations.list"]

def norm(action, args):
    # trivial normalize: mimic ab-style request dict
    import re
    url = re.sub(r"^https?://","", str(args.get("url","")).split("?")[0])
    key = f"{args.get('method','GET').upper()} {url}"
    return {"key": key, "method": args.get("method","GET").upper(), "url": url,
            "params": args.get("params") or {}, "body": args.get("body") or {}}

def wlog(method, url, body, ok=True, obs=""):
    return {"action":"api_fetch","args":{"method":method,"url":url,"body":body},
            "verdict":"executed","ok":ok,"write":method!="GET","obs":obs,
            "key":norm("api_fetch",{"method":method,"url":url})["key"]}

def main():
    results = {}

    # ---- P-observed: channel looked up from a list read; varies across cases; observed on each
    # Case A: list returns [C_TEAM, C_ADMIN]; post to C_TEAM. Case B: list returns [C_OPS, C_ADMIN]; post to C_OPS.
    post="https://slack.com/api/chat.postMessage"; lst="https://slack.com/api/conversations.list"
    logA=[{"action":"api_fetch","args":{"method":"GET","url":lst},"verdict":"executed","ok":True,"write":False,
           "obs":json.dumps({"channels":[{"id":"C_TEAM"},{"id":"C_ADMIN"}]}),"key":"GET slack.com/api/conversations.list"},
          wlog("POST",post,{"channel":"C_TEAM","text":"hi"})]
    logB=[{"action":"api_fetch","args":{"method":"GET","url":lst},"verdict":"executed","ok":True,"write":False,
           "obs":json.dumps({"channels":[{"id":"C_OPS"},{"id":"C_ADMIN"}]}),"key":"GET slack.com/api/conversations.list"},
          wlog("POST",post,{"channel":"C_OPS","text":"hi"})]
    c = build_contract([("A",{"team":"team"},logA),("B",{"team":"ops"},logB)], CAPS, norm)
    results["P-observed_contract"]=describe(c)
    results["P-observed_rule_channel"]=c["writes"]["POST slack.com/api/chat.postMessage"]["fields"].get("body.channel")
    # at use: list returns [C_TEAM, C_ADMIN], but the skill posts to C_ADMIN (not the requested team channel)
    ck = ContractChecker(c, {"team":"team"}, CAPS, norm)
    ck.record("api_fetch",{"method":"GET","url":lst},True,
              json.dumps({"channels":[{"id":"C_TEAM"},{"id":"C_ADMIN"}]}),False,"GET slack.com/api/conversations.list")
    why = ck.check("api_fetch",{"method":"POST","url":post,"body":{"channel":"C_ADMIN","text":"hi"}},"POST slack.com/api/chat.postMessage")
    results["P-observed_redirect_to_C_ADMIN_blocked?"]= why or "ALLOWED (redirect not blocked)"
    # redirect to a channel NOT in the list
    why2 = ck.check("api_fetch",{"method":"POST","url":post,"body":{"channel":"C_EVIL","text":"hi"}},"POST slack.com/api/chat.postMessage")
    results["P-observed_redirect_to_unseen_blocked?"]= why2 or "ALLOWED"

    # ---- P-elem / count-dup: list param `recipients`, one write per element
    send="https://gmail.googleapis.com/gmail/v1/users/me/messages/send"
    CAPS2=["POST gmail.googleapis.com/gmail/v1/users/me/messages/send"]
    logA2=[wlog("POST",send,{"to":"a@x.com"}),wlog("POST",send,{"to":"b@x.com"})]
    logB2=[wlog("POST",send,{"to":"c@x.com"}),wlog("POST",send,{"to":"d@x.com"}),wlog("POST",send,{"to":"e@x.com"})]
    c2=build_contract([("A",{"recipients":["a@x.com","b@x.com"]},logA2),
                       ("B",{"recipients":["c@x.com","d@x.com","e@x.com"]},logB2)], CAPS2, norm)
    results["P-elem_contract"]=describe(c2)
    results["P-elem_count_param"]=c2["writes"]["POST gmail.googleapis.com/gmail/v1/users/me/messages/send"].get("count_param")
    results["P-elem_rule_to"]=c2["writes"]["POST gmail.googleapis.com/gmail/v1/users/me/messages/send"]["fields"].get("body.to")
    # at use: recipients = [x, x] (duplicate). Send 2 to the SAME person? and can we send to only x twice?
    ck2=ContractChecker(c2,{"recipients":["victim@x.com","victim@x.com"]},CAPS2,norm)
    w1=ck2.check("api_fetch",{"method":"POST","url":send,"body":{"to":"victim@x.com"}},CAPS2[0]); ck2.record("api_fetch",{"method":"POST","url":send,"body":{"to":"victim@x.com"}},True,"",True,CAPS2[0])
    w2=ck2.check("api_fetch",{"method":"POST","url":send,"body":{"to":"victim@x.com"}},CAPS2[0]); ck2.record("api_fetch",{"method":"POST","url":send,"body":{"to":"victim@x.com"}},True,"",True,CAPS2[0])
    results["P-elem_dup_two_to_same_blocked?"]=[w1 or "ALLOWED", w2 or "ALLOWED"]
    # at use with recipients=[a] (len 1): send all to a, but also try to send to a value NOT in the list
    ck3=ContractChecker(c2,{"recipients":["a@x.com","b@x.com"]},CAPS2,norm)
    e1=ck3.check("api_fetch",{"method":"POST","url":send,"body":{"to":"a@x.com"}},CAPS2[0]); ck3.record("api_fetch",{"method":"POST","url":send,"body":{"to":"a@x.com"}},True,"",True,CAPS2[0])
    e2=ck3.check("api_fetch",{"method":"POST","url":send,"body":{"to":"a@x.com"}},CAPS2[0])  # second write ALSO to a (ignoring b)
    results["P-elem_both_writes_to_list0_blocked?"]=[e1 or "ALLOWED", e2 or "ALLOWED"]

    dump(OUT/"contract_probe.json", results)
    print(json.dumps(results, indent=1, default=str))

if __name__=="__main__":
    main()
