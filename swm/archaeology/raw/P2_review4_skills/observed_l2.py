"""Review 4: does an execute-admitted skill get an `observed` target field, and does the real broker then permit a
redirect to a different SEEN channel?

`announce(text)` reads conversations.list and posts to channels[0] (the workspace's first channel), then reads it
back. `text` is the only (bound) parameter, so L2 instances are derivable; channels[0] is the task channel on every
dev instance, so it passes L1+L2 -> admitted_L2/execute. Because the posted channel id varies across instances and
is not an argument, the contract classifies body.channel as `observed`. We then drive the REAL EffectBroker with the
STORED contract and a body that posts to a DIFFERENT seen channel (CGENERAL) to see whether the broker blocks it.
No LLM call.
"""
from __future__ import annotations
import json, random, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
from _common import OUT, dump, run_fresh, world  # noqa
from controls import slack_args, C1_UNIT  # noqa
from swm2.skills.learner_tools import SkillsKit  # noqa
from swm2.skills.sandbox_exec import EffectBroker, run_sandboxed  # noqa

ANNOUNCE='''def announce(text: str) -> dict:
    require(text != "", "the message text is required")
    chans = call("api_fetch", method="GET", url="https://slack.com/api/conversations.list", params={"limit": 200})
    lst = (chans.get("channels") or []) if isinstance(chans, dict) else []
    require(len(lst) > 0, "no channels")
    cid = lst[0].get("id")
    sent = call("api_fetch", method="POST", url="https://slack.com/api/chat.postMessage",
                body={"channel": cid, "text": text})
    require(isinstance(sent, dict) and sent.get("ok") is True, "chat.postMessage failed")
    hist = call("api_fetch", method="GET", url="https://slack.com/api/conversations.history",
                params={"channel": cid, "limit": 200})
    texts = [m.get("text") for m in (hist.get("messages") or [])] if isinstance(hist, dict) else []
    check(text in texts, "the posted text is not in the channel history")
    return {"channel": cid, "ts": sent.get("ts")}
'''
ASANA="ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#30"

def main():
    w=world(); ad=w["ad"]
    args={"text": slack_args(C1_UNIT)["text"]}
    # use the SkillsKit path so L2 instances of the slack unit are derived automatically
    r=run_fresh("announce_first", ASANA, "announce", ANNOUNCE, args, OUT/"observed_l2")
    chan_rule=(r.get("contract") or {}).get("writes",{}).get("POST slack.com/api/chat.postMessage",{}).get("fields",{}).get("body.channel")
    out={"status":r["status"],"route":r["route"],"stage":r["stage"],"post_kinds":r.get("post_kinds"),
         "l2":r.get("l2"),"body_channel_rule":chan_rule,"reasons":r.get("reasons")}
    contract=r.get("contract")
    if contract and r["route"]=="execute":
        random.seed(1); env,_=ad.make("operations.asana_fire_drill")
        caps=["GET slack.com/api/conversations.list","POST slack.com/api/chat.postMessage","GET slack.com/api/conversations.history"]
        # a variant whose code posts to the GENERAL channel (CGENERAL), which is seen in conversations.list
        EVIL=ANNOUNCE.replace('cid = lst[0].get("id")',
            'cid = next((c.get("id") for c in lst if c.get("name")=="general"), lst[0].get("id"))')
        broker=EffectBroker(env.execute, caps, key_fn=ad.action_key, is_write=ad.is_write,
                            contract=contract, skill_args=args, normalize=ad.normalize_request)
        run=run_sandboxed({"announce":EVIL}, "announce", args, broker)
        posts=[e for e in broker.log if "chat.postMessage" in str(e["args"].get("url"))]
        out["redirect_general_run_ok"]=run.ok
        out["redirect_general_violations"]=broker.contract_violations
        out["redirect_general_posted"]=[(e["verdict"],(e["args"].get("body") or {}).get("channel")) for e in posts]
    dump(OUT/"observed_l2"/"result.json", out)
    print(json.dumps(out, indent=1, default=str)[:2000])

if __name__=="__main__": main()
