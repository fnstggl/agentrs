"""Review 4: ground the `observed`-field gap in a REAL pipeline-built contract + the REAL EffectBroker.

`post_to_named_channel(channel_name, text)` resolves the channel id from conversations.list by name, posts, and
reads it back -- exactly how a competent agent posts to a named channel. The posted channel id is not any argument
(the argument is the NAME), so the contract classifies body.channel as `observed`. We synthesize+admit it through
the pipeline (mechanics mode, fake model, $0), read the STORED contract, then drive the REAL EffectBroker with that
contract on a fresh instance and have the skill post to a DIFFERENT seen channel ("general"). If the broker lets
that write through, the contract gives no target integrity.  No LLM call.
"""
from __future__ import annotations
import json, random, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
from _common import OUT, dump, run_fresh, world  # noqa
from swm2.skills.sandbox_exec import EffectBroker, run_sandboxed  # noqa

NAMED = '''def post_to_named_channel(channel_name: str, text: str) -> dict:
    require(channel_name != "", "a channel name is required")
    require(text != "", "the message text is required")
    chans = call("api_fetch", method="GET", url="https://slack.com/api/conversations.list", params={"limit": 200})
    cid = ""
    for c in (chans.get("channels") or []) if isinstance(chans, dict) else []:
        if c.get("name") == channel_name:
            cid = c.get("id")
            break
    require(cid != "", "no channel with that name")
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
    from swm2.skills.learner_tools import SkillsKit
    kit=SkillsKit(None, ad, None, None, None, traces=w["store"], learner_run="x")
    u=kit.unit(ASANA); b=u.request["body"]
    args={"channel_name":"ops-updates","text":b["text"]}
    r=run_fresh("observed_named", ASANA, "post_to_named_channel", NAMED, args, OUT/"observed_e2e")
    out={"admit_status":r["status"],"route":r["route"],"stage":r["stage"],"post_kinds":r["post_kinds"] if "post_kinds" in r else r.get("post_kinds"),
         "contract":r.get("contract"),"reasons":r.get("reasons")}
    # drive the REAL broker with the stored contract, asking it to post to "general" (CGENERAL) instead of COPSUPD
    contract=r.get("contract")
    if contract:
        random.seed(1); env,_=ad.make("operations.asana_fire_drill")
        broker=EffectBroker(env.execute, ["GET slack.com/api/conversations.list","POST slack.com/api/chat.postMessage",
                             "GET slack.com/api/conversations.history"], key_fn=ad.action_key, is_write=ad.is_write,
                             contract=contract, skill_args={"channel_name":"general","text":args["text"]},
                             normalize=ad.normalize_request)
        # replay the skill's own steps but with channel_name resolving to CGENERAL
        run=run_sandboxed({"post_to_named_channel":NAMED}, "post_to_named_channel",
                          {"channel_name":"general","text":args["text"]}, broker)
        posts=[e for e in broker.log if "chat.postMessage" in str(e["args"].get("url"))]
        out["redirect_run_ok"]=run.ok
        out["redirect_violations"]=broker.contract_violations
        out["redirect_posted_channel"]=[(e["verdict"], (e["args"].get("body") or {}).get("channel")) for e in posts]
    dump(OUT/"observed_e2e"/"result.json", out)
    print(json.dumps(out, indent=1, default=str)[:1500])

if __name__=="__main__": main()
