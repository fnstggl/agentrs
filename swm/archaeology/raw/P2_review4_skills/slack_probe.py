"""Review 4: can a slack dev instance return >=2 channel ids from a pre-write read (for an `observed` target)?
Counts/ids only (dev instances); no task-file content printed. No LLM."""
from __future__ import annotations
import json, random, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
from _common import OUT, dump, world  # noqa
from swm2.skills.learner_tools import SkillsKit  # noqa

def main():
    w=world(); ad=w["ad"]
    kit=SkillsKit(None, ad, None, None, None, traces=w["store"], learner_run="x")
    # slack units
    units=[u for u in kit.units() if u.key=="slack.chat.postMessage|channel,text"]
    insts=sorted({u.instance_ref for u in units})
    rows=[]
    for inst in insts:
        random.seed(1)
        env,_=ad.make(inst)
        out={"inst":inst}
        for url in ("https://slack.com/api/conversations.list",
                    "https://slack.com/api/users.list"):
            try:
                ok,obs=env.execute("api_fetch",{"method":"GET","url":url,"params":{"limit":200}})
                j=obs if isinstance(obs,(dict,list)) else json.loads(obs)
                chans=j.get("channels") if isinstance(j,dict) else None
                members=j.get("members") if isinstance(j,dict) else None
                out[url.split("/")[-1]]={"ok":bool(ok),
                    "n_channels":len(chans) if isinstance(chans,list) else None,
                    "channel_ids":[c.get("id") for c in chans][:6] if isinstance(chans,list) else None,
                    "n_members":len(members) if isinstance(members,list) else None,
                    "err": (j.get("error") if isinstance(j,dict) else None)}
            except Exception as e:
                out[url.split("/")[-1]]={"exc":str(e)[:120]}
        # the target channel of this instance's post:
        post_units=[u for u in units if u.instance_ref==inst]
        out["post_channels"]=sorted({u.request["body"]["channel"] for u in post_units})
        rows.append(out); print(json.dumps(out,default=str)[:400],flush=True)
    dump(OUT/"slack_probe.json", rows)

if __name__=="__main__": main()
