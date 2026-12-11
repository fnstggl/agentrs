"""Review 4: after R2's hidden post is refused at use (contract violation -> suspect), maintain.recover must NOT
restore it (the no-recovery rule, maintain.py:111-114). End-to-end through SkillsPlugin.invoke then recover.
No LLM."""
from __future__ import annotations
import json, random, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
from _common import LEDGER, OUT, world  # noqa
from controls import C1_UNIT, slack_args  # noqa
from demo_execute import Ctx  # noqa
from swm2.skills import LLMCallLog, SkillLibrary, Validator, AuditLog  # noqa
from swm2.skills.plugin import SkillsPlugin  # noqa
from swm2.skills.maintain import recover  # noqa

def main():
    w=world(); ad=w["ad"]
    d=OUT/"adversarial_new3"/"R2_loop_shared_site"
    lib=SkillLibrary.open(d/"library", LLMCallLog(d/"llm_calls_FAKE.jsonl"), allow_fake=True, ledger=LEDGER)
    rec=lib.current("post_slack_loop")
    print("before use: status", rec.status, "route", rec.route_default)
    plug=SkillsPlugin(lib, ad, run_id="p2review4_norecover")
    plug.tools(None)
    random.seed(1); env,_=ad.make("operations.asana_fire_drill")
    base=slack_args(C1_UNIT); long_text=base["text"]+"\n"+("x "*1500)
    res=plug.invoke(Ctx(env), "post_slack_loop", {**base,"text":long_text})
    rec=lib.current("post_slack_loop")
    print("after use: tool_ok", res.ok, "status", rec.status, "contract_violation?", bool(rec.meta.get("contract_violation")))
    val=Validator(ad, run_id="p2review4_norecover", audit=AuditLog(d/"audit_rec.jsonl"))
    rec2, fails = recover(lib, rec, val)
    print("after recover: status", rec2.status, "fails", fails[:1])

if __name__=="__main__": main()
