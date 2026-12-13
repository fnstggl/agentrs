"""Team I: render what MWM's acting host and learner see, offline (no LLM, no bwrap).
Synthetic world-model content below is written by Team I for illustration, NOT from a hermit run."""
import json, shutil, sys
from pathlib import Path

HERMIT = Path("/home/user/swm_ext/hermit")
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
AD = OUT / "adapter"; EV = OUT / "evidence"
if AD.exists(): shutil.rmtree(AD)
if EV.exists(): shutil.rmtree(EV)
shutil.copytree(HERMIT / "hermit/adapter/templates/mwm", AD)

from hermit.agent.evolver.methods.mwm.evidence import servelearnbench as ev
from hermit.agent.evolver.methods.mwm import deployment as dep
SLB_MWM = HERMIT / "examples/servelearnbench/utils/benchmark/task-info/mwm"

# --- a synthetic serving record in the native SLB evidence layout
trace = [{"kind": "tool", "name": "find_user_id_by_name_zip", "args": {"first_name": "A", "last_name": "B", "zip": "1"},
          "obs": "user_a_1", "reasoning": "authenticate first"},
         {"kind": "tool", "name": "return_delivered_order_items", "args": {"order_id": "#W1", "item_ids": ["9"],
          "payment_method_id": "credit_card_1", "reason": "no longer needed"}, "obs": "ok"},
         {"kind": "finish", "args": {}}]
ev.write_readme(EV, (SLB_MWM / "contract/env_evidence.md").read_text())
rec = ev.episode_record(17, 17, 2, "Current timestamp: 15\n\nCustomer: A B (zip 1) writes: \"return item 9 to my card\"",
                        1.0, trace, "retail")
raw = ev.write_raw(EV, rec)
entry = ev.entry(rec, raw)

# --- synthetic learned content (Team I illustration)
(AD / "memory/refund-destination.md").write_text(
    "last_confirmed_t: 17\nscope: return requests where the customer names the original card; NOT exchanges\n"
    "derived_from: e17\nbrief: Refunds to the original card were accepted at t=17 although the policy doc says gift card only\n"
    "open: whether original-card refunds hold for split payments — settled by a split-paid return\n\n"
    "Observed: e17 returned to credit_card_1 and scored 1. Document says gift card only (docs/policy/returns).\n"
    "held t=17..17\n")
(AD / "examples/e17.md").write_text(
    "input: return item 9 to my card\noutcome: reward 1\nlast_confirmed_t: 17\nscope: single-payment return\n"
    "derived_from: self (this IS the record)\n\nDecisive: refund to original card accepted\n"
    "Skeleton: find_user_id_by_name_zip -> return_delivered_order_items(payment_method_id=card)\nFeedback: Score 100/100\n")
(AD / "meta/cases/01-split-refund.md").write_text("Open: split-paid returns to original card? candidates: split / reject.\n")
(AD / "consumption/brief.md").write_text(
    "# Environment briefing\n\n- [refund-destination] t=17: original-card refunds accepted for a single-payment return (e17); "
    "split-paid case untested.\n")

# --- host package and wm calls (what the acting agent sees)
from hermit.adapter.loader import Adapter
from hermit.adapter.resources import EvidenceStore
res = {"deployment": dep.host_settings(SLB_MWM), "evidence": EvidenceStore(EV)}
loaded = Adapter(AD, res)
iface = loaded._module("interface.py")
pkg = iface.context(_resources=loaded.resources)
(OUT / "host_package.txt").write_text(pkg)
calls = {}
for name, args in [("memory", {"id": "refund-destination"}), ("recall", {"address": "e17"}),
                   ("trace", {"address": "e17"}), ("search", {"query": "gift card"}),
                   ("read", {"path": "/world-model/meta/cases/"}), ("read", {"path": "/evidence/README.md"}),
                   ("run", {"code": "result = 1+1"}), ("list", {})]:
    calls[f"{name} {json.dumps(args)}"] = iface.wm(name, args, _resources=loaded.resources)
(OUT / "wm_calls.json").write_text(json.dumps(calls, indent=1))

# --- learner side: maintenance + contract + review prompt for block 2 (what the Codex/Claude learner reads)
import importlib.util
spec = importlib.util.spec_from_file_location("mwm_prompt", HERMIT / "hermit/agent/evolver/methods/mwm/prompt.py")
prompt = importlib.util.module_from_spec(spec); spec.loader.exec_module(prompt)
sess = OUT / "session"
if sess.exists(): shutil.rmtree(sess)
(sess / "control").mkdir(parents=True); shutil.copytree(SLB_MWM, sess / "deployment")
state = prompt.prepare_session(AD, sess, block=2, tick=24)
goal = f"This block covers cases 13-24; the current tick is 24.\n\n" + "=" * 70 + "\n" + entry + "\n" + "=" * 70
text = prompt.build_prompt(AD, EV, goal, notes="", session=sess)
(OUT / "learner_prompt.txt").write_text(text)
shutil.copy(AD / "CONTRACT.md", OUT / "CONTRACT_rendered_slb.md")
(OUT / "maintenance_state.json").write_text(json.dumps(state, indent=1))
print("package chars", len(pkg), "| learner prompt chars", len(text), "| contract chars", len((AD / "CONTRACT.md").read_text()))
print("advice:", state.get("advice"))
