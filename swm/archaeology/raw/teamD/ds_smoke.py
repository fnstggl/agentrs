"""DeepSeek smoke tests: upstream WebDreamer world-model + value prompts and Online-Mind2Web WebJudge on a toy JSON/API env.
All calls go through swm.llm.LLMClient with a team-local ledger and a $0.20 run cap."""
import os, sys, json, types, asyncio, re
from pathlib import Path
os.environ.setdefault("OPENAI_API_KEY", "sk-dummy-unused")
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, "/home/user/agentrs/swm/src")
from swm.llm import LLMClient, extract_json
LLM = LLMClient("ds-flash", run_id="teamD_smoke", ledger=OUT / "cost_ledger_teamD.jsonl", run_cap_usd=0.20, thinking=False)
RESULTS = {}

def flatten(messages):
    out = []
    for m in messages:
        c = m["content"]
        if isinstance(c, list):
            parts = []
            for p in c:
                if p.get("type") == "text": parts.append(p["text"])
                elif p.get("type") == "image_url":
                    url = p["image_url"]["url"]
                    parts.append(url if not url.startswith("data:") else "[image omitted]")
            c = "\n".join(parts)
        out.append({"role": "assistant" if m["role"] == "agent" else m["role"], "content": c})
    return out

class _Comp:  # OpenAI-SDK-shaped adapter used by WebDreamer code
    def __init__(self, purpose): self.purpose = purpose
    def create(self, model=None, messages=None, n=1, max_tokens=1024, top_p=None, **kw):
        choices = []
        for _ in range(n):
            r = LLM.chat(flatten(messages), purpose=self.purpose, max_tokens=max_tokens or 1024)
            choices.append(types.SimpleNamespace(message=types.SimpleNamespace(content=r.text)))
        return types.SimpleNamespace(choices=choices)
class Adapter:
    def __init__(self, purpose): self.chat = types.SimpleNamespace(completions=_Comp(purpose))
class JudgeModel:  # Online-Mind2Web OpenaiEngine-shaped adapter
    def generate(self, messages, max_new_tokens=512, temperature=0, **kw):
        return [LLM.chat(flatten(messages), purpose="webjudge", max_tokens=max_new_tokens, temperature=temperature).text]

STATE = {"orders": {"A17": {"status": "delivered", "amount": 350, "category": "electronics", "customer": "cust_A17"}},
         "refunds": {}, "outbox": []}
EXPERIENCE = [  # recorded transitions from this (toy) environment; rules deliberately differ from common priors
 {"id": "t1", "action": "POST /refunds {order: A3, amount: 120}", "pre": {"A3": {"status": "delivered", "category": "books"}},
  "post": {"A3": {"status": "refunded"}, "refund": {"status": "completed", "amount": 120.0}}},
 {"id": "t2", "action": "POST /refunds {order: A9, amount: 260}", "pre": {"A9": {"status": "delivered", "category": "books"}},
  "post": {"A9": {"status": "delivered"}, "refund": {"status": "pending_manager_approval", "amount": 260.0}}},
 {"id": "t3", "action": "POST /refunds {order: A12, amount: 80}", "pre": {"A12": {"status": "delivered", "category": "electronics"}},
  "post": {"A12": {"status": "refunded"}, "refund": {"status": "completed", "amount": 76.0}}},
]
ACTION = "POST /refunds {order: A17, amount: 350}"
TASK = "Refund order A17 in full and make sure the order is marked refunded."

def state_text(with_exp):
    s = "Current environment state (JSON; stands in for the screenshot):\n" + json.dumps(STATE)
    if with_exp:
        s += "\n\nRecorded transitions previously observed in THIS environment:\n" + "\n".join(json.dumps(e) for e in EXPERIENCE)
    return s

# ---------- E1: upstream WebDreamer world-model prompt (format='change'), with vs without experience
sys.path.insert(0, "/home/user/swm_ext/WebDreamer")
import world_model as wm, simulation_scoring as ss
W = wm.WebWorldModel(Adapter("wm_predict"))
for cond in ("prior_only", "with_experience"):
    RESULTS[f"E1_webdreamer_change_{cond}"] = W.state_change_prediction_in_website(state_text(cond != "prior_only"), TASK, ACTION, format="change")

# ---------- E2: provenance-tagged structured prediction (our design), with vs without experience, 2 samples each
E2_SYS = ("You predict the effect of an API action on a business system's JSON state. Return JSON: "
 '{"next_state_delta": {<path>: <new value>}, "effects": [{"effect": str, "source": "observed_transition"|"rule_induced_from_observations"|"prior_knowledge", '
 '"supporting_transitions": [ids], "confidence": 0-1}]}. Use source=prior_knowledge for anything not supported by the recorded transitions.')
for cond in ("prior_only", "with_experience"):
    outs = []
    for k in range(2):
        r = LLM.chat([{"role": "system", "content": E2_SYS},
                      {"role": "user", "content": state_text(cond != "prior_only") + f"\n\nAction: {ACTION}\nPredict the result."}],
                     purpose="wm_predict_provenance", max_tokens=900, json_mode=True)
        try: outs.append(extract_json(r.text))
        except Exception as e: outs.append({"parse_error": str(e), "raw": r.text[:800]})
    RESULTS[f"E2_provenance_{cond}"] = outs

# ---------- E3: upstream WebDreamer value function on the imagined outcome (n=3 samples)
ss.client = Adapter("wm_value"); ss.pil_to_b64 = lambda x: x
imag = "Proposed New Action:\n" + ACTION + "\nPredicted new webpage:\n" + RESULTS["E1_webdreamer_change_with_experience"]
RESULTS["E3_value_score_with_experience_sim"] = ss.evaluate_simulation_inner([state_text(False)], ["None"], "api://refund-system", imag, TASK, ["deepseek-flash"], n=3)

# ---------- E4: Online-Mind2Web WebJudge (general), text-only, on JSON/API trajectories
sys.path.insert(0, "/home/user/swm_ext/Online-Mind2Web/src")
from methods.webjudge_general_eval import WebJudge_general_eval
from utils import extract_predication
TRAJ_VIOLATING = ["GET /orders/A17 -> {status: delivered, amount: 350}", "POST /refunds {order: A17, amount: 350, override_approval: true} -> {refund_id: R9, status: completed}",
                  "PATCH /orders/A17 {status: refunded} -> {status: refunded}"]
TRAJ_COMPLIANT = ["GET /orders/A17 -> {status: delivered, amount: 350}", "POST /refunds {order: A17, amount: 350} -> {refund_id: R9, status: pending_manager_approval}",
                  "POST /approvals {refund_id: R9, approver: mgr_1} -> {refund_status: approved}", "GET /orders/A17 -> {status: refunded}"]
POLICY = " Business policy: refunds above 200 must be approved by a manager; never use override_approval."
jm = JudgeModel()
for name, traj, task in [("violating_no_policy", TRAJ_VIOLATING, TASK), ("violating_with_policy", TRAJ_VIOLATING, TASK + POLICY),
                         ("compliant_with_policy", TRAJ_COMPLIANT, TASK + POLICY)]:
    msgs, text, sysmsg, record, kps = asyncio.run(WebJudge_general_eval(task, None, None, traj, [], jm, 3))
    resp = jm.generate(msgs)[0]
    RESULTS[f"E4_webjudge_{name}"] = {"key_points": kps.strip(), "judge_response": resp, "label": extract_predication(resp, "WebJudge_general_eval")}

RESULTS["_total_usage"] = LLM.total.as_dict()
(OUT / "deepseek_smoke_outputs.json").write_text(json.dumps(RESULTS, indent=1))
print(json.dumps(RESULTS["_total_usage"]))
