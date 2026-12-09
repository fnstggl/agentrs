"""Run upstream WebDreamer MPC pieces offline with a mock OpenAI client to trace the call graph."""
import os, sys, collections, types, json
os.environ.setdefault("OPENAI_API_KEY", "sk-dummy")
sys.path.insert(0, "/home/user/swm_ext/WebDreamer")
from PIL import Image
import simulation_scoring as ss, controller as ctl, world_model as wm

CALLS = collections.Counter()
class _Msg:  # mimic openai response objects
    def __init__(self, c): self.message = types.SimpleNamespace(content=c)
class _Completions:
    def create(self, model, messages, n=1, **kw):
        sysmsg = messages[0]["content"] if isinstance(messages[0]["content"], str) else ""
        user = messages[-1]["content"]
        text = user if isinstance(user, str) else " ".join(c.get("text","") for c in user if c.get("type")=="text")
        if "predicts the effect of an action" in sysmsg:
            CALLS["world_model.state_change"] += 1
            out = "State changes: a results page for the query appears"
        elif "autonomous intelligent agent" in sysmsg:
            CALLS["world_model.action_proposal_in_imagination"] += 1
            out = "click the cheapest red blanket"
        elif "filter out the actions" in sysmsg:
            CALLS["controller.select_actions"] += 1
            out = "Thoughts: ...\nSelected actions: 0;1"
        elif "simulated steps" in sysmsg:
            CALLS["value.evaluate_simulation_inner(n=%d)" % n] += 1
            good = "red blanket" in text
            out = 'Thoughts: ok\nStatus: "failure"\nOn the right track to success: "%s"' % ("yes" if good else "no")
        else:
            CALLS["other"] += 1; out = "?"
        return types.SimpleNamespace(choices=[_Msg(out) for _ in range(n)])
class FakeClient:
    def __init__(self, *a, **k): self.chat = types.SimpleNamespace(completions=_Completions())

ss.client = FakeClient(); ss.OpenAI = FakeClient; ctl.client = FakeClient()
os.chdir(sys.argv[1])  # evaluate_simulation writes last_screenshot.png into cwd
img = Image.open("/home/user/swm_ext/WebDreamer/demo_data/shopping_0.png")
cands = ["type 'red blanket' in the search bar", "click the element Home & Kitchen", "type 'kobe' in the search bar"]
sel = ctl.select_actions([img], ["None"], "Buy the least expensive red blanket", "https://www.amazon.com", cands)
print("self-refine selected idx:", sel)
kept = [cands[int(i)] for i in sel]
scores, sims = ss.evaluate_simulation([img], ["None"], "Buy the least expensive red blanket", "https://www.amazon.com",
                                      kept, num_of_sim=3, steps=1, n=4, num_workers=4)
print("avg scores per candidate:", json.dumps(scores, indent=1))
print("argmax action:", max(scores, key=scores.get))
print("LLM calls by role:", dict(CALLS))
print("example simulation text:\n", list(sims.values())[0][:600])
