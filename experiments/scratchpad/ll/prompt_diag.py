"""LL diagnosis: decision-0 proposer prompt of a fresh agent vs a weights-mode warm start (same seed, same salt)."""
import difflib, json, os, sys, shutil, warnings
warnings.simplefilter("ignore")
sys.path.insert(0, "/workspace/camlive/cam_live/tests/integration")
import torch
from int_helpers import DriverState, agent_config, drive, lab_config
from cam_live.agent import CamLiveAgent
from cam_live.contracts import SimClock
from cam_live.diagnostics.world import LabVerifier, LabWorld, lab_task

ROOT = "/workspace/camlive/runs/cam_live/ll/prompt_diag"
shutil.rmtree(ROOT, ignore_errors=True)


def agent(name, **kw):
    clock = SimClock()
    world = LabWorld(lab_config(3), clock)
    a = CamLiveAgent(agent_config(0, use_backbone=True, planner=False, keep_prompts=True, id_salt="pair", **kw),
                     f"{ROOT}/{name}", clock=clock)
    a.attach_verifier(LabVerifier(world))
    a.set_objective(lab_task(world, "obj_pair"))
    return a, world, clock


src, w, c = agent("src")
drive(src, w, c, LabVerifier(w), DriverState(), 8)
with torch.no_grad():                                 # a learned policy head that ranks tools differently
    for p in src.model.head("predict_policy").parameters():
        p.add_(torch.randn_like(p) * 0.5)
src.save(f"{ROOT}/ckpt")
src.close()


def prompt0(a, world):
    a.ingest(list(world.observe()))
    a.propose(world.discover_tools(), 8)
    st = a.last["proposal"]["stats"]
    return st["prompt_text"], st["prompt_tools"], st.get("inputs_sha256")


f, wf, _ = agent("fresh")
e, we, _ = agent("warm")
e.init_from(f"{ROOT}/ckpt", "weights")
pf, tf, hf = prompt0(f, wf)
pe, te, he = prompt0(e, we)
print("chars", len(pf), len(pe), "same prompt:", pf == pe, "| inputs_sha256 equal:", hf == he)
print("tool order fresh:", tf)
print("tool order warm: ", te)
print("same tool set:", sorted(tf) == sorted(te))
for ln in difflib.unified_diff(pf.split("\n"), pe.split("\n"), lineterm="", n=0):
    print(ln[:200])
