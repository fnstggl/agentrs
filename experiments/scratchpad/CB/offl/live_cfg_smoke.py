"""CPU smoke: the ornith_live configuration (consequence head + refresher, calibrated_residual, native proposer,
information settings) builds and decides on a tiny random qwen3_5 checkpoint through eval.competence's arm config."""
import os, sys, tempfile, shutil, dataclasses, torch
sys.path.insert(0, "/workspace/camlive/cam_live/tests/integration")
from transformers import AutoConfig, Qwen3_5ForConditionalGeneration
ORN = "/workspace/.hf_home/hub/models--ornith-ai--Ornith-1.5-9B/snapshots/489cb97981b8654bcfcf30ce1f94ed1b62e07b53"
d = tempfile.mkdtemp()
cfg = AutoConfig.from_pretrained(ORN, local_files_only=True)
t = cfg.text_config
t.hidden_size, t.intermediate_size, t.num_hidden_layers = 64, 128, 4
t.layer_types = ["linear_attention"] * 3 + ["full_attention"]
t.num_attention_heads, t.num_key_value_heads, t.head_dim = 4, 2, 16
t.linear_num_key_heads, t.linear_num_value_heads, t.linear_key_head_dim, t.linear_value_head_dim = 2, 4, 16, 16
v = cfg.vision_config
v.depth, v.hidden_size, v.intermediate_size, v.num_heads, v.out_hidden_size = 1, 32, 64, 2, 64
torch.manual_seed(0)
Qwen3_5ForConditionalGeneration(cfg).save_pretrained(d)
for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt"):
    if os.path.exists(os.path.join(ORN, f)):
        shutil.copy(os.path.join(ORN, f), d)
from cam_live.eval import competence as C
from cam_live.contracts import SimClock
from cam_live.diagnostics.world import LabVerifier, LabWorld, lab_task
from int_helpers import DriverState, drive, lab_config
c = C.arm_config("C", 0, config="/workspace/camlive/cam_live/configs/ornith_live.yaml",
                 sets=["agent.proposer_samples=1", "agent.proposer_max_new_tokens=24", "agent.prior_max_tokens=32"])
c.device = "cpu"
c.backbone = dataclasses.replace(c.backbone, name=d, revision="", lora_rank=2, grad_checkpoint=False, max_text_tokens=48)
c.core = c.core.apply_scale("debug")
clock = SimClock()
agent = C.build_arm("C", c, tempfile.mkdtemp(), clock)
print("backbone", type(agent.model.backbone).__name__, "heads", sorted(agent.model.heads.keys()))
world = LabWorld(lab_config(300, target=30), clock)
ver = LabVerifier(world)
agent.attach_verifier(ver)
task = lab_task(world, "smoke_0")
agent.set_objective(task)
drive(agent, world, clock, ver, DriverState(), 3)
recs = [r for r in agent.store.trajectory(task.objective_id) if r.decision is not None]
print("decisions", len(recs), [r.decision.exploration for r in recs], "prior_errors", agent.counters.get("prior_errors"))
print("generation formats", [(r.decision.diagnostics.get("generation") or {}).get("format") for r in recs])
print("consequence refresher", getattr(getattr(agent, "consequence_refresher", None), "stats", None))
agent.close()
