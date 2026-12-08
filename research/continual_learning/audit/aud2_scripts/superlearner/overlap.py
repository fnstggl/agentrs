import sys
sys.path.insert(0, "/workspace/agentrs-wt-clr/superlearner/src")
from superlearner.world.tasks import task_list
from superlearner.continual.verify import verify_lists
v = verify_lists()
vk = {}
for L in v:
    for t in L["tasks"]:
        vk[(t["family"], t["world_family"], t["seed"], t["level"], t["start"])] = L["name"]
phases = [['found/0/scratch', 'list/0/deployed'], ['fund/0/scratch', 'deploy/0/coded'], ['service/0/listed', 'repair/0/scratch']]
fams = ['tiny', 'bazaar', 'entrenched_incumbents']
tot = 0
for j, arms in enumerate(phases):
    part = task_list(arms, fams, 6 * len(arms), "select", 30000 + 300 * j)
    hits = [(s.family, s.world_family, s.seed) for s in part if (s.family, s.world_family, s.seed, s.level, s.start) in vk]
    tot += len(hits)
    print("phase", j, "n", len(part), "overlap", len(hits), hits)
print("verify sizes", [len(L["tasks"]) for L in v], "total overlap", tot)
