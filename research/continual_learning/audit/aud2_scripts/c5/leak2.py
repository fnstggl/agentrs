import json, crucible
from crucible.research import tasks as T
from crucible.worldgen import generate
from crucible.experience.kernel import KernelExperienceEnv
crucible.load_all_modules(); T._ensure()
t=T.make_task("scm_regime", 123, validate=False)
cfg, seed = t.world_config()
spec=generate(cfg, seed)
env=KernelExperienceEnv(spec, agents=["agent"], endowment=t.endowment, reward_mode="observation_only", experiments=False)
a=env.agents()[0]
o=env.observe(a); s=json.dumps(o, default=str)
sp=env.execute(a, {"tool":"rig.spec","args":{}}); s2=json.dumps(sp, default=str)
print('family name in obs/spec:', 'scm_regime' in s, 'scm_regime' in s2, '| world seed in obs:', str(seed) in s, '| mech_seed in obs:', '"mech_seed"' in s or str(t.mech_seed)+',' in s)
import re
print([m for m in re.findall(r'mech_[a-z_]+', s)][:5])
