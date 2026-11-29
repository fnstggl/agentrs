p='src/cam_live/eval/competence.py'
s=open(p).read()
old=("    objective (the previous objective's channels / settings do not carry over). The authorization policy is the\n"
     "    rehearsal's (loopback not owned: navigation allowed, input on a page and every Discord write queued for\n"
     "    approval); the staging token is a run-time random string stored through ``harness.credentials``.\"\"\"")
assert old in s
new=("    objective (the previous objective's channels / settings do not carry over). The authorization policy is the\n"
     "    rehearsal's ``staging_policy``, which mirrors the deployment (AU, 2e45f8b8): the neutral web is a non-owned site\n"
     "    (navigation allowed, input on a page unavailable), and the staging guild is managed as the live guild under the\n"
     "    standing profile ``owned-infrastructure-1`` - routine writes execute against the staging Discord with the live\n"
     "    rate limits, floors and unavailable list; nothing is queued and nothing waits for an operator. The staging\n"
     "    token is a run-time random string stored through ``harness.credentials``.\"\"\"")
s=s.replace(old,new,1)
old="        gpu_cycle.attach(rt, lease)\n"
assert old in s
new=("        # AU (dae13ef3): while the lease is not held for long, the agent's modules - for arm A the frozen generator,\n"
     "        # found through the proposer - leave the GPU and come back exactly (runtime.gpu_offload, default on)\n"
     "        offload = gpu_cycle.offload_settings(getattr(agent, \"cfg\", None)) if hasattr(gpu_cycle, \"offload_settings\") \\\n"
     "            else {}\n"
     "        gpu_cycle.attach(rt, lease, **offload)\n")
s=s.replace(old,new,1)
open(p,'w').write(s)
print("ok")
