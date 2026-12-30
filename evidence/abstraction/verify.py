import numpy as np
from induced import *
from discover import discover
from lessons import donors
from lab.integer_batch import run

report=discover(donors())
ps=graphs(invent(report))
print('program count',len(ps),'equals complete fixed class',set(ps)==set(frozen()))
assert len(ps)==144
# No evaluation source here. Random direct tests include ties and extremes.
xs=[np.zeros((16,4),int),np.full((16,4),7,int)]+offers(np.random.default_rng(721),4,16,16)
prefix=[x[:i] for x in xs for i in range(1,17)]
s,_=values(prefix,ps)
for j,p in enumerate(ps):
    vm=Program.load(machine(p).dump())
    assert np.array_equal(run(vm,list(map(encode,xs))).flatten(),s[j])
    assert all(vm.run(encode(x))==s[j,16*i:16*i+16].tolist() for i,x in enumerate(xs))
print('both interpreters agree on',s.size,'prefix decisions')
print('max nodes',max(len(machine(p).ops) for p in ps))
print('remove first lesson',len(graphs(invent(report,0))))
