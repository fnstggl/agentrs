"""Fresh D01 process. No buyer, training or environment imports."""
import sys
import json
from pathlib import Path
from hashlib import sha256
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lab.graph import Program,check


def grade(raw,paid,goals):
    vm=Program.load(raw)
    check(vm.dump()==raw and len(vm.initial)==8 and len(vm.ops)<=180)
    counts=[[0,0],[0,0]]
    for word,answers in paid:
        predictions=vm.run(word)
        for i,y in zip((1,3),answers,strict=True):
            counts[predictions[i]][y]+=1
    head=[int(b>a) for a,b in counts]
    bits=sum(head[vm.run(w)[-1]]<<i for i,w in enumerate(goals))
    steps=len(vm.ops)*(sum(map(len,goals))+len(paid)*4)
    return [sha256(raw.encode()).hexdigest(),head,bits,steps]


if __name__=='__main__':
    artifacts,data,queries=json.load(sys.stdin)
    print(json.dumps({k:grade(raw,data,queries) for k,raw in artifacts.items()}))
