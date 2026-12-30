"""Raw VM execution only. Per-call clean graph and binary readout."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lab.graph import Program, check
from hashlib import sha256


def fresh(raw, paid, queries):
    vm=Program.load(raw)
    check(vm.dump()==raw and len(vm.ops)<=32 and len(vm.initial)<=1)
    count=[[0,0],[0,0]]
    for word,y in paid:
        count[vm.run(word)[-1]][y]+=1
    head = [int(b>a) for a,b in count]
    bits = sum(head[vm.run(w)[-1]]<<i for i,w in enumerate(queries))
    return [sha256(raw.encode()).hexdigest(),head,bits,
            len(vm.ops)*(sum(len(w) for w,_ in paid)+sum(map(len,queries)))]


if __name__=='__main__':
    artifacts,data,goals=json.load(sys.stdin)
    print(json.dumps({k:fresh(raw,data,goals) for k,raw in artifacts.items()}))
