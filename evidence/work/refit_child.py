"""Isolated D06 deployment. Input is exactly one serialized D01 graph,
paid rows for a single cap and unlabeled words. No proposed labels or cache.
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab.graph import Program, check


def deploy(raw, rows, test):
    vm = Program.load(raw)
    check(vm.dump() == raw and len(rows) in (16,32))
    count = [[0,0],[0,0]]
    for word, y in rows:
        count[vm.run(word)[-1]][y] += 1
    head = [int(b>a) for a,b in count]
    outputs = [head[vm.run(word)[-1]] for word in test]
    return dict(graph=hashlib.sha256(raw.encode()).hexdigest(),count=count,head=head,
                bits=sum(z << i for i,z in enumerate(outputs)),
                steps=len(vm.ops)*sum(map(len,test+[w for w,_ in rows])))


if __name__ == '__main__':
    print(json.dumps(deploy(*json.load(sys.stdin))))
