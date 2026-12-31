"""Streaming D01 lowering using only delay cells, affine and two-input min/max."""
from bookflow.compile import Emitter
from .port import valid
from .records import digest

LOW=[min(i//8,i%8)for i in range(64)]
HIGH=[max(i//8,i%8)for i in range(64)]


def emit(s):
    valid(s)
    e=Emitter()
    inputs=[e.node('input')]
    for _ in range(max(sum(s,[]))):
        cell=e.cell()
        e.write(cell,inputs[-1])
        inputs.append(e.read(cell))

    def middle(seq):
        # Compare adjacent entries, inserting each in an already sorted prefix.
        # Both outputs are built from the same old pair, before assignment.
        for j in range(1,len(seq)):
            for i in range(j-1,-1,-1):
                key=e.add(e.node('affine',seq[i],8,0),seq[i+1])
                seq[i],seq[i+1]=e.gather(key,LOW),e.gather(key,HIGH)
        return seq[len(seq)//2]

    z=e.finish(middle([middle([inputs[j]for j in g])for g in s]))
    raw=z.dump()
    return dict(s=s,raw=raw,sha=digest(raw.encode()),bytes=len(raw),cells=len(z.initial),
                nodes=len(z.ops),charge=len(z.ops)+sum(len(o[2])for o in z.ops if o[0]=='gather'))
