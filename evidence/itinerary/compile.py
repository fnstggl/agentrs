"""A workflow is a literal sequence of dereferences and an optional cross-page cursor."""
from bookflow.compile import Emitter
from .records import digest
from .port import valid

# Read a base-four digit. This arithmetic table is independent of all data and tasks.
DIGIT=[(v//(4**j))%4 for v in range(256) for j in range(4)]


def emit(s):
    valid(s)
    thread,word=s
    e=Emitter()
    x=e.node('input')
    if word:
        phase,end=e.clock(7)
        columns={i:e.latch(e.eq(phase,e.literal(i)),x) for i in sorted(set(word))}
        # Only phase six carries the root. A neutral placeholder at other
        # phases keeps all speculative argument indices inside the tables.
        cur=e.choose(end,x,e.literal(0))
        if thread:
            old=e.cell()
            seen=e.cell()
            cur=e.choose(e.eq(e.read(seen),e.literal(1)),e.read(old),cur)
        for a in word:
            base=e.node('affine',columns[a],4,0)
            cur=e.gather(e.add(base,cur),DIGIT)
        if thread:
            e.write(old,e.choose(end,cur,e.read(old)))
            e.write(seen,e.choose(end,e.literal(1),e.read(seen)))
    else:
        cur=e.literal(0) if thread==-1 else x
    p=e.finish(cur)
    raw=p.dump()
    return dict(raw=raw,sha=digest(raw.encode()),bytes=len(raw),nodes=len(p.ops),
                cells=len(p.initial),charge=len(p.ops)+sum(len(v[2])for v in p.ops
                    if v[0]=='gather'),spec=s)
