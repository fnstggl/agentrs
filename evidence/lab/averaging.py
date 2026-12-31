"""Wire-level D01 export for repeated integer averages. No lookup of outcomes."""
import numpy as np
from bookflow.compile import Emitter
from pyramid.port import model,pack_word
from .graph import check,Program
from .integer_batch import run


def build(kind,order=None,tap=None):
    model(kind,order,tap)
    e = Emitter()
    token = e.node('input')
    tag = e.gather(token,[x//512 for x in range(4608)])
    value = e.gather(token,list(range(512))*9)
    # Earlier payloads are clocked in. Only the last token can update remainders.
    groups = [e.latch(e.eq(tag,e.literal(j)),value) for j in range(8)]+[value]
    fields = [e.gather(word,[(q>>bit)&7 for q in range(512)])
              for word in groups for bit in (0,3,6)]
    if kind in ('flat','tap'):
        if kind=='tap':
            fields[0] = fields[tap]
        total = fields[0]
        for v in fields[1:]:
            total = e.add(total,v)
        return e.finish(e.gather(total,[t//27 for t in range(190)]))
    end = e.eq(tag,e.literal(8))
    layer = [fields[i] for i in order]
    while len(layer)>1:
        level = []
        for j in range(0,len(layer),3):
            total = e.add(layer[j],e.add(layer[j+1],layer[j+2]))
            if kind=='carry':
                cell = e.cell()
                old = e.read(cell)
                total = e.add(old,total)
                residue = e.gather(total,[t%3 for t in range(24)])
                e.write(cell,e.choose(end,residue,old))
            level.append(e.gather(total,[t//3 for t in range(24)]))
        layer = level
    return e.finish(layer[0])


def execute(raw,x):
    vm = Program.load(raw)
    check(vm.dump()==raw)
    z = run(vm,[pack_word(u) for u in x])[:,8::9]
    check(z.min()>=0 and z.max()<=7)
    return z


def refit(z,y):
    truth = np.asarray(y)
    check(truth.shape==z.shape and truth.size>0)
    return int(np.count_nonzero(z==truth)<np.count_nonzero(7-z==truth))
