"""Only rank-gather operands can cross the donor boundary."""
from random import Random
from lab.graph import Program
from lab.council import build
from .interface import NATURAL,program
from .records import measure,digest,read,archive,require

SOURCES = {'both':('smoothfit','live'),'original':('ballots','live'),
           'challenge':('strong','challenge')}


def extract(raw):
    vm = Program.load(raw)
    ranks = [list(op[2][:-1]) for op in vm.ops
             if op[0]=='gather' and vm.ops[op[1]][0]=='input']
    program(False,ranks)
    require(any(build(t,ranks).dump()==raw for t in (False,True)),'packet source')
    return bytes(i for row in ranks for i in row[1:])


def unpack(packet):
    require(type(packet) is bytes and len(packet) in (24,72),'packet length')
    rows = [[0]+list(packet[i:i+24]) for i in range(0,len(packet),24)]
    program(False,rows)
    return rows


def warnings(packet,seed):
    r = Random(seed)
    return dict(intact=packet,
                random=bytes(b for _ in unpack(packet) for b in r.sample(NATURAL[1:],24)),
                reverse=bytes(25-v for v in packet),
                near=b''.join(bytes([row[2],row[1],*row[3:]]) for row in unpack(packet)))


def pack(sources,g,k):
    items = {}
    for name,d in sources.items():
        arm = d[g,k]['arms'][SOURCES[name][1]]
        raw = arm['raw']
        packet,fee = measure(extract,raw)
        trials,cost = measure(warnings,packet,395020+g)
        items[name] = dict(artifact=digest(raw.encode()),bytes=len(packet),fee=fee,
                           generate=cost,donor=arm['cost'],messages={i:v.hex() for i,v in trials.items()})
    return dict(g=g,k=k,items=items)


if __name__=='__main__':
    sources = {s:read(table+'-rival') for s,(table,_) in SOURCES.items()}
    archive('packets',lambda g,k:pack(sources,g,k))
