"""Sum event counters and keep the maximum process RSS separately.
Linux ru_maxrss is KiB. Measure new children after they have exited.
"""
from dataclasses import asdict,fields
import resource
from time import perf_counter_ns
from .schema import Bill,require

PHASES=('design','practice','training','deployment','judging','verification')
COUNTERS=tuple(f.name for f in fields(Bill))


def sample():
    a,b=[resource.getrusage(k) for k in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)]
    return (perf_counter_ns(),round(1e9*sum(r.ru_utime+r.ru_stime for r in (a,b))),
            max(a.ru_maxrss,b.ru_maxrss))


class Meter:
    def __init__(self):
        self.rows=[]
        self.start=sample()

    def add(self,phase,**kw):
        require(phase in PHASES and set(kw)<=set(COUNTERS))
        row=asdict(Bill(**kw))
        self.rows.append((phase,{k:x for k,x in row.items() if x}))

    def tick(self,phase):
        wall,cpu,peak=sample()
        self.add(phase,wall_ns=wall-self.start[0],cpu_ns=cpu-self.start[1],peak_kib=peak)
        self.start=wall,cpu,peak

    def bill(self):
        total={}
        for key in COUNTERS:
            xs=[row.get(key,0) for _,row in self.rows]
            total[key]=max(xs,default=0) if key=='peak_kib' else sum(xs)
        return Bill(**total)


def reconcile(rows,bill):
    counts=asdict(Bill())
    for phase,data in rows:
        require(phase in PHASES)
        Bill(**data)
        for k,v in data.items():
            counts[k]=max(counts[k],v) if k=='peak_kib' else counts[k]+v
    require(counts==asdict(bill))
