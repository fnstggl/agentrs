"""Independent histories, program synthesis and post-fit guards for late disclosures."""
from functools import lru_cache
import gzip
import json
import os
import numpy as np
from marking.review import deploy_read as d, mark_math as a, search_sites as s
from marking.review import search_machine as m, span_read as span, learn_read

check = a.check
BRANCHES = dict(actual=list(range(32)),replay=list(range(16))*2,
                neutral=list(range(16))+[0,1]*8,withhold=list(range(24))+list(range(8)))
ALT = 567400


def read_twins(key):
    raw = gzip.decompress((s.ROOT/(key+'.json.gz')).read_bytes())
    rows = json.loads(raw)
    check(a.raw(rows)==raw and [u['g'] for u in rows]==list(range(ALT,ALT+8))
          and all(len(u['items'])==4 for u in rows),'pairs layout')
    return rows


def experiment(g,k,swap):
    ref,flip = a.target(g,k)
    _,u,_,b,c,r,_,_,_,e = ref
    if swap:
        ref = (*ref[:3],c,b,*ref[5:])
    questions = span.orders(g,'uniform')
    # Duplicate one column in positions 3-24. Both orientations always fail.
    mid = questions[2:24]
    mid[:] = (mid&~(1<<c)) | (((mid>>b)&1)<<c)
    questions[24] = [1<<j for j in (u,b,r,e)]+[0]*4
    replies = (a.marks(ref,questions)^bool(flip)).astype(int)
    check((replies[24]^flip).tolist()==[0,0,0,int(swap),0,0,0,0],'disclosing word')
    x,y = questions.tolist(),replies.tolist()
    commits = [a.sha([x[:i],y[:i],q]) for i,q in enumerate(x)]
    tape = dict(g=g,k=k,reverse=swap,x=x,y=y,sha=a.sha([x,y]),tags=commits,
                prices={str(n):a.prices(n) for n in [16,32]})
    goals = span.goals(g)
    truth = a.marks(ref,goals)^bool(flip)
    return tape,goals,truth


def histories(tape):
    for key,ix in BRANCHES.items():
        yield key,([tape['x'][j] for j in ix],[tape['y'][j] for j in ix])


@lru_cache(8)
def weights(h):
    record = s.ledger(False)[h]['live']
    tag = record['ratings']['1000']['sha']
    with np.load(s.STORE/f'{h}-live-1000.npz',allow_pickle=False) as snap:
        theta = [s.torch.from_numpy(snap[f'{j}.{name}']) for j in (0,2,4) for name in ('weight','bias')]
    check(learn_read.checkpoint(theta)==tag and record['h']==h,'practice weights')
    return {'live':(theta,tag)}


def induction(h,x,y,entry,stats,archive=False):
    data = s.Prefix(x,y)
    if archive:
        # The archives have only the nomination digest. Given the selected code,
        # still check complete local minimization and ties against both baselines.
        col,parent,pos,term = entry['code']
        sites = []
        if term>=0:
            row = np.flatnonzero((data.rows==[col,parent]).all(1))
            check(len(row)==1 and pos in range(3),'selected site')
            sites = [3*int(row[0])+pos]
        forecast = None
    else:
        sites,forecast = data.rank('live',weights(h),None)
    proposals = [dict(data.offer(site)[0],rank=i) for i,site in enumerate(sites)]
    choices = [(data.floor,[data.flag,-1,-1,-1])]
    choices += [(int(c),[int(u),int(v),-1,-1]) for c,(u,v) in zip(data.cost,data.rows,strict=True)]
    choices += [(offer['loss'],offer['code']) for offer in proposals]
    loss,code = min(choices,key=lambda row:row[0])
    detail = dict(forecast=forecast,offers=proposals,loss=loss)
    check(entry['code']==code,'chosen location and factor')
    if not archive:
        check(entry['offers']==a.sha(detail),'nominations')
    vm = m.program(entry,code,'track')
    train = m.execute(vm,x)
    head = a.readout(train,y)
    check(head==entry['head'] and np.count_nonzero(train!=(np.asarray(y)^y[0][0]))==loss,'initial head')
    stats.update(inductions=1,nominations=min(24,3*len(data.rows)),parents=len(data.rows))
    return vm


def conventional(x,y,entry,goals,stats):
    lib = span.open_lib(os.environ.get('SPAN_LIB','work/.cache/marking/span_check.so'))
    # Capacity one suffices. The full counts and minima are separate from the
    # truncated optional witness buffer in the independent scanner.
    lines = np.ascontiguousarray(x,np.uint16)
    z = np.ascontiguousarray(np.asarray(y)^y[0][0],np.uint8)
    buffer,totals = np.zeros(1,'u8'),np.zeros(10,'u8')
    ok = lib.marking_scan(lines.ctypes.data,z.ctypes.data,len(y),buffer.ctypes.data,1,totals.ctypes.data)
    check(ok==0 and totals[1]%2==0,'scan')
    flags = [i for i in range(12) if np.array_equal((lines>>i)&1,z)]
    n = sum(totals[:2].tolist())
    check(bool(flags)!=bool(n),'opening separation')
    if flags:
        spec = (flags[0],)
    else:
        spec = d.decode(int(min(totals[2:4])),False)
    vm = a.program(entry,a.tree(spec))
    train,forecast = a.execute(vm,x),a.execute(vm,goals)
    check(np.array_equal(train,z) and entry['head']==a.readout(train,y) and
          np.array_equal(forecast,a.marks(spec,goals)),'minimum witness')
    stats.update(first_scans=1)
    return forecast,len(flags)+n-int(totals[1])//2


def decide(old,new,y,record):
    left,right = (a.readout(z,y) for z in (old,new))
    improve = right['errors']<left['errors']
    check(record==dict(old=left,new=right,change=improve),'strict decision')
    return improve


def signed_floor(u,v):
    n = int(np.count_nonzero(u!=v))
    return min(n,u.size-n)
