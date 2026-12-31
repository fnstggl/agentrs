"""Reconstruct the service, delayed and donor diagnostics from paid receipts.

Only the frozen native proposal generator is shared with the fitter. Serialized
programs are checked against the separate review lowering and arithmetic.
"""
import ctypes as C
from collections import Counter,defaultdict
from copy import deepcopy
from itertools import combinations
from math import fsum
from pathlib import Path
from time import process_time
import gzip,json,os
import numpy as np
from pallet.review import read_world as W
from pallet.review.read_tape import verify,layout

ROOT = Path('pallet')
LIB = os.getenv('PALLET_FRONTIER','work/.cache/pallet/frontier.so')
sha,binary = W.sha,W.binary
base = [0,[]]
names = ('fresh','cache','increment','frozen')


def total(*bills):
    W.eligible(*bills)
    return dict(cpu=sum(x['cpu'] for x in bills),wall=sum(x['wall'] for x in bills),
                kib=max(x['kib'] for x in bills))


def forecast(items,x):
    """Vectorize over every candidate and reset order, no production rollout."""
    table = np.array([W.profiles(v) for v in items],dtype=int)
    a = np.asarray(x)
    n,b=len(table),len(x)
    y=np.empty((n,*a.shape),int)
    h=np.zeros((n,b,7),int)
    tags=h.copy()
    index=np.arange(b)[:,None]
    for j,w in enumerate(a.T):
        rows = table[:,w//10,:]
        sites = (w%10//2)[:,None]+np.arange(3)
        axes = ((w%2)[:,None]*2 + (1-2*(w%2))[:,None]*np.arange(3))
        pre,previous=h[:,index,sites],tags[:,index,sites]
        extra=(previous*rows[:,:,6,None]==2)
        offset=(pre+extra-rows[:,index,axes]).max(axis=2)
        heights=offset[:,:,None]+rows[:,index,axes+3]
        h[:,index,sites]=heights
        tags[:,index,sites]=rows[:,:,7,None]
        y[:,:,j]=heights.max(axis=2)
    return y


def losses(items,x,y):
    diff=np.abs(forecast(items,x)+y[0][0]-4-y)
    e=diff.sum(axis=(1,2))
    assert e.max()<10000
    return (e+10000*np.count_nonzero(diff,axis=(1,2))).tolist()


def first(e):
    return min(range(len(e)),key=e.__getitem__)


class Native:
    """Shared proposals only. All ranking calls use separate predictions."""
    def __init__(self):
        self.search=C.CDLL(LIB).search
        self.search.argtypes=[C.c_int]*5+[C.c_void_p]*4
        self.search.restype=C.c_int
        self.store={}

    def bank(self,x,y,active=False):
        key=sha([x,y,active])
        if key in self.store:
            return self.store[key]
        u=np.array(x,dtype='u1')
        v=np.array(np.asarray(y)-y[0][0]+4,dtype='u1')
        count=int((forecast([base],x)[0]==v).sum())
        info=dict(base=count,direct=count==v.size,offset=y[0][0]-4)
        if info['direct']:
            return [base],info
        runs,steps=(16,10) if active else (32,16)
        out=[]
        info['runs']=[]
        for m in (1,2,3):
            raw=np.empty((runs,89),np.int32)
            stats=np.zeros(18,np.int64)
            seed=695155+m
            n=self.search(m,len(u),runs,steps,seed,u.ctypes.data,v.ctypes.data,
                          raw.ctypes.data,stats.ctypes.data)
            assert n in (0,runs)
            s=stats.tolist()
            info['runs'].append(dict(reps=runs,steps=steps,seed=seed,loss=raw[:n,0].tolist(),
                        visits=sha(raw[:n].tobytes()),counts=s[:12],
                        **dict(zip('tried passes intervals pruned terms edits'.split(),s[12:]))))
            out.extend([m,p.tolist()] for p in raw[:n,1:].reshape(n,11,8))
        assert out
        self.store[key]=(out,info)
        return out,info


def menu(i):
    r=np.random.default_rng([665072,i])
    codes=np.array([[int(s) for s in route] for route in
        ('012344','024321','012234','024201','001122','011223')])
    ids=r.integers(1,12,(512,6))
    pos=codes[r.integers(6,size=512)]
    ids[:128]=r.integers(12,size=(128,6))
    pos[:64]=r.integers(5,size=(64,6))
    return 10*ids+2*pos+r.integers(2,size=(512,6))


def acquired(t,spec,shift):
    x,y=t['x'],t['y']
    n=len(x)
    assert len(y)==n and n in (16,32) and x[:13]==W.OPEN+layout()[:11]
    assert all(len(row)==6 and all(type(a)==int and 0<=a<120 for a in row) for row in x)
    assert (W.simulate(spec,x)[0]+shift).tolist()==y
    assert t['sha']==sha([x,y]) and t['ok']==W.eligible(t['cost'])
    assert [t[k] for k in ('resets','reads','placements','replies','fields','moves')]==[n,n,6*n,6*n,18*n,8*n]


def events(native,x,y,log):
    assert len(x)==len(y)==len(log)
    plain=forecast([base],x[:13])[0]
    plain[1:]+=y[0][0]-4
    assert log[:13]==plain.tolist()
    for i,z in enumerate(log[13:],13):
        cells=menu(i)
        p,info=native.bank(x[:i],y[:i],True)
        a=forecast(p,x[:i])+info['offset']
        hits=(a==y[:i]).sum((1,2))
        keep=[s for s,h in zip(p,hits) if h==hits.max()]
        # Numpy's unique visits are in byte-lexicographic order.
        chosen={np.array(W.profiles(s),'u1').tobytes():s for s in keep}
        bank=[chosen[b] for b in sorted(chosen)]
        vals=forecast(bank,cells)
        ballots=np.zeros((512,6,36),int)
        for row in vals:
            ballots[np.arange(512)[:,None],np.arange(6),row]+=1
        score=(ballots*(len(bank)-ballots)).sum((1,2))
        j=int(score.argmax())
        assert x[i]==cells[j].tolist()
        expect=dict(before=sha([x[:i],y[:i],x[i]]),menu=sha(cells.tobytes()),index=j,
                    count=len(bank),proposals=sha(b''.join(sorted(chosen))),
                    disagreements=int(score[j]),logits=sha(score.tobytes()),replies=sha(vals[:,j].tobytes()),
                    forecast=(ballots[j].argmax(1)+info['offset']).tolist())
        if not info['direct']:
            r=info['runs']
            expect.update(visits=sha(r),modes=[sum(m==j for m,_ in p) for j in (1,2,3)],
                top=int(hits.max()),tests=sum(a['intervals'] for a in r),
                terms=sum(a['terms'] for a in r),edits=sum(a['edits'] for a in r))
        assert expect==z,(i,expect,z)


def recipient(g,k):
    donor,shift=W.world(g,k)
    receiver,c=W.world(g+1000,k)
    if k in W.LAWS[:2]:
        return receiver,c
    rows=receiver[1]
    rows[0][3:6]=donor[1][0][3:6]
    rows[1][:3]=donor[1][1][:3]
    return [receiver[0],rows[-3:]+rows[:-3]],shift+1 if shift<2 else -2


def delivered(s):
    return bytes(s[1][0][3:6]+s[1][1][:3]) if s[0] else b''


def bind(s,msg):
    assert len(msg) in (0,6)
    m,r=deepcopy(s)
    if msg and m:
        r[3][3:6]=[max(msg[:3])]*3 if m==1 else list(msg[:3])
        r[4][:3]=[0,0,0] if m==1 else list(msg[3:])
    return [m,r]


class Context:
    def __init__(self,g,spec,c):
        self.goals = W.goals(g)
        self.truth=[(x.tolist(),(W.simulate(spec,x)[0]+c).tolist()) for x in self.goals]
        self.cache={}

    def grade(self,r,t,n):
        b,z=r['body'],r['score']
        assert W.lower(b['s'])==b and b['sha']==z['artifact']
        x,y=t['x'][:n],t['y'][:n]
        assert z['prefix']==sha([x,y])
        p=forecast([b['s']],x)[0]
        shift,hits=W.head(p,y)
        assert (shift,hits)==(z['head'],z['hits'])
        if b['sha'] not in self.cache:
            self.cache[b['sha']]=[forecast([b['s']],words)[0] for words in self.goals]
        out=self.cache[b['sha']]
        a=np.concatenate([v.ravel() for v in out]).astype('<i2')
        assert sha(a.tobytes())==z['feature'] and (a+shift).tobytes().hex()==z['prediction']
        flags=[v+shift==truth for v,(_,truth) in zip(out,self.truth)]
        assert z['strata']==[int(f.sum()) for f in flags]
        assert z['exact']==[int(f.all(axis=1).sum()) for f in flags]
        W.eligible(z['execution'])
        cost=total(r['charge'],z['fee'])
        ok=t['ok'] and W.eligible(cost)
        if 'cumulative' in r:
            d=r['cumulative']
            ok=ok and d['cpu']<=20 and d['kib']<=524288
        assert ok==z['ok'] and z['q']==(sum(z['strata'])/1792 if ok else 0)
        return cost


def release(native,t,n,method,prev,r):
    x,y=t['x'][:n],t['y'][:n]
    log={}
    state,prior=prev if prev else ([],None)
    reason='first'
    if state:
        if method=='frozen':
            reason='freeze'
        else:
            e=losses(state,x,y)
            log.update(before=len(e),eliminated=sum(bool(s) for s in e),errors=e)
            state=[a for a,d in zip(state,e) if not d]
            reason='survive' if state else 'rebuild'
    if not state:
        state,w=native.bank(x,y)
        log.update(w)
    err=losses(state,x,y)
    j=first(err)
    selected=state[j]
    memory={'frozen':[selected],'cache':[selected],'increment':state,'fresh':[]}[method]
    wire=binary(memory) if memory else b''
    log.update(size=len(state),action=reason,index=j,minimum=err[j],bank=sha(state),
               retained=len(wire),memory=sha(wire))
    assert log==r['work']
    assert selected==r['body']['s']
    cost=total(*([prior] if prior else []),r['charge'],r['score']['fee'])
    assert cost==r['cumulative']
    return memory,cost


def decision(items,msg,guarded,x,y):
    patched=[bind(s,msg) for s in items]
    e=losses(patched,x,y)
    j=first(e)
    old=losses(items,x,y) if guarded else None
    reject=guarded and min(e)//10000>min(old)//10000
    selected=first(old) if reject else j
    log=dict(costs=e,absent=old,bank=sha(patched),force=j,selected=selected,reject=reject)
    return (items if reject else patched)[selected],log

def test_late(native,r):
    g,k = r['g'],r['k']
    spec,c=W.world(g+2000,k)
    z=Context(g+2000,spec,c)
    tapes=r['tapes']
    assert set(tapes)=={'neutral','repeat','true'}
    primary=tapes['true']
    for t in tapes.values():
        acquired(t,spec,c)
        assert len(t['x'])==32 and t['x'][:16]==primary['x'][:16]
    x,y=primary['x'],primary['y']
    assert x[16:24]==[W.OPEN[0]]*8
    assert tapes['neutral']['x'][16:]==[W.OPEN[0]]*16
    assert tapes['repeat']['x']==x[:16]*2
    events(native,x[:16]+x[24:],y[:16]+y[24:],r['events'])
    W.eligible(r['assessment'])
    op=r['opening']
    prev=release(native,primary,16,'increment',None,op)
    z.grade(op,primary,16)
    pred=forecast([op['body']['s']],x)[0]+op['score']['head']
    where=[j for j,b in enumerate(np.any(pred!=y,axis=1),1) if b]
    assert (where[0] if where else None)==r['first']
    assert set(r['arms'])=={'true','repeat','neutral','frozen','fresh','suppress'}
    for a,item in r['arms'].items():
        method=a if a in ('fresh','frozen') else 'increment'
        use=tapes.get(a,primary)
        state=[op['body']['s']] if a=='frozen' else [] if a=='fresh' else prev[0]
        n=24 if a=='suppress' else 32
        release(native,use,n,method,(state,prev[1]),item)
        z.grade(item,use,n)
    assert op['body']==r['arms']['frozen']['body']


def test_service(native,r,t,b):
    assert t['sha']==r['sha']==b['sha']
    s,c=verify(t,'active')
    z=Context(t['g'],s,c)
    events(native,t['x'],t['y'],t['events'])
    assert set(r['steps'])==set(names)
    for m,steps in r['steps'].items():
        prev=None
        assert set(steps)=={'16','20','24','32'}
        for n in (16,20,24,32):
            item=steps[str(n)]
            prev=release(native,t,n,m,prev,item)
            z.grade(item,t,n)
            if n==16 or m=='frozen':
                assert item['body']['raw']==b['arms']['minimum']['raw']
            if n==32 and m=='fresh':
                assert item['body']['raw']==b['arms']['minimum-cold']['raw']
    release(native,t,32,'fresh',None,r['final'])
    z.grade(r['final'],t,32)
    assert r['final']['body']==r['steps']['fresh']['32']['body']


def test_reuse(native,r,i,tapes,fits,marks):
    g,k=r['g'],r['k']
    q,c=recipient(g,k)
    z=Context(g+1000,q,c)
    t=r['tape']
    x,y=t['x'],t['y']
    assert len(x)==16 and sha(z.truth)==r['goals']
    acquired(t,q,c)
    events(native,x,y,t['events'])
    p,w=native.bank(x,y)
    assert w==r['proposals']
    def source(label,j):
        h=r[label]
        s=fits[j]['arms']['minimum']
        msg=delivered(s['s'])
        assert h['artifact']==s['sha']==sha(s['raw'].encode())
        assert h['bytes']==len(msg) and h['fit']==s['cost']
        assert h['buy']==tapes[j]['cost'] and h['fee']==marks[j]['arms']['minimum']['16']['fee']
        W.eligible(h['stripping'])
        return msg
    msg=source('source',i)
    foreign=source('other',(i+5)%len(tapes))
    messages=dict(intact=msg,restored=msg,misleading=foreign,wrong=msg[:3][::-1]+msg[3:][::-1],
                  deleted=b'',absent=b'')
    arms=r['arms']
    assert set(arms)==set(messages)|{'intact-guard','wrong-guard','misleading-guard'}
    for name,a in arms.items():
        buf=messages[name.split('-')[0]]
        assert a['message']==buf.hex()
        pick,log=decision(p,buf,name.endswith('-guard'),x,y)
        assert a['body']['s']==pick and a['work']==log
        assert a['charge']==total(r['fit'],a['binding'])
        z.grade(a,t,16)
    for left,right in [('intact','restored'),('deleted','absent')]:
        assert arms[left]['body']==arms[right]['body']
        assert arms[left]['score']['prediction']==arms[right]['score']['prediction']


def main():
    start=process_time()
    n=Native()
    labels=('service','late','reuse')
    services,delays,receives,tapes,fits,marks=[W.archive(ROOT,name) for name in
        labels+('buy-active','base-active','grade-base-active')]
    for i,(r,d,m) in enumerate(zip(services,delays,receives)):
        test_service(n,r,tapes[i],fits[i])
        test_late(n,d)
        test_reuse(n,m,i,tapes,fits,marks)
    res=summary(services,delays,receives,tapes)
    res['solver_inputs']=len(n.store)
    res['check_cpu_seconds']=process_time()-start
    print(json.dumps(res,sort_keys=True,indent=2))

def summary(service,late,reuse,tapes):
    rows=dict(service=service,late=late,reuse=reuse)
    ref=json.loads(gzip.decompress((ROOT/'supplement.json.gz').read_bytes()))
    assert ref['files']=={k:sha((ROOT/(k+'.json.gz')).read_bytes()) for k in rows}
    costs=defaultdict(list)
    prices=defaultdict(list)
    units=defaultdict(lambda:defaultdict(list))
    actions={m:Counter() for m in names}
    peak=defaultdict(int)
    grades=misses=0
    for a,cells in rows.items():
        for row in cells:
            k=row['k']
            for n in ((16,20,24,32) if a=='service' else (0,)):
                if a=='service':
                    group={m:r[str(n)] for m,r in row['steps'].items()}
                    if n==32:
                        group['single']=row['final']
                else:
                    group=row['arms'].copy()
                    if a=='late':
                        group['opening']=row['opening']
                for m,r in group.items():
                    grades+=1
                    z=r['score']
                    units[f'{a}/{k}/{n}'][m].append(z['q'])
                    misses+=int(not z['ok'])
                    b=total(r['charge'],z['fee'])
                    costs[f'{a}/{m}'].append(b)
                    if a=='service':
                        prices[m].append(b['cpu'])
                        if m in names:
                            actions[m][r['work']['action']]+=1
                            peak[m]=max(peak[m],r['work']['retained'])
    assert dict(units)==ref['units'] and grades==ref['grades'] and misses==ref['misses']
    for label,b in costs.items():
        values=dict(n=len(b),cpu=fsum(x['cpu'] for x in b),wall=fsum(x['wall'] for x in b),
                    kib=max(x['kib'] for x in b),maximum=max(x['cpu'] for x in b))
        assert values==ref['bills'][label]
    assert set(costs)==set(ref['bills'])
    effects={}
    for label,scores in units.items():
        for a,b in combinations(sorted(scores),2):
            delta=[x-y for x,y in zip(scores[a],scores[b])]
            # The simultaneous bound is wider than [-1,1] at n=8.
            effects[f'{label}/{a}/{b}']=[delta,fsum(delta)/8*100,-100,100]
    assert effects==ref['effects']
    resources={m:fsum(v) for m,v in prices.items()}
    buyer=fsum(x['cost']['cpu'] for x in tapes)
    traffic={}
    for m in names:
        traffic[m]=dict(actions=actions[m],bytes_max=peak[m],
            saving=1-resources[m]/resources['fresh'],
            saving_with_buyer=(resources['fresh']-resources[m])/(resources['fresh']+buyer))
    detail={}
    for k in W.LAWS:
        arms=[row['arms'] for row in reuse if row['k']==k]
        world=[W.world(row['g'],k)[0] for row in reuse if row['k']==k]
        accurate=sum(a['intact']['message']==delivered(w).hex() for a,w in zip(arms,world))
        def hits(a,m):
            return sum(a[m]['score']['strata'])
        pressure={}
        for m in ('intact','wrong','misleading'):
            guard=m+'-guard'
            pressure[m]=dict(reject=sum(a[guard]['work']['reject'] for a in arms),
                    equal_wire=sum(a[m]['message']==a['intact']['message'] for a in arms),
                    raw_gain=sum(hits(a,m)-hits(a,'absent') for a in arms),
                    guarded_gain=sum(hits(a,guard)-hits(a,'absent') for a in arms),
                    protected_losses=sum(hits(a,guard)<hits(a,'absent') for a in arms))
        delayed=[row for row in late if row['k']==k]
        l=units[f'late/{k}/0']
        changes=Counter(a['arms']['true']['work']['action'] for a in delayed)
        assert all(a['arms']['true']['score']['prediction']==a['arms']['fresh']['score']['prediction']
                   for a in delayed)
        assert all(a['opening']['score']['prediction']==a['arms'][m]['score']['prediction']
                   for a in delayed for m in ('repeat','frozen','neutral','suppress'))
        harm=[hits(a,'intact-guard')-hits(a,'absent') for a in arms]
        delta20=[round((r['steps']['increment']['20']['score']['q']-
                        r['steps']['fresh']['20']['score']['q'])*1792)
                 for r in service if r['k']==k]
        service_delta={n:{m:effects[f'service/{k}/{n}/{m}/fresh'][1] if m=='cache'
                           else -effects[f'service/{k}/{n}/fresh/{m}'][1]
                         for m in ('cache','increment','frozen')} for n in (16,20,24,32)}
        detail[k]=dict(guard_delta=harm,increment20_delta=delta20,true_late_actions=changes,early_contradiction=[d['first'] for d in delayed],
            final_hits={m:round(fsum(a)*1792) for m,a in l.items()},
            goal_columns=8*1792,wire_matches=accurate,donor=pressure,
            service_delta_pp=service_delta)
    return dict(grades=grades,ineligible=misses,contrasts=len(effects),
                prices_checked=len(costs),service_cpu=resources,active_buyer_cpu=buyer,
                service=traffic,details=detail,source=ref['files'])


if __name__=='__main__':
    main()
