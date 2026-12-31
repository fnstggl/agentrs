"""Supplemental interventions, delayed data and transfer. No producer imports."""
from collections import Counter,defaultdict
from copy import deepcopy
from math import fsum
import json,time
import numpy as np
from afterglow.review import read_world as W, read_machine as M, read_deploy as G, read_tape as T

require,sha=W.require,W.sha
KEYS=('cpu','wall','kib')


def read(name):
    return W.archive(W.HERE,name)


def total(*costs):
    W.eligible(*costs)
    return {k:(max if k=='kib' else sum)(v[k] for v in costs) for k in KEYS}


def compare(t,c):
    assert all(t[k]>=c[k] for k in KEYS)


def paid(spec,x,y):
    """Profile intercept, including a soft penalty of .35*b^2 and signed slope."""
    z=W.signal(spec,x)[0].ravel().astype(float)
    v=np.ravel(y)
    centered=z-z.sum()/(len(z)+.35)
    d=(centered*centered).sum()+.35*(z.sum()/(len(z)+.35))**2
    k=(v@centered)/max(1e-10,d)
    g=np.copysign(np.clip(abs(k),.85,1.15),k)
    b=(v-g*z).sum()/(len(z)+.35)
    return float(np.square(v-g*z-b).sum()+.35*b*b)


def bank(work,s,x,y):
    start=work['anchor']
    p=work['pool']
    assert start==p['minimum'] and p['steps']==6600 and p['style']==1 and p['chains']==20
    assert p['evaluations']==sum(a[2] for a in p['logs'])
    assert p['orders']==sum(a[4] for a in p['logs'])
    assert abs(paid(start,x,y)-p['logs'][p['first']][0])<1.e-7
    a=work['terminal']
    assert s[0]==start[0]
    if s[0]<2:
        assert s==start and a==dict(index=0,unique=1)
    else:
        assert 0<=a['index']<109 and 1<=a['unique']<=109
        assert len(a['work'])==12 and all(path[2]==1601 for path in a['work'])
        assert abs(a['score']-paid(s,x,y))<1.e-7


def tape(t,expected,world,g,recycled=0):
    x,y=t['x'],t['y']
    s,a,b=world
    m=len(x)-recycled
    assert expected==x and t['sha']==sha([x,y]) and len(y)==len(x)
    values=a*W.signal(s,x[:m])[0]+b+W.noise(g)[:m]
    assert values.tolist()+values[:recycled].tolist()==y
    assert [T.forecast(w,y[:j]) for j,w in enumerate(x)]==t['events']
    price=dict(recycled=recycled,resets=m,moves=14*m,drives=6*m,masks=6*m,presets=6*m,
               reads=m,binary=60*m,replies=6*m)
    assert all(t[k]==v for k,v in price.items())
    assert t['ok']==W.eligible(t['cost'])


def intervention(s,op):
    spec=json.loads(M.lower(s))
    affected=[]
    for i,row in enumerate(spec['nodes']):
        if row[0]!='gather':
            continue
        tab=row[2]
        if op=='sham' and len(tab)==288 and tab[:256].count(1)==128:
            assert tab[-32:]==[0]*32
            tab[-32:]=[1]*32
        elif op=='history' and len(tab)==54:
            row[2]=[2*speed*bit for speed in range(1,4) for bit in range(2) for _ in range(9)]
        else:
            continue
        affected.append(i)
    if op=='sham':
        assert len(affected)==5
    if op=='history':
        assert len(affected)==(5 if s[0]>=2 else 0)
    return W.binary(spec).decode(),affected


def instant(spec,x):
    p,a,_=W.fields(spec)
    sel=x//1024
    direct=(x[:,:,None]>>(p[sel]+5))&1
    lit=2*a[sel]*direct
    z=(lit*((x[:,:,None]>>np.arange(5))&1)).sum(2)
    older=np.concatenate((np.zeros_like(lit[:,:1]),lit[:,:-1]),1)
    return z,np.concatenate([lit,older],2) if spec[0]==3 else lit


def execute(vm,s,x,op):
    screen=instant if op=='history' else W.signal
    readings,state=screen(s,x)
    now=np.zeros((vm.n,len(x)),np.int64)
    for j,tok in enumerate(W.pack(x).T):
        now,out=vm.step(tok,now)
        assert np.array_equal(now.T,state[:,j//2])
        assert np.array_equal(out,readings[:,j//2]) if j%2 else not out.any()
    return readings


class Judge:
    def __init__(self,world,group,stats):
        self.stats=stats
        self.goals=W.goals(group)
        s,g,c=world
        self.target=np.concatenate([(g*W.signal(s,w)[0]+c).ravel() for w in self.goals])
        self.records={}

    def run(self,t,z,n=None,previous=None):
        n=n or len(t['x'])
        model=z['body']
        s=model['s']
        op=model.get('operation')
        assert op in (None,'history','sham')
        if op:
            blob,ids=intervention(s,op)
            assert model['tables']==ids
        else:
            blob=M.lower(s)
        assert blob==model['raw'] and sha(blob.encode())==model['sha']
        token=(blob,sha(t['x']))
        if token not in self.records:
            machine=M.Machine(blob)
            assert all(model[k]==v for k,v in machine.metadata.items())
            if op!='history':
                machine.proof(s)
            words=np.asarray(t['x'])
            full=np.vstack([np.pad(q,((0,0),(0,16-q.shape[1]))) for q in [words,*self.goals]])
            raw=execute(machine,s,full,op)
            size=len(words)
            self.records[token]=(machine.metadata,raw[:size,:6],np.r_[raw[size:size+64,:12].ravel(),
                                                                   raw[size+64:].ravel()])
        meta,f,g=self.records[token]
        assert all(model[k]==v for k,v in meta.items())
        score=z['score'] if 'score' in z else z['scores'][str(n)]
        if previous is not None:
            amount=total(*previous,z['charge'],score['fee'])
            assert amount==z['cumulative'] and amount['cpu']<=20 and amount['kib']<=524288
        q,params=G.score(t,dict(model,cost=z['charge']),n,f,g,self.target,score,self.stats)
        return q


def cuts(data):
    stats=Counter()
    values=defaultdict(list)
    for r,(t,f,z,marks) in zip(read('cuts'),data,strict=True):
        assert r['sha']==t['sha']==f['sha']==z['sha']==marks['sha']
        k=t['k']
        true=T.verify(t,'active')
        judge=Judge(true,t['g'],stats)
        learned=f['arms']['joint-learning']
        anchor=z['arms']['reheat-minimum']
        assert learned['work']['anchor']==anchor['sha']
        assert set(r['arms'])=={'original','cut','sham','history','restored'}
        changed=anchor['sha']!=learned['sha']
        stats['changed']+=int(changed)
        for name,item in r['arms'].items():
            model=item['body']
            op=name if name in ('sham','history') else None
            assert model.get('operation')==op
            assert model['s']==(anchor if name=='cut' else learned)['s']
            compare(item['charge'],learned['cost'])
            if name=='sham':
                assert all(model[key]==learned[key] for key in ('charge','bytes','nodes','cells'))
            if name in ('original','restored','cut'):
                assert model['raw']==(anchor if name=='cut' else learned)['raw']
            probe=execute(M.Machine(model['raw']),model['s'],np.array([[1023,31],[31,31]]),op)
            assert item['probe']==probe.tolist()
            assert int(probe[0,1])==(0 if name=='history' else (0,0,10,5)[model['s'][0]])
            assert probe[1,1]==0
            for n in (16,32):
                q=judge.run(t,item,n)
                if name in ('original','restored','sham'):
                    ref=marks['arms']['joint-learning'][str(n)]
                    assert all(ref[key]==item['scores'][str(n)][key] for key in
                               ('features','head','q','ok','hits'))
                values[f'{k}/{n}/{name}'].append(q)
    return summary(stats,values)


def schedules(h):
    r=np.random.default_rng([740793,h])
    early=W.OPEN+r.integers(7168,size=(14,6)).tolist()
    later=r.integers(8192,size=(8,6))
    later[:,[0,3]]=7168+later[:,[0,3]]%1024
    neutral=[W.OPEN[0]]*8
    return dict(true=early+neutral+later.tolist(),opening=early,suppress=early+neutral,
                repeat=early*2,replay=early*2,neutral=early+neutral*2)


def onset(first,second):
    mismatch=np.flatnonzero(np.any(first!=second,axis=1))
    return int(mismatch[0]+1) if len(mismatch) else None


def late():
    stats=Counter()
    values=defaultdict(list)
    moments=defaultdict(list)
    for r in read('late'):
        group,k=r['g']+2000,r['k']
        s,g,c=world=W.world(group,k)
        judge=Judge(world,group,stats)
        orders=schedules(r['g']-W.FIRST)
        assert set(r['tapes'])==set(orders)
        for label,t in r['tapes'].items():
            tape(t,orders[label],world,group,16 if label=='replay' else 0)
        original=r['opening']
        early=r['tapes']['opening']
        old=original['body']['s']
        bank(original['work'],old,early['x'],early['y'])
        values[f'{k}/opening'].append(judge.run(early,original,previous=[]))
        x=orders['true']
        twin=deepcopy(s)
        if twin[0]>1:
            p=twin[1][7]
            a,b=p.index(0),p.index(1)
            p[a],p[b]=p[b],p[a]
        truth=W.signal(s,x)[0]
        assert r['first']==onset(truth,W.signal(old,x)[0])
        assert r['twin']==onset(truth,W.signal(twin,x)[0])
        assert r['twin'] is None or r['twin']>24
        moments[k].append([r['first'],r['twin']])
        real=r['tapes']['true']
        assert set(r['arms'])=={'true','repeat','neutral','replay','suppress','frozen','fresh','alt'}
        for label,a in r['arms'].items():
            t=r['tapes'].get(label,real)
            w=a['work']
            if label=='frozen':
                assert a['body']==original['body'] and not w
            elif label=='fresh':
                assert a['body']['s']==r['arms']['true']['work']['candidate']
                bank(w,a['body']['s'],t['x'],t['y'])
            elif label!='alt':
                s0=w['candidate']
                bank(w,s0,t['x'],t['y'])
                loss=[paid(s1,t['x'],t['y']) for s1 in (old,s0)]
                assert np.allclose(w['paid'],loss,rtol=0,atol=1.e-7)
                keep=loss[0]<=loss[1]+1.e-7
                assert w['kept']==keep and a['body']['s']==(old if keep else s0)
                stats['kept_'+k+'_'+label]+=int(keep)
            q=judge.run(t,a,previous=[original['cumulative']])
            values[f'{k}/{label}'].append(q)
    return dict(summary(stats,values),moments=moments)

def transfer(s,wire):
    assert len(wire) in (0,5) and all(v in (1,2,3) for v in wire)
    q=deepcopy(s)
    if wire and q[0]>=2:
        for j,value in enumerate(wire):
            q[1][3][5+(j+1)%5]=value
    return q


def extract(s):
    return bytes(s[1][0][5:]) if s[0]>=2 else b''


def recipient(g,k):
    s,gain,bias=W.world(g+1000,k)
    donor,sign,_=W.world(g,k)
    if k in W.KINDS[:2]:
        return s,gain,bias
    return transfer(s,extract(donor)),float(np.copysign(abs(gain),-sign)),bias


def reuse(data):
    stats=Counter()
    scores=defaultdict(list)
    for i,r in enumerate(read('reuse')):
        g,k=r['g'],r['k']
        s=recipient(g,k)
        judge=Judge(s,g+1000,stats)
        expected=T.schedule(g,'plain')[0][:16]
        t=r['tape']
        tape(t,expected,s,g+1000)
        def wire(which,index):
            a=r[which]
            buy,fit,_,grades=data[index]
            f=fit['arms']['joint-learning']
            y=grades['arms']['joint-learning']['16']
            assert a['artifact']==f['sha']==y['artifact']
            assert [a['buy'],a['fit'],a['head']]==[buy['cost'],f['cost'],y['fee']]
            W.eligible(a['stripping'])
            msg=extract(f['s'])
            assert len(msg)==a['bytes']
            return msg
        good=wire('source',i)
        bad=wire('false',(i+5)%40)
        stats[f'right_{k}']+=int(good==extract(W.world(g,k)[0]))
        stats[f'symmetric_{k}']+=int(good==good[::-1])
        stats[f'other_same_{k}']+=int(good==bad)
        msg=dict(absent=b'',deleted=b'',restored=good,intact=good,wrong=good[::-1],misleading=bad)
        out=r['arms']
        assert set(out)==set(msg)|{'wrong-guard','intact-guard','misleading-guard'}
        start=out['absent']['body']['s']
        x,y=t['x'],t['y']
        bank(r['work'],start,x,y)
        for a,z in out.items():
            w=z['work']
            buf=msg[a.split('-')[0]]
            assert w['size']==len(buf)
            other=transfer(start,buf)
            costs=[paid(v,x,y) for v in (start,other)]
            assert np.allclose(costs,w['paid'],atol=1.e-7,rtol=0)
            reject=a.endswith('-guard') and costs[1]>costs[0]+1.e-7
            assert w['skip']==reject and z['body']['s']==(start if reject else other)
            if a.endswith('-guard'):
                stats[f'rejected_{k}_{a}']+=int(reject)
                stats[f'harmed_{k}_{a}']+=int(z['score']['q']<out['absent']['score']['q']-1.e-12)
            compare(z['charge'],r['price'])
            scores[f'{k}/{a}'].append(judge.run(t,z,previous=[]))
        for a,b in [('absent','deleted'),('intact','restored')]:
            assert out[a]['body']==out[b]['body']
            for label in ('q','head','features'):
                assert out[a]['score'][label]==out[b]['score'][label]
    return summary(stats,scores)


def summary(stats,values):
    assert all(len(v)==8 for v in values.values())
    return dict(stats=stats,means={k:fsum(v)/8 for k,v in values.items()},digest=sha(values))


def main():
    t=time.process_time()
    data=list(zip(*[read(s+'-active') for s in ('buy','last','base','grade-last')],strict=True))
    d=dict(cuts=cuts(data),late=late(),reuse=reuse(data))
    d['cpu_seconds']=time.process_time()-t
    print(json.dumps(d,sort_keys=True,indent=1))


if __name__=='__main__':
    main()
