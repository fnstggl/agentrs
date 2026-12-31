"""Review D01 interventions and disclosure using only saved camera evidence."""
from collections import Counter,defaultdict
from copy import deepcopy
from math import fsum
import json,time
import numpy as np
from gimbal.review import read_world as W,read_machine as M,read_deploy as G,read_tape as T

SLOTS=(6,9,4,11)
METERS=('cpu','kib','wall')


def data(stage):
    return W.archive(W.HERE,stage)


def total(*costs):
    W.eligible(*costs)
    return {m:(max if m=='kib' else sum)(c[m] for c in costs) for m in METERS}


def no_refund(a,b):
    assert all(a[m]>=b[m] for m in METERS)


def edit(spec,kind):
    """Decode the submitted flag transformation, including the compensating operator."""
    s=deepcopy(spec)
    mode=s[0]
    if kind=='cut' and mode>=2:
        s[mode]=[0 for _ in s[mode]]
    raw=M.lower(s)
    if mode<2 or kind!='sham':
        return s,raw
    obj=json.loads(raw)
    nodes=obj['nodes']
    if mode==2:
        cond=next(n for n in nodes if n[0]=='compare')
        assert nodes[cond[2]]==['constant',1]
        table=nodes[cond[1]]
        cond[2]=nodes.index(['constant',0])
    else:
        addr=next(n[2] for n in nodes if n[:2]==['write',1])
        parity=nodes[addr]
        assert parity[0]=='gather' and parity[2]==[0,1,0]
        parity[2]=[1,0,1]
        arg=nodes[parity[1]]
        assert arg[0]=='combine'
        table=next(nodes[v] for v in arg[1:] if nodes[v][:2]==['gather',0])
    assert table[2]==np.repeat([0]+s[mode],9).tolist()
    table[2]=[v^1 for v in table[2]]
    return s,W.binary(obj).decode()


def shortest(a,b):
    """BFS of paired machines over keys. Sensors never affect transitions."""
    if a==b:
        return []
    def rules(s):
        p,f,c=W.fields(s)
        def tick(u,t,k):
            r=p[k]
            if s[0]>=2:
                r=W.MUL[r,u] if f[k]^t else W.MUL[u,r]
            return r,t^c[k]
        return tick
    left,right=rules(a),rules(b)
    agenda=[(0,0,0,())]
    seen={(0,0,0)}
    for u,z,t,path in agenda:
        for k in range(1,13):
            l,p=left(u,z,k)
            r,q=right(u,t,k)
            word=path+(9*k,)
            if l!=r:
                diff=np.flatnonzero(W.PROJ[l]!=W.PROJ[r])
                return list(path)+[9*k+int(diff[0])]
            key=l,p,q
            if key not in seen:
                seen.add(key)
                agenda.append((*key,word))
    return []


def collisions(initial,cut):
    initial=np.asarray(initial)
    cut=np.asarray(cut)
    result=0
    for token in (-1,0,1):
        x,y,z=np.bincount(initial[cut==token]+1,minlength=3)
        result+=x*y+y*z+z*x
    return int(result)


def observations(t,g,world,recycled=0):
    x,y=t['x'],t['y']
    n=len(x)-recycled
    seq=t['events']
    assert len(seq)==len(y)==len(x) and x[:2]==W.OPEN and 16<=n<=32
    assert all(len(w)==8 and all(type(v) is int and 0<=v<117 for v in w) for w in x)
    assert all(len(e['forecast'])==8 and np.isfinite(e['forecast']).all() for e in seq)
    assert W.sha([x,y])==t['sha']
    price=dict(keys=8*n,sensors=8*n,moves=18*n,replies=8*n,reads=n,resets=n,recycled=recycled)
    assert all(t[m]==v for m,v in price.items())
    s,a,b=world
    expected=(a*W.signal(s,x[:n])[0]+b+W.noise(g)[:n]).tolist()
    assert y==expected+expected[:recycled]
    assert t['ok']==W.eligible(t['cost'])
    expected=[W.OPEN[0]]+[[9*j,*W.OPEN[0][1:]]for j in range(1,13)]
    assert x[:13]==expected
    k=np.asarray(x)//9
    a,b,c=k[13][k[13]>0].tolist()
    assert a!=b==c and k[14][k[14]>0].tolist()==[b,a,a]
    assert len(set(k[15])-{a,b,0})==1
    # Slots are transferable only if they occur as isolated commissioning keys.
    return [slot for slot in SLOTS if slot not in k[13:16]]


class Judge:
    def __init__(self,g,world,stats):
        self.stats=stats
        s,a,b=world
        self.words=W.goals(g)
        self.target=np.concatenate([(a*W.signal(s,x)[0]+b).ravel() for x in self.words])
        self.cache={}

    def release(self,t,item,n=None,previous=(),sham=False):
        model=item['body']
        s=model['s']
        raw=model['raw']
        if not sham:
            assert raw==M.lower(s)
        key=model['sha'],W.sha(t['x'])
        assert model['sha']==W.sha(raw.encode())
        if key not in self.cache:
            vm=M.Machine(raw)
            self.stats['transition_checks']+=vm.proof(s)
            paid,z=vm.release(t['x'],self.words,s)
            self.cache[key]=(vm.metadata,paid,z)
        meta,paid,z=self.cache[key]
        assert all(model[k]==v for k,v in meta.items())
        if n is None:
            n=len(t['x'])
            score=item['score']
            full=total(*previous,item['charge'],score['fee'])
            assert full==item['cumulative'] and full['cpu']<=20 and full['kib']<=524288
        else:
            score=item['scores'][str(n)]
        q,_=G.score(t,dict(model,cost=item['charge']),n,paid,z,self.target,score,self.stats)
        return q,z


def summary(log,values,costs):
    assert all(len(x)==8 for x in values.values())
    return dict(log=log,mean={k:fsum(v)/8 for k,v in values.items()},
                costs={k:total(*v) for k,v in costs.items()},scores=W.sha(values))


def cuts(rows):
    stats=Counter()
    values=defaultdict(list)
    costs=defaultdict(list)
    for record,(t,f,r) in zip(data('cuts'),rows,strict=True):
        assert f['sha']==t['sha']==r['sha']==record['sha']
        g,k=t['g'],t['k']
        device=T.verify(t,'rival')
        judge=Judge(g,device,stats)
        seed=f['arms']['beam']
        stats[k+'_source_exact']+=int(not shortest(seed['s'],device[0]))
        assert seed['prefix']==W.sha([t['x'][:16],t['y'][:16]])
        assert seed['raw']==M.lower(seed['s']) and seed['sha']==W.sha(seed['raw'].encode())
        out=record['arms']
        assert set(out)=={'original','cut','sham','restored'}
        costs['acquisition'].append(t['cost'])
        features={}
        for name,a in out.items():
            u=a['body']
            assert edit(seed['s'],name)==(u['s'],u['raw'])
            assert all(u[field]==seed[field] for field in ['charge','bytes','nodes','cells'])
            no_refund(a['charge'],seed['cost'])
            assert set(a['scores'])=={'16','32'}
            costs[name].append(total(a['charge'],*(x['fee'] for x in a['scores'].values())))
            for n in (16,32):
                q,z=judge.release(t,a,n,sham=name=='sham')
                values[f'{k}/{name}/{n}'].append(q)
                if name!='cut':
                    s0,s1=a['scores'][str(n)],r['arms']['beam'][str(n)]
                    assert all(s0[key]==s1[key]for key in ('features','head','hits','q','ok'))
                if n==16:
                    features[name]=z
                else:
                    assert np.array_equal(z,features[name])
        assert out['restored']['body']==out['original']['body']
        lost=collisions(features['original'],features['cut'])
        assert lost==record['lost']
        alt=out['cut']['body']['s']
        w=shortest(seed['s'],alt)
        assert w==record['witness'] and len(w)<=3
        if w:
            state={}
            for name,a in out.items():
                vm=M.Machine(a['body']['raw'])
                z=np.zeros((vm.n,1),int)
                for cmd in w:
                    z,y=vm.step(np.asarray([cmd]),z)
                state[name]=int(y[0])
            assert state['cut']!=state['original']==state['sham']==state['restored']
        stats[f'{k}_changed']+=int(bool(w))
        stats[f'{k}_witness_length_{len(w)}']+=1
        stats[f'{k}_lost']+=lost
        stats[f'{k}_cut_mode_{seed["s"][0]}']+=1
    return summary(stats,values,costs)


def strip(s):
    _,f,c=W.fields(s)
    return bytes(int(a+2*b) for a,b in zip(f[1:5],c[1:5]))


def bind(s,slots,msg):
    assert isinstance(msg,bytes) and len(msg) in (0,4) and all(v<4 for v in msg)
    assert set(slots)<=set(SLOTS)
    t=deepcopy(s)
    if msg:
        for k in slots:
            v=msg[SLOTS.index(k)]
            if t[2]:
                t[2][k-1]=v%2
            if t[3]:
                t[3][k-1]=v//2
    return t


def complement(msg):
    return bytes(3-x for x in msg)


def transfer(rows):
    stats=Counter()
    values=defaultdict(list)
    costs=defaultdict(list)
    for r,(t,f,z) in zip(data('reuse'),rows,strict=True):
        g,k=r['g'],r['k']
        origin=f['arms']['beam']
        source=r['donor']
        packet=strip(origin['s'])
        assert source['artifact']==origin['sha']==z['arms']['beam']['16']['artifact']
        assert source['bytes']==len(packet)==4 and z['arms']['beam']['16']['ok']
        assert source['buy']==t['cost'] and source['fit']==origin['cost']
        assert source['head']==z['arms']['beam']['16']['fee']
        for field in ('buy','fit','head','stripping'):
            costs['donor/'+field].append(source[field])
        stats['bytes']+=source['bytes']
        expected=strip(W.world(g,k)[0])
        stats[k+'_exact_packet']+=int(packet==expected)
        stats[k+'_identical_words']+=int(r['good']['tape']['x']==r['bad']['tape']['x'])
        stats[k+'_identical_readings']+=int(r['good']['tape']['y']==r['bad']['tape']['y'])
        match,conflict=r['good']['tape'],r['bad']['tape']
        assert match['x'][:15]==conflict['x'][:15] and match['y'][:13]==conflict['y'][:13]
        for relation in ('good','bad'):
            recipient=r[relation]
            h=g+1000
            start,a,b=W.world(h,k)
            world=(bind(start,SLOTS,expected if relation=='good' else complement(expected)),a,b)
            judge=Judge(h,world,stats)
            tape=recipient['tape']
            slots=observations(tape,h,world)
            assert len(tape['x'])==16
            arm=recipient['arms']
            before=arm['absent']['body']['s']
            costs[relation+'/acquisition'].append(tape['cost'])
            costs[relation+'/fit'].append(recipient['fee'])
            msgs=dict(absent=b'',deleted=b'',intact=packet,wrong=complement(packet),restored=packet)
            assert set(arm)==set(msgs)
            stats[f'{k}/{relation}/slots']+=len(slots)
            for m,msg in msgs.items():
                item=arm[m]
                assert item['work']==dict(packet=msg.hex(),size=len(msg),slots=slots)
                s=bind(before,slots,msg)
                assert s==item['body']['s']
                no_refund(item['charge'],recipient['fee'])
                q,_=judge.release(tape,item)
                values[f'{k}/{relation}/{m}'].append(q)
                costs[relation+'/'+m].append(item['cumulative'])
                if m=='intact':
                    stats[f'{k}/{relation}/changed']+=int(bool(shortest(before,s)))
                    diff=q-arm['absent']['score']['q']
                    stats[f'{k}/{relation}/loss_above_02']+=int(diff<-.02)
                    stats[f'{k}/{relation}/gain_above_02']+=int(diff>.02)
            for m,n in [('deleted','absent'),('restored','intact')]:
                assert arm[m]['body']==arm[n]['body']
                assert all(arm[m]['score'][field]==arm[n]['score'][field] for field in ('q','head','features'))
    return summary(stats,values,costs)


def order(x):
    """Maximize cumulative released weight over ordered subsets. Last-key ties go small."""
    weight=np.zeros(4096,dtype=int)
    active=0
    for word in x:
        mask=0
        seen=set()
        for token in word:
            k,sensor=divmod(token,9)
            if k:
                mask|=1<<(k-1)
                seen.clear()
            weight[mask]+=1 if sensor in seen else 3
            seen.add(sensor)
        active|=mask
    indices=np.arange(4096)
    bit=1<<np.arange(12)
    for u in bit:
        rows=indices[indices&u!=0]
        weight[rows]+=weight[rows^u]
    complete=(indices&active)==indices
    size=np.array([m.bit_count() for m in range(4096)])
    value=np.zeros(4096,dtype=int)
    path=np.zeros(4096,dtype=int)
    for j in range(1,active.bit_count()+1):
        current=indices[complete&(size==j)]
        prev=np.where((current[:,None]&bit)>0,value[current[:,None]^bit],-1)
        path[current]=prev.argmax(1)
        value[current]=weight[current]+prev.max(1)
    out=[0]*12
    for j in range(active.bit_count()-1,-1,-1):
        out[j]=int(path[active]+1)
        active-=1<<(out[j]-1)
    return out


def beam_meter(s,w,x,y,stats):
    optimum=order(x)
    d=12-optimum.count(0)
    assert optimum==w['order'] and w['subset_arcs']==d*2**(d-1)
    attempted=lost=merged=0
    for i,(rate,limit,reduced) in enumerate(((24,384,0),(47,4096,1),(94,8192,2))):
        old=1
        for j in range(12):
            after=w['kept'][i][j]
            discarded=w['dropped'][i][j]
            if j>=d:
                assert after==discarded==0
                continue
            assert 0<after<=limit and after+discarded==old*rate
            attempted+=old*rate
            merged+=old*reduced
            lost+=discarded
            old=after
    assert 0<=w['bounded']<=w['pruned']==lost and w['expansions']==attempted
    assert w['collapsed']==merged and w['full_ticks']==16*len(x)
    assert w['projection_ticks']==672*w['projection_candidates']
    assert 0<=w['medoid_gain']<=w['projected_gain']<=1
    assert abs(fsum(w['law_mass'])-1)<1.e-10 and min(w['law_mass'])>=0
    y=np.ravel(y)
    pred=W.signal(s,x)[0].ravel()
    g,b=W.ols(pred,y)
    direct=float(np.square(pred*g+b-y).sum())
    assert abs(w['output_loss']-direct)<1.e-9
    peak=w['peak']
    z=W.signal(peak,x)[0].ravel()
    if peak[0]==0:
        options=[(-1.,0.),(1.,0.)]
    else:
        slope,_=W.ols(z,y)
        options=[]
        for lo,hi in ((-1.1,-.9),(.9,1.1)):
            for a in [lo,hi,np.clip(slope,lo,hi)]:
                options.append((a,np.clip((y-a*z).mean(),-.3,.3)))
            if z@z>0:
                for b in (-.3,.3):
                    options.append((np.clip(z@(y-b)/(z@z),lo,hi),b))
    best=min(float(np.square(zz*z+bb-y).sum())for zz,bb in options)
    assert abs(w['peak_loss']-best)<1.e-9
    stats['validated_beams']+=1
    stats['beam_expansions']+=attempted
    stats['beam_moved_from_peak']+=int(s!=peak)


def late():
    stats=Counter()
    values=defaultdict(list)
    costs=defaultdict(list)
    onset=defaultdict(list)
    for r in data('late'):
        g,k=r['g']+2000,r['k']
        world=W.world(g,k)
        judge=Judge(g,world,stats)
        tapes=r['tapes']
        parents=dict(start=None,truncate='start',real='truncate',neutral='truncate',repeat='start')
        assert set(tapes)==set(parents)
        first=tapes['start']
        for name,source in parents.items():
            t=tapes[name]
            observations(t,g,world,16 if name=='repeat' else 0)
            m={'start':16,'truncate':24}.get(name,32)
            assert len(t['x'])==m
            prev=[]
            if source:
                base=tapes[source]
                assert all(t[q][:len(base[q])]==base[q]for q in ('x','y','events'))
                prev.append(base['cost'])
            if name=='repeat':
                assert t['cost']==first['cost']
                assert all(t[q]==first[q]*2 for q in ('x','y','events'))
            else:
                assert total(*prev,t['increment'])==t['cost']
                costs['buy/'+name].append(t['increment'])
            if name in ('truncate','neutral'):
                assert all(t['x'][j]==[9*(1+(j-16)%12),*W.OPEN[0][1:]] for j in range(16,m))
            if name=='real':
                roots=set(np.asarray(t['x'][13])//9)|{0}
                assert all(len(set(np.asarray(w)//9)-roots)==1 for w in t['x'][24:])
        arms=r['arms']
        initial=arms['start']
        assert set(arms)=={'start','reopen','beam','fresh','repeat','neutral','truncate','frozen'}
        assert initial['body']==arms['frozen']['body']
        true=world[0]
        for label,item in arms.items():
            src=label if label in parents else 'real'
            t=tapes[src]
            assert item['source']==src and item['work']['input']==t['sha']
            assert item['work']['orders']==len(t['x'])
            charged=[] if label in ('start','beam','fresh') else [initial['cumulative']]
            q,_=judge.release(t,item,previous=charged)
            values[k+'/'+label].append(q)
            costs[label].append(total(item['charge'],item['score']['fee']))
            if label=='beam':
                beam_meter(item['body']['s'],item['work'],t['x'],t['y'],stats)
            if label in ('reopen','fresh','beam'):
                stats[f'{k}/{label}/alias']+=int(not shortest(true,item['body']['s']))
        x=tapes['real']['x']
        observed=W.signal(true,x)[0]
        def mismatch(arm):
            return W.signal(arms[arm]['body']['s'],x)[0]!=observed
        old=mismatch('start')
        fresh=mismatch('reopen')
        differences=np.flatnonzero(old)
        first=[int(v)for v in divmod(differences[0],8)] if len(differences) else None
        assert r['first']==first and r['late']==bool(first and first[0]>=24)
        assert r['revealed']==old[24:].sum() and r['remaining']==fresh[24:].sum()
        onset[k].append(first)
        stats[k+'/late']+=int(r['late'])
        stats[k+'/revealed']+=r['revealed']
        stats[k+'/remaining']+=r['remaining']
        stats[k+'/same_rebuild']+=int(arms['reopen']['body']['s']==arms['fresh']['body']['s'])
    return dict(summary(stats,values,costs),onset=onset)


def tables():
    import gzip
    with gzip.open(W.HERE/'supplement.json.gz') as f:
        report=json.load(f)
    grades=defaultdict(list)
    billed=defaultdict(list)
    side=defaultdict(lambda:defaultdict(list))
    identified=[]
    for stage in ('cuts','reuse','late'):
        for r in data(stage):
            k=r['k']
            def retain(key,a,score):
                grades[k+'/'+key].append(score['q'])
                billed[key].append(total(a['charge'],score['fee']))
            if stage=='cuts':
                for m,a in r['arms'].items():
                    for n,s in a['scores'].items():
                        retain('cuts/'+m+'/'+n,a,s)
            elif stage=='late':
                if r['late']:
                    identified.append([r['g'],k])
                for label,t in r['tapes'].items():
                    if label!='repeat':
                        billed['late/buy/'+label].append(t['increment'])
                for m,a in r['arms'].items():
                    retain('late/'+m,a,a['score'])
                    if r['late']:
                        side[k][m].append(a['score']['q'])
            else:
                for m in ('fit','buy','stripping','head'):
                    billed['reuse/donor/'+m].append(r['donor'][m])
                for case in ('good','bad'):
                    billed['reuse/'+case+'/buy'].append(r[case]['tape']['cost'])
                    for m,a in r[case]['arms'].items():
                        retain('reuse/'+case+'/'+m,a,a['score'])
    assert identified==report['late'] and side==report['subset']
    for u,v in grades.items():
        assert v==report['scores'][u] and fsum(v)/8==report['means'][u]
    for key,v in billed.items():
        assert total(*v)==report['cost'][key]
    contrasts=0
    for key,v in report['comparisons'].items():
        k,source,*tail=key.split('/')
        if source not in ('late','cuts','reuse'):
            continue
        width=2 if source=='cuts' else 1
        prefix='/'.join([k,source,*tail[:-2*width]])+'/'
        ref=grades[prefix+'/'.join(tail[-2*width:-width])]
        rival=grades[prefix+'/'.join(tail[-width:])]
        gaps=[a-b for a,b in zip(ref,rival,strict=True)]
        assert v['pairs']==gaps and v['difference_pp']==100*fsum(gaps)/8
        assert v['wins']==sum(t>0 for t in gaps) and v['losses']==sum(t<0 for t in gaps)
        assert v['lower']==-100 and v['upper']==100
        contrasts+=1
    assert contrasts==115
    return dict(contrasts=contrasts,score_rows=len(grades),costs=len(billed),first_late=len(identified))


def main():
    start=time.process_time()
    rows=list(zip(*[data(k+'-rival')for k in ('buy','beam','grade-beam')],strict=True))
    out=cuts(rows)
    for t,f,r in rows:
        a=f['arms']['beam']
        beam_meter(a['s'],a['work'],t['x'][:16],t['y'][:16],out['log'])
    receipt=dict(cuts=out,transfer=transfer(rows),late=late(),tables=tables())
    receipt['seconds']=time.process_time()-start
    print(json.dumps(receipt,sort_keys=True,indent=1))


if __name__=='__main__':
    main()
