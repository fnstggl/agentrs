"""Reconstruct donor interventions and recipient decisions from the public records."""
from collections import Counter,defaultdict
import gzip
import json
import math
import resource
import time
import numpy as np
from despike.review import read_world as W,read_machine as D,read_tape as T
from despike.review.read_world import require,eligible,sha


def total(*b):
    eligible(*b)
    return {k:f(x[k]for x in b)for k,f in (('cpu',sum),('wall',sum),('kib',max))}


def roll(x):
    a=np.asarray(x,dtype='i8')
    return np.lib.stride_tricks.sliding_window_view(a,32,axis=1)[:,:,::-1].reshape(-1,32)


def apply(s,rows):
    inside=np.stack([np.sort(rows[:,a],axis=1)[:,len(a)//2]for a in s],axis=1)
    return np.sort(inside,axis=1)[:,len(s)//2]


def body(s,kind):
    """Independent lowering plus rewiring by age. Removed physically duplicates one age."""
    raw=D.lower(s)
    wire=None
    changed=[a[:]for a in s]
    if len(s)>1 and kind in ('removed','sham'):
        obj=json.loads(raw)
        nodes=obj['nodes']
        inputs=[0]+[i for i,op in enumerate(nodes)if op[0]=='read']
        left,right=[inputs[a] for a in s[0][:2]]
        j=nodes.index(['affine',left,8,0])
        require(nodes[j+1]==['combine',j,right])
        nodes[j+1][2]=left
        if kind=='sham':
            nodes[j][1]=right
        else:
            changed[0][1]=changed[0][0]
        wire=[j,left,right]
        raw=W.binary(obj).decode()
    vm=D.Machine(raw)
    return dict(vm.metadata,raw=raw,s=s),wire,changed


def vmrun(wire,changed,x,tests,proof=False):
    """Execute the actual VM against the externally unrolled shift invariant."""
    vm=D.Machine(wire['raw'])
    require(vm.q==[0]*vm.n and set(vm.stores)==set(range(vm.n)))
    for j,source in vm.stores.items():
        require(vm.ops[source]==(('read',j-1)if j else ('input',)))
    paid=roll(x)
    field=roll(np.vstack(tests))
    samples=np.vstack([paid,field])
    if proof:
        support=sum(wire['s'],[])
        binary=np.zeros((1<<len(support),32),dtype='i8')
        binary[:,support]=7*((np.arange(len(binary))[:,None]>>np.arange(len(support)))&1)
        samples=np.vstack([samples,binary])
    state,pred=vm.step(samples[:,0],samples[:,1:vm.n+1].T)
    require(np.array_equal(state,samples[:,:vm.n].T))
    require(np.array_equal(pred,apply(changed,samples)),'direct median versus executed levels')
    return pred[:len(paid)],pred[len(paid):len(paid)+len(field)]


def score(t,raw,n,c,y,pred,goal,stated):
    a,b=t['x'][:n],t['y'][:n]
    head,errs=W.fit(y[:n*4],np.ravel(b))
    match=W.display(pred,head)==goal
    strata=match.reshape(2,2048).sum(1).tolist()
    eligible(stated['execution'])
    cost=total(c,stated['fee'])
    ok=t['ok']and eligible(cost)
    expected=dict(prefix=sha([a,b]),artifact=raw['sha'],features=pred.astype('u1').tobytes().hex(),
                  head=head,hits=sum(strata),strata=strata,execution=stated['execution'],
                  fee=stated['fee'],ok=ok,q=sum(strata)/4096 if ok else 0.)
    require(W.binary(stated)==W.binary(expected),'grade')
    return cost,errs


def context(g,s,rev):
    tests=W.goals(g)
    clean=W.display(W.clean(s,np.vstack(tests)),rev).ravel()
    return tests,clean


class Record:
    def __init__(self):
        self.rows=[]
        self.counts=Counter()
        self.means=defaultdict(list)
        self.costs=defaultdict(list)
        self.delta=defaultdict(list)
        self.paid=defaultdict(list)

    def add(self,g,k,name,v,fee,extra=()):
        self.rows.append([g,k,name,v['artifact'],v['prefix'],v['head'],v['hits'],v['ok'],
                          v['strata'],sha(v['features'].encode())])
        self.counts['releases']+=1
        self.counts['misses']+=int(not v['ok'])
        self.means[k+'/'+name].append([v['q'],*v['strata']])
        full=total(fee,*extra)
        self.costs[name].append([fee['cpu'],full['cpu'],full['kib']])

    def diff(self,k,name,left,right):
        self.delta[k+'/'+name].append(left['hits']-right['hits'])

    def report(self):
        require(all(len(v)==8 for v in self.means.values()))
        require(all(len(v)==40 for v in self.costs.values()))
        mean={key:[math.fsum(q)/8,sum(a),sum(b),sum(v>=.90 for v in q)]for key,v in self.means.items()
              for q,a,b in [zip(*v)]}
        cost={key:[sum(a),sum(b),max(a),max(b),max(c)]for key,v in self.costs.items()
              for a,b,c in [zip(*v)]}
        return dict(counts=self.counts,mean=mean,cost=cost,deltas=self.delta,paid=self.paid,digest=sha(self.rows))


def donors():
    source={}
    tables=[W.archive(W.HERE,name+'-cover')for name in ('buy','alt','grade-alt')]
    for t,r,z in zip(*tables,strict=True):
        g,k=t['g'],t['k']
        s,h=T.verify(t,'cover')
        require(t['sha']==r['sha']==z['sha'])
        v=r['arms']['rival']
        require(v['prefix']==sha([t['x'][:16],t['y'][:16]]))
        raw,_,spec=body(v['s'],'original')
        require(all(v[j]==w for j,w in raw.items()))
        tests,goal=context(g,s,h)
        y,pred=vmrun(raw,spec,t['x'],tests)
        for n in (16,32):
            score(t,raw,n,v['cost'],y,pred,goal,z['arms']['rival'][str(n)])
        source[g,k]=t,v,z['arms']['rival']
    return source


def cuts(source):
    rec=Record()
    for case in W.archive(W.HERE,'cuts'):
        g,k=case['g'],case['k']
        t,v,old=source[g,k]
        require(t['sha']==case['sha'])
        arms=case['arms']
        require(set(arms)=={'original','removed','sham','restored'})
        tests,goal=context(g,*W.world(g,k))
        for m in ('original','removed','sham','restored'):
            arm=arms[m]
            b,wire,changed=body(v['s'],m)
            require(b==arm['body']and wire==arm['wire'],'operand edit')
            require(arm['charge']==total(v['cost'],arm['fee']))
            require(set(arm['scores'])=={'16','32'})
            paid,pred=vmrun(arm['body'],changed,t['x'],tests,True)
            rec.counts['binary_inputs']+=1<<len(sum(v['s'],[]))
            if m=='original':
                original=pred
            diff=np.flatnonzero(pred!=original)
            first=int(diff[0])if len(diff)else -1
            upper=sum(int(np.bincount(goal[pred==j],minlength=8).max())for j in range(8))
            require(first==arm['first'] and arm['free']==upper)
            require(m=='removed'or not len(diff))
            if m=='removed':
                rec.counts[k+' changed cases']+=int(len(diff)>0)
                rec.counts[k+' changed ticks']+=len(diff)
                rec.counts[k+' arbitrary map misses']+=4096-upper
            if m in ('original','restored'):
                require(v['raw']==b['raw'])
            for n in (16,32):
                q=arm['scores'][str(n)]
                cost,_=score(t,b,n,arm['charge'],paid,pred,goal,q)
                require(q['hits']<=upper)
                name=m+'/'+str(n)
                rec.add(g,k,name,q,cost,(t['cost'],))
                if m=='removed':
                    rec.diff(k,name,old[str(n)],q)
                else:
                    require(all(old[str(n)][key]==q[key]for key in ('features','head','hits','q')))
    return rec.report()


def target(g,k):
    """Fresh group index g, with only the specified translated true block retained."""
    donor,flip=W.world(g-1000,k)
    if len(donor)==1:
        return W.world(g,k)[0],flip^1
    shifted={(j+7)%32 for j in donor[0]}
    stream=iter(int(j)for j in np.random.default_rng([91028,g]).permutation(32)if j not in shifted)
    blocks=[sorted(shifted)]
    for _ in donor[1:]:
        blocks.append(sorted(next(stream)for _ in shifted))
    return sorted(blocks),flip^1


def purchase(t,g,k,s,pol):
    x=T.fixed(g,'cover')[0][:8]
    y=np.array([W.scalar(s,w)for w in x])
    displayed=W.display(y,pol)
    z=((displayed+W.perturb(g)[:8])%8).tolist()
    expect=dict(x=x,y=z,sha=sha([x,z]),moves=296,replies=32,cost=t['cost'],ok=eligible(t['cost']))
    require(W.binary(expect)==W.binary(t),'receiver stream')
    return roll(x),np.ravel(z)


def pack(s,n):
    if n in ('deleted','absent'):
        return b''
    offset=16 if 'misleading'in n else int(n=='wrong')
    ages=[] if len(s)==1 else sorted((v+offset)%32 for v in s[0])
    return bytes([len(ages)]+ages).ljust(6,b'\xff')


def translate(expected,record):
    require(type(record)is str and record==expected.hex(),'packet')
    if not expected:
        return []
    n=expected[0]
    require(len(expected)==6 and n in (0,3,5) and expected[1+n:]==bytes([255]*(5-n)))
    u=list(expected[1:1+n])
    require(u==sorted(set(u)) and all(v<32 for v in u))
    return sorted((v+7)%32 for v in u)


def replace(local,slot,ages):
    original=local[slot]
    lost=sorted(p for p in original if p not in ages)
    clashes=[p for p in ages if p not in original and any(p in g for g in local)]
    rename=dict(zip(clashes,lost[:len(clashes)],strict=True))
    new=[ages]
    for j,block in enumerate(local):
        if j!=slot:
            new.append(sorted(rename.get(q,q)for q in block))
    new.sort()
    W.validate(new)
    return new


def losses(specs,rows,y):
    if not specs:
        return []
    z=np.array([apply(v,rows)for v in specs])
    return np.minimum((z!=y).sum(1),(7-z!=y).sum(1)).tolist()


def local_check(w,rows,y):
    L=w['local']
    require(len(L)==97 and w['stop']is False and w['chains']==48 and w['seed']==93011 and
            w['kind']==0 and sha(L)==w['proposals'])
    for i,s in enumerate(L):
        W.validate(s)
        expected=(1,1)if i==0 else ((3,5)if i<=48 else (5,3))
        require(np.asarray(s).shape==expected)
    single=losses([[[j]]for j in range(32)],rows,y)
    j=int(np.argmin(single))
    require(L[0]==[[j]] and w['lag']==j)
    errors=losses(L,rows,y)
    require(errors==w['errors'],'local losses')
    total_steps,permuted,foreign,inner,improved,accepted=w['rates']
    require(total_steps==2*48*3072)
    steps=total_steps-96
    require(0<=improved<=accepted<=steps and 0<=permuted<=steps)
    require(steps-permuted<=foreign+inner<=2*(steps-permuted))
    errors[0]-=6
    j=int(np.argmin(errors))
    require(w['first']==j)
    return L,errors[j]


def alternatives(local,ages):
    options=[]
    if ages:
        for s in local:
            for j,g in enumerate(s):
                if len(g)==len(ages):
                    options.append(replace(s,j,ages))
    return options


def choose(w,rows,y,local,cost,ages,force):
    options=alternatives(local,ages)
    errors=losses(options,rows,y)
    require(w['count']==len(options)and sha(options)==w['options']and w['ages']==ages)
    require(w['losses']==errors and w['force']is force,'bound candidate ratings')
    require(w['ticks']==len(y)*(32+48*2*3072+len(local)-1+len(options)))
    pick=None
    if errors and (force or min(errors)<=cost-2):
        pick=errors.index(min(errors))
    require(w['borrow']==pick,'borrow guard')
    return local[w['first']]if pick is None else options[pick]


def receiver(source):
    data=json.loads(gzip.decompress((W.HERE/'reuse.json.gz').read_bytes()))
    require([(r['g']-1000,r['k'])for r in data]==W.CASES)
    rec=Record()
    names='absent deleted intact restored wrong misleading always always-misleading'.split()
    for row in data:
        g,k=row['g'],row['k']
        parent,v,grade=source[g-1000,k]
        sender=row['source']
        t=row['tape']
        s,h=target(g,k)
        require(sender==dict(buy=parent['cost'],fit=v['cost'],parent=v['sha'],strip=sender['strip'],
                             head=grade['16']['fee'],message=pack(v['s'],'intact').hex()))
        require(grade['16']['ok'] and eligible(sender['strip']))
        fee=total(sender['buy'],sender['fit'],sender['head'],sender['strip'])
        rows,y=purchase(t,g,k,s,h)
        rec.counts['moves']+=t['moves']
        tests,goal=context(g,s,h)
        arms=row['arms']
        require(set(arms)==set(names))
        anchor=arms['absent']['work']
        local,cost=local_check(anchor,rows,y)
        rec.counts['local_entries']+=len(local)
        for name in names:
            a=arms[name]
            blob=pack(v['s'],name)
            ages=translate(blob,a['message'])
            w=a['work']
            require(all(w[key]==v0 for key,v0 in anchor.items()
                        if key not in ('count','options','force','ages','borrow','losses','ticks')),'local parity')
            selected=choose(w,rows,y,local,cost,ages,name.startswith('always'))
            require(a['body']==body(selected,'original')[0])
            require(eligible(a['send']) and all(a['charge'][j]>=a['send'][j]for j in a['send']))
            paid,pred=vmrun(a['body'],selected,t['x'],tests)
            score_fee,_=score(t,a['body'],8,a['charge'],y=paid,pred=pred,goal=goal,stated=a['score'])
            rec.add(g,k,name,a['score'],score_fee,(t['cost'],fee)if blob else (t['cost'],))
            rec.counts['options_scored']+=len(w['losses'])
            if w['losses'] and not w['force']:
                rec.paid[k+'/'+name].append(cost-min(w['losses']))
            if w['borrow']is not None:
                rec.counts[k+'/'+name+' installed']+=1
            if name not in ('absent','deleted','restored'):
                ref=arms['absent']['score']
                rec.diff(k,name,a['score'],ref)
                if a['score']['q']<ref['q']-.02:
                    rec.counts[k+'/'+name+' harm>.02']+=1
        for a,b in [('absent','deleted'),('intact','restored')]:
            require(all(arms[a][j]==arms[b][j] for j in ('body','work','message')))
            require(all(arms[a]['score'][j]==arms[b]['score'][j]
                        for j in ('features','head','strata','q','artifact','prefix')))
    return rec.report()


def main():
    started=time.process_time()
    source=donors()
    report=dict(cuts=cuts(source),reuse=receiver(source))
    report['reader']=dict(cpu=time.process_time()-started,kib=resource.getrusage(0).ru_maxrss)
    print(json.dumps(report,sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
