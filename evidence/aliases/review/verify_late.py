"""Read-only review of paired late direction measurements and one-bit deployments."""
from collections import Counter
from itertools import product
from pathlib import Path
from random import Random
import gzip
import json
import sys
import numpy as np

if __package__:
    from . import verify_projection as a
else:
    import verify_projection as a

p,r,l,check=a.p,a.r,a.l,a.check
DYNAMIC=r.KINDS[3:]
GROUPS=range(98200,98208)


def question(x,reverse):
    d=int(reverse)
    return [[1,0,x],[d,1],[1-d]]


def early():
    population=[x for x in range(4096) if x.bit_count()==6]
    masks=Random(286).sample(population,20)
    return p.v.OPEN+[p.COPY,p.COPY]+[question(x,False) for x in masks]


def late(x,y):
    check(len(x)==len(y)==24,'shared prefix')
    sign=r.reversal([0,1,1,1],y[:4])
    indices=[j for t in (1,0) for j in range(4,24) if y[j]^sign==t]
    return [question(x[j][0][2],True) for j in indices[:8]],sign


def noisy(g,k,x):
    spec=p.v.source(g,k)
    rng=Random(610000+g)
    return [r.inspect(spec,w)[1]^int(rng.random()<1/16) for w in x]


def limit(t,u):
    check(len(t)==len(u)>0 and all(v in (0,1) for v in [*t,*u]),'paired goals')
    d=sum(a^b for a,b in zip(t,u,strict=True))
    return d,2*len(t)-min(d,len(t)-d)


def data(folder,name):
    raw=gzip.decompress((folder/f'{name}.json.gz').read_bytes())
    rows=json.loads(raw)
    check(raw==r.canonical(rows),'archive encoding')
    return rows


class Prior:
    def __init__(self,folder,load=True):
        self.bank=l.Space()
        self.terms=np.ascontiguousarray(self.bank.rules.T,dtype=np.int32)
        self.negative=(1<<np.array([z[2] for z in l.TRIPLES])[self.terms]).sum(0,dtype=np.int32)
        config=json.loads((folder/'setup-delayed.json').read_text())
        expected=a.signatures(folder,config)
        self.signatures=expected
        self.models=a.snapshots(folder.parent/'work'/'.cache'/'aliases'/'models',expected) if load else None

    def infer(self,x,y):
        n=len(y)
        err=np.zeros((2,l.N),np.uint8)
        slate=np.zeros(1028,np.uint8)
        for w,v in zip(x,y,strict=True):
            l.table_step(self.bank,w,v,err,slate)
        hist,minimum=l.group(n,err,slate)
        masses=list(map(sum,hist))
        k=masses.index(max(masses))
        sign=int(hist[k][1]>hist[k][0])
        mean=np.zeros(79)
        obs=[]
        if k>=2:
            for w,t in zip(x,y,strict=True):
                obs.extend(a.observe(k,sign,w,t))
            mean=a.coefficients(self.terms,self.negative,err[k-2],n,masses[k])
        state,beta=a.evidence(obs)
        return dict(k=k,kind=l.LAWS[k],sign=sign,mass=masses,signs=hist[k],values=obs,
                    state=state,beta=beta,mean=mean,err=err,slate=slate,minima=minimum)


def pair_tapes(g,rows):
    check([(row['g'],row['k']) for row in rows]==[(g,k) for k in DYNAMIC],'twins')
    for row in rows:
        d=row['tape']
        k=row['k']
        x,y=d['x'],d['y']
        check(len(x)==len(y)==32 and x[:24]==early(),'early probes')
        check(y==noisy(g,k,x) and d['prices']==r.price(x),'readings')
        tail,s=late(x[:24],y[:24])
        check(x[24:]==tail and d['sign']==s,'reverse choices')
        extra=[[[0]]]*16
        check(d['nx']==extra and d['extra']==r.price(extra) and
              d['ny']==noisy(g,k,x[:16]+extra)[16:],'clone')
    u,v=[row['tape'] for row in rows]
    check(u['x']==v['x'] and u['y'][:24]==v['y'][:24] and u['ny']==v['ny'],'common evidence')
    spec=p.v.source(g,DYNAMIC[0])
    opposite=p.v.source(g,DYNAMIC[1])
    check(spec[1:]==opposite[1:],'common parameters')
    on=[int(r.predicate(spec[1],w[0][2])) for w in u['x'][24:]]
    check([t^z for t,z in zip(u['y'][24:],v['y'][24:],strict=True)]==on,'paired late flips')
    for name in ('frozen','suppress','replay','neutral'):
        check(rows[0]['runs'][name]==rows[1]['runs'][name],'same evidence, different decision')
    check(all(rows[i]['runs']['swapped']==rows[1-i]['runs']['revised'] for i in range(2)),
          'interchanged decisions')
    return on


def selected(twin,other):
    t=twin['tape']
    x,y=t['x'],t['y']
    return dict(frozen=(x[:16],y[:16]),suppress=(x[:24],y[:24]),revised=(x,y),
                restore=(x,y),swapped=(x,y[:24]+other['tape']['y'][24:]),
                replay=(x[:16]*2,y[:16]*2),neutral=(x[:16]+t['nx'],y[:16]+t['ny']))


def ordinary(out,x,y,prior,posterior,totals,check_risk):
    p.selected(dict(x=x,y=y),out,len(y),'late')
    l.verify_choices(prior.bank,out,len(y),posterior['mass'],posterior['minima'],
                     posterior['err'],posterior['slate'])
    if check_risk:
        from aliases.review import pool_audit as risk
        post=risk.Distribution()
        for word,v in zip(x,y,strict=True):
            post.accept(word,v)
        choice,work=risk.decision(post,x,y,totals)
        check(choice==out['models']['posterior'] and out['models']['full']==work['best_full']
              and all(out['work'][j]==value for j,value in work.items()),'posterior risk')
        totals.update(risk_fits=1,program_lines=work['program_lines'])


def learned(record,post,x,y,weights):
    check(record['prefix']==r.sha([x,y]) and record['n']==len(y) and
          [record[v] for v in ('mode','sign','mass')]==
          [post[v] for v in ('kind','sign','mass')],'learned evidence')
    if weights:
        # These probes yield only unit or zero weight for every term.
        check(all(t[2]==1 for t in post['values']),'simple support')
        count=len(post['values'])
        scale=max(1,count)**.5
        state=np.rint(post['state']*scale).astype(np.float32)/np.float32(scale)
        check(record['coeff']==a.forward(state,weights['live']),'conditional coefficients')


def graph(kind,q):
    from lab.aliases import build
    return (build(kind,weights=q) if kind in DYNAMIC else build(kind)).dump().encode()


def grade_row(prior,bank,twin,other,saved,words,target,totals,check_risk):
    if __package__:
        from . import verify_written as gates
    else:
        import verify_written as gates
    g,k=twin['g'],twin['k']
    check((saved['g'],saved['k'])==(g,k),'grade join')
    failed=p.over(twin['cost']) or p.over(twin['bill'])
    p.over(saved['cost'])
    arms=saved['arms']
    actual=twin['runs']
    restart=twin['restart']
    histories=selected(twin,other)
    check(set(actual)==set(histories) and actual['revised']==actual['restore']==restart['fresh'],
          'restoration and cold decision')
    x,y=histories['revised']
    inputs=x+histories['neutral'][0][16:]+words
    programs={}
    for name,(xs,ys) in histories.items():
        key=r.sha([xs,ys])
        if key not in bank:
            bank[key]=prior.infer(xs,ys)
        post=bank[key]
        learned(actual[name],post,xs,ys,prior.models)
        if name in ('frozen','suppress','replay','neutral'):
            check(post['mass'][2]==post['mass'][3],'direction ambiguity')
        programs[name]=(post['kind'],actual[name]['coeff'])
    reference=bank[r.sha([x,y])]
    q=a.integer(320*reference['mean']) if reference['kind'] in DYNAMIC else []
    check(q==restart['projection']['coeff'],'projection')
    programs.update(fresh=programs['revised'],projection=(reference['kind'],q))
    base=restart['ordinary']
    ordinary(base,x,y,prior,reference,totals,check_risk)
    cache={}
    export={}
    for name,(law,w) in programs.items():
        row=actual[name] if name in actual else restart[name]
        raw=graph(law,w)
        check(row['raw'].encode()==raw and r.sha(raw)==row['hash'],'conditional artifact')
        if raw not in cache:
            cache[raw]=gates.execute(law,raw,w,'intact',inputs)[0]
            totals.update(gate_checks=4096*int(law in DYNAMIC))
        export[name]=raw
    for name,model in base['models'].items():
        raw=p.compiled(model)
        check(raw==base['raw'][name].encode() and r.sha(raw)==base['programs'][name],'cold artifact')
        if raw not in cache:
            cache[raw]=p.deploy(raw,model,inputs)
        export[name]=raw
    extra={'16':'frozen','neutral_own':'neutral','replay_own':'replay'}
    check(set(arms)==set(extra)|set(export),'score coverage')
    for name,z in arms.items():
        raw=export[extra.get(name,name)]
        bits=cache[raw]
        observations=y
        paid=bits[:32]
        if name in extra:
            observations=histories[extra[name]][1]
            paid={'16':bits[:16],'neutral_own':bits[:16]+bits[32:48],
                  'replay_own':bits[:16]*2}[name]
        result=p.fitted(z,paid,bits[48:],observations,target,r.sha(raw),failed)
        if name in ('full','posterior'):
            check(result['head']==base['work']['reverse' if name=='posterior' else 'full_reverse'],
                  'proxy calibration')
        totals.update(deployments=1,paid=len(paid),goals=len(target),failed=int(failed),
                      ties=int(2*result['err']==len(paid)))
    check(arms['revised']==arms['fresh']==arms['restore'],'exact result replay')
    totals.update(distinct_graphs=len(cache),mode_correct=int(actual['revised']['mode']==k),
                  role_changed=int(actual['revised']['mode']!=actual['suppress']['mode']),
                  byte_changed=int(actual['revised']['hash']!=actual['suppress']['hash']))
    return {name:t['hits'] for name,t in arms.items()}


def run(folder,load,risk):
    paired=data(folder,'reopen')
    grades=data(folder,'late-grades')
    check([d['g'] for d in paired]==list(GROUPS) and len(grades)==16,'full pairs')
    prior=Prior(folder,load)
    sums={k:Counter() for k in DYNAMIC}
    costs={k:[] for k in ('tape','branch','cold','grade')}
    prices={'actual':Counter(),'neutral':Counter()}
    rows=[]
    totals=Counter()
    for h,item in enumerate(paired):
        g=item['g']
        twins=item['rows']
        costs['tape'].append(item['price'])
        on=pair_tapes(g,twins)
        words=p.v.goals(g)
        bank={}
        targets=[]
        hits=[]
        modes=[]
        for j,twin in enumerate(twins):
            k=twin['k']
            grade=grades[2*h+j]
            costs['grade'].append(grade['cost'])
            costs['branch'].append(twin['bill'])
            costs['cold'].append(twin['cost'])
            prices['actual'].update(twin['tape']['prices'])
            prices['neutral'].update(twin['tape']['extra'])
            target=[r.inspect(p.v.source(g,k),w)[1] for w in words]
            targets.append(target)
            hits.append(grade_row(prior,bank,twin,twins[1-j],grade,words,target,totals,risk))
            sums[k].update(hits[-1])
            modes.append([twin['runs'][name]['mode'] for name in ('frozen','suppress','revised')])
        diff,bound=limit(*targets)
        joint={u:hits[0][u]+hits[1][u] for u in hits[0]}
        common=('16','frozen','suppress','neutral','neutral_own','replay','replay_own')
        check(max(joint[name] for name in common)<=bound,'paired bound')
        totals.update(ceiling=bound,revised=joint['revised'],twin_signal=int(any(on)),
                      reverse_fires=sum(on),pairs=1,exceeds=int(joint['revised']>bound))
        rows.append(dict(g=g,reverse=on,modes=modes,target_gap=diff,ceiling=bound,
                         revised=joint['revised'],frozen=joint['frozen'],hits=hits))
    expense={key:dict(cpu=round(sum(z['cpu'] for z in vv),6),over=sum(p.over(z) for z in vv),
                      peak=max(z['kib'] for z in vv)) for key,vv in costs.items()}
    return dict(totals=totals,hits=sums,prices=prices,costs=expense,pairs=rows,
                snapshots=load,sources=[r.sha(paired),r.sha(grades)])


if __name__=='__main__':
    args=[z for z in sys.argv[1:] if not z.startswith('--')]
    folder=Path(args[0]) if args else Path('aliases')
    print(r.canonical(run(folder,'--archive-only' not in sys.argv,
                          '--skip-risk' not in sys.argv)).decode())
