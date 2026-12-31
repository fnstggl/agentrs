"""Independent weighted D01 exports and scored traces."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import acquire_read as a
else:
    import acquire_read as a
m,t,b=a.m,a.t,a.b
check=m.check
PRACTICE=('weighted','six','width','warm','untrained','shuffle','all_initial','same_initial')
REFERENCE=('known','broad')
SURGERY=('wcut','wsham','wrestore')
NAMES=(*PRACTICE,*REFERENCE,*SURGERY)
PLAIN=tuple((9+(i//1024)*16,i%1024) for i in range(2048))
SMALL=tuple(PLAIN[i] for i in b.INDEX)


def nearest(units):
    check(0<=units<=120,'total')
    d,r=divmod(units,20)
    return d+int(r>=10)


def build(terms,w):
    check(1<=len(terms)<=12 and len(terms)==len(w) and
          all(type(n) is int and 0<=n<=120 for n in w) and sum(w)==120,'weights')
    nodes=[]
    def add(*args):
        z=list(args)
        if z not in nodes:
            nodes.append(z)
        return nodes.index(z)
    def select(gate,yes,no):
        return add('select',gate,yes,no)
    token=add('input')
    key=add('gather',token,[j//2 for j in range(21)])
    flag=add('gather',token,[0,1]*10+[0])
    total=add('constant',0)
    for i,((r,p),weight) in enumerate(zip(terms,w,strict=True)):
        t.valid(r,p)
        addr=add('read',2*i)
        prior=add('read',2*i+1)
        eligible=add('compare',add('gather',key,[int(bool(p&(1<<j))) for j in range(11)]),
                     add('constant',1))
        blank=add('compare',addr,add('constant',-1))
        equal=add('compare',addr,key)
        for j,(before,now) in enumerate(((addr,key),(prior,flag))):
            selector=r>>(j*3)
            rest=select(equal,now if selector&2 else before,now if selector&4 else before)
            case=select(blank,now if selector&1 else before,rest)
            add('write',2*i+j,select(eligible,case,before))
        total=add('combine',total,add('affine',prior,weight,0))
    readout=add('gather',total,list(map(nearest,range(121))))
    return m.canonical(dict(nodes=nodes,initial=[-1,0]*len(w),out=readout))


def decode(record,words):
    terms=record['terms']
    w=record['w']
    raw=build(terms,w)
    check(raw==record['raw'].encode() and m.sha(raw)==record['sha'] and len(raw)==record['bytes'],
          'raw graph')
    z,c=m.run(raw,words)
    check((c['cells'],c['nodes'])==(record['cells'],record['ops']),'limits')
    terms=[t.outputs(tuple(u),words) for u in terms]
    total=[sum(v*f for v,f in zip(w,answers)) for answers in zip(*terms)]
    check(list(map(nearest,total))==z,'integer votes')
    return z,total,c


def ready(training,h):
    weights=t.weights(training,h)
    crossing=t.crossing(weights)
    subsets={name:crossing['live'][1] for name in ('weighted','six','width','warm','same_initial')}
    for key,src in [('untrained','initial'),('shuffle','shuffle'),('all_initial','all_initial')]:
        subsets[key]=crossing[src][1]
    vocab=t.codebook(training)
    pools={key:[vocab[0]]+[vocab[i] for j in selection for i in range(120*j+1,120*j+121)]
           for key,selection in subsets.items()}
    pools.update(known=SMALL,broad=PLAIN)
    return weights.tolist(),subsets,pools


def plan(part,aux,base,known):
    weights,subsets,pools=aux
    allmodels=part['models']
    bill=part['bill']
    check(set(allmodels)==set(NAMES) and set(bill['programs'])==set(pools),'names')
    check(bill['prior']==weights and bill['population']==known['bill']['prior'],'inference')
    proposal=base['bill']['choices']['live']
    check(bill['first']=={k:v for k,v in proposal.items() if k not in ('index','steps')},
          'initialization')
    charges=Counter()
    for name,pool in pools.items():
        select=bill['programs'][name]
        v,w=select['v'],select['w']
        check(all(type(i) is int and 0<=i<len(pool) for i in v) and len(v)<=
              (6 if name=='six' else 12),'width')
        if name in subsets:
            check(select['clauses']==subsets[name],'pool')
        if name=='width':
            check(w==[10]*12,'equal')
        if name=='warm':
            _,initial,initial_weights=select['stages'][0]
            check([list(pool[j]) for j in initial]==base['models']['live']['terms']
                  and initial_weights==[20]*6,'warm')
        check([select['loss'],v,w] in select['stages'] and
              select['loss']<=min(z[0] for z in select['stages'])+1e-12,'best')
        check(allmodels[name]['terms']==[list(pool[j]) for j in v] and allmodels[name]['w']==w,'export')
        charges.update(select['work'])
    check(all(charges[k]==n for k,n in bill['work'].items()) and
          set(bill['work'])=={'offers','pairs','replacements'} and
          bill['bytes']==sum(s['bytes'] for s in allmodels.values()),'charges')
    live=allmodels['weighted']
    terms=live['terms']
    active=[i for i,(r,p) in enumerate(terms) if r%2 and (r,p)!=t.START]
    check(bill['active']==active,'affected')
    cut=t.revised(terms,'cut')
    revert=[[r+int(i in active),p] for i,(r,p) in enumerate(cut)]
    for label,want in zip(SURGERY,(cut,t.revised(terms,'sham'),revert)):
        q=allmodels[label]
        check((q['terms'],q['w'],q['cells'],q['ops'])==
              (want,live['w'],live['cells'],live['ops']),'intervention')
    check(allmodels['wrestore']==live,'identity')
    if active:
        check(len({allmodels[k]['sha'] for k in ('weighted','wcut','wsham')})==3,'distinct')
    charges.update(bytes=bill['bytes'],initializer=bill['first']['evaluated'],
                   active=len(active),positive_slots=sum(live['w'][j]>0 for j in active),
                   active_mass=sum(live['w'][j] for j in active))
    return charges


def single(learning,aux,tag,row,fit,learned,search,grade):
    g,k=row['g'],row['k']
    x,y=m.history(row,tag)
    words=m.goals(g)
    goal=m.truth(g,k,words)
    inputs=tuple(map(tuple,x+words))
    h=(g-593400)%4
    check(learned['h']==fit['h']==h and fit['source']==learning==learned['source'],'history')
    check(set(fit['caps'])=={'16','32'} and set(grade['caps'])==set(m.STAGES) and
          all(set(records)==set(NAMES) for records in grade['caps'].values()),'coverage')
    m.allowed(grade['cost'],float('inf'))
    work=Counter()
    greatest=Counter()
    signs=[]
    summaries={}
    for n,label in ((16,'16'),(32,'cold')):
        z=str(n)
        part=fit['caps'][z]
        check(part['sha']==m.sha([x[:n],y[:n]])==learned['caps'][z]['sha']==search['caps'][z]['sha'],
              'commitment')
        eligible=m.allowed(row['cost']) and m.allowed(part['cost'])
        work.update(plan(part,aux[h],learned['caps'][z],search['caps'][z]))
        work.update(fits=1,failed=int(not eligible))
        hits={}
        for name,program in part['models'].items():
            ticks,total,c=decode(program,inputs)
            greatest |= Counter(c)
            work.update(programs=1)
            for stage,paid in ([('16',16),('frozen',32)] if n==16 else [('cold',32)]):
                check(m.assess(program['sha'],ticks,y[:paid],goal,eligible)==grade['caps'][stage][name],
                      'score')
                work.update(predictions=128)
            truth=[120-20*q if y[0] else 20*q for q in goal]
            before=sum((u-v)**2 for u,v in zip(total[32:],truth))
            after=grade['caps'][label][name]['ss']
            ties=sum(z%20==10 for z in total[32:])
            summaries[name,n]=dict(continuous_ss=before,ss=after,ties=ties,terms=len(program['w']),
                positive=sum(w>0 for w in program['w']),denominator=128*120**2)
            hits[name]=(ticks,total)
        check(hits['weighted']==hits['wsham']==hits['wrestore'],'placebo')
        a,b=hits['weighted'],hits['wcut']
        signs.append([sum(i!=j for i,j in zip(a[ix][32:],b[ix][32:])) for ix in (0,1)])
    return work,greatest,signs,summaries


def read(folder,buyer):
    raw=(folder/'learning.json').read_bytes()
    data=json.loads(raw)
    digest=m.sha(raw)
    aux=[ready(data,h) for h in range(4)]
    archives=[m.archive(folder,key,buyer) for key in ('tapes','distill','learned','search','grade-distill')]
    tapes,fits,learned,search,grades=archives
    charges=Counter()
    peak=Counter()
    sensitivity={k:[] for k in m.LAWS}
    aggregate={k:{name:{n:Counter() for n in (16,32)} for name in NAMES} for k in m.LAWS}
    for cases in zip(*archives,strict=True):
        costs,largest,changes,numbers=single(digest,aux,buyer,*cases)
        charges.update(costs)
        peak|=largest
        k=cases[0]['k']
        sensitivity[k].append(changes)
        for (arm,n),entry in numbers.items():
            aggregate[k][arm][n].update(entry)
    return dict(learning=digest,archives=list(map(m.sha,archives)),work=charges,max_graph=peak,
             fit=m.timing([part for f in fits for part in f['caps'].values()]),judge=m.timing(grades),
             sums=aggregate,summary=t.summary(grades),changes=sensitivity)


if __name__=='__main__':
    folder=Path(sys.argv[2]) if len(sys.argv)>2 else Path('resolver')
    print(m.canonical(read(folder,sys.argv[1])).decode())
