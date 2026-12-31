"""Read sealed conventional records. No native solver, host or training imports."""
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import permutations,product
import base64
import json
import lzma
import math
from pathlib import Path
import sys

import numpy as np
from runoff.review import check_flows as f
from runoff.review import check_panel as p

check=f.check
EDGES=list(permutations(range(8),2))
DISJOINT=np.array([(i,j) for i,u in enumerate(EDGES)
                   for j,v in enumerate(EDGES) if i<j and set(u).isdisjoint(v)])
MATCHINGS=np.array([[EDGES.index(t[j:j+2]) for j in range(0,8,2)]
                    for t in permutations(range(8)) if list(t[::2])==sorted(t[::2])])
PHASES=('16','32','0')
TAGS=('posterior','profile')
STAGES=((16,16),(16,32),(32,32))


def sealed(root):
    manifest=json.loads((root/'manifest.json').read_bytes())
    parts=[]
    for i,key in enumerate(manifest['pieces']):
        packed=(root/f'{i}.xz.b64').read_bytes()
        check(f.sha(packed)==key,'archive piece')
        parts.append(base64.b64decode(packed))
    buf=lzma.decompress(b''.join(parts))
    records=json.loads(buf)
    check(len(buf)==manifest['size'] and f.sha(buf)==manifest['sha'] and
          f.canonical(records)==buf and len(records)==manifest['files'],'archive integrity')
    return records


def tapes(root):
    _,initial=p.read(root)
    for i,(g,b,k) in enumerate(product(range(82100,82108),p.BUYERS,f.KINDS)):
        ids=(g,k,b)
        r=p.member(initial,i,ids,'buy')
        locks=p.member(initial,i,ids,'lock')
        check(r['bill']==f.bill(r['x']),'base charges')
        yield ids,r,locks
    flood=json.loads((root/'review/flood_tapes.json').read_bytes())
    for src,(g,k) in zip(flood,product(range(82100,82108),f.KINDS),strict=True):
        row=src['record']
        check((g,k)==(src['key'],src['kind']),'flood identity')
        for n in (16,32):
            h=str(n)
            log=list(zip(row['x'][:n],row['y'][:n],strict=True))
            check(src['charges'][h]==f.bill(row['x'][:n]),'flood charge')
            check(src['locks'][h]==f.sha([log,row['choices'][h]]),'flood prefix')
        yield (g,k,'flood'),row,None


@lru_cache(None)
def cardinalities(words):
    # Independent vectorized signatures for every capacity pair. Each row in
    # bank is keyed by (ordered endpoints, two capacities, paid word).
    u,v=np.array(EDGES,dtype='i2').T[:,:,None,None]
    a,b=np.array(list(product(range(2,7),repeat=2)),dtype='i2').T[:,None,:,None]
    cost=Counter()
    data,lengths=p.packed(words)
    for delayed in (False,True):
        inbound=spill=resident=released=0
        for j,raw in enumerate(data):
            i=raw//18
            vol=raw%18//2
            d=raw%2
            quantity=np.maximum(0,inbound-d)+(u==i)*vol
            inbound=np.minimum(quantity,a)
            pending=quantity-inbound
            quantity=np.maximum(0,resident-d)+(v==i)*vol+(spill if delayed else pending)
            resident=np.minimum(quantity,b)
            released=released+(j<lengths)*(quantity-resident)
            spill=pending
        counts=np.array([len(set(v.tobytes() for v in row)) for row in released])
        cells=np.sort(counts[MATCHINGS],axis=1)
        pairs=counts[DISJOINT]
        cost.update(cells=int(cells.prod(axis=1).sum()),
                    blocks=int(cells[:,:2].prod(axis=1).sum()),
                    dot_products=int(pairs.prod(axis=1).sum()),
                    aliases=int(1400-counts.sum()),edge_responses=len(words)*1400,
                    expanded_structures=len(cells)*(5**8))
    cost['bound_tests']=cost['blocks']
    cost['blocks']+=2
    return cost


def costs(b,n,words):
    computed=cardinalities(tuple(map(tuple,words)))
    for k,t in computed.items():
        check(b[k]==t,'wrong count '+k)
    check(0<=b['bounded_cells']<=b['cells'] and 0<=b['rounded_cdf_additions']<=b['blocks'],
          'illegal bounded count')
    draws=b['posterior_draws']
    check(0<=draws<=3072 and sum(b['posterior_counts'])==draws,'draw count')
    check(b['proposals']==draws+b['outside_gain']+b['other_rejections']
          and 0<=b['outside_gain']<=b['normal_proposals']<=b['proposals']<=300000,'draw budget')
    check(len(bytes.fromhex(b['draw_sha256']))==32,'draw commitment')
    check((draws==3072 and not b['sampling_cap']) or
          (b['proposals']==300000 and b['sampling_cap']),'draw cap')
    if b.get('profile_fallback'):
        check(draws<96,'unjustified fallback')
        return
    a,t,r=b['decision_sets']
    check((a,t,r)==(draws//4,draws//2-draws//4,draws-draws//2),'decision partition')
    cv,held=b['practice_lines']
    check((cv,held)==(384,640),'decision counts')
    check(b['decision_table_lines']==n+cv+held and b['decision_table_edges']==2800*(n+cv+held),
          'table work')
    check(b['unique_evaluations']+b['duplicates']==b['candidates'],'selection work')
    m=b['unique_evaluations']
    queries=(m-b['finalists'])*cv+b['finalists']*held
    check(b['risk_queries']==queries and b['decision_forecasts']==m*n+queries+t*cv+r*held,
          'risk work')


def cost_of(m,x,y):
    check(m==f.topology(m),'candidate grammar')
    z=[f.trace(m,w)[-1] for w in x]
    dot=math.fsum(a*b for a,b in zip(z,y,strict=True))
    h=sum(v*v for v in z)
    beta=math.copysign(min(1.15,max(.85,abs(dot)/max(h,1))),dot)
    return p.profile(z,y),beta,z


def verify(row,ids,tape,lock,h,total):
    n=int(h)
    x,y=tape['x'][:n],tape['y'][:n]
    b=row['bill']
    check(row['prefix']==f.sha([x,y]),'signed prefix')
    check(set(row['models'])==set(row['sha'])==set(TAGS),'tags')
    costs(b,n,x)
    witness=[]
    for i,(model,gain,sse) in enumerate(zip(
            b['profile_minima'],b['profile_coefficients'],b['profile_sse'],strict=True)):
        check(model[0] in [('Keep','Flip'),('Local',),('Direct',),('Transit',)][i],'profile type')
        loss,coef,z=cost_of(model,x,y)
        check(abs(loss-sse)<1e-8,'witness SSE')
        if any(z):
            f.near(gain,coef)
        check(abs(math.fsum((gain*t-u)**2 for t,u in zip(z,y))-sse)<1e-8,'coefficient')
        witness.append(loss)
    winner=min(range(4),key=b['profile_sse'].__getitem__)
    m=b['profile_minima'][winner]
    check(row['models']['profile']==(['Keep',[],[]] if m[0]=='Flip' else m),'pooled winner')
    for tag in TAGS:
        model=row['models'][tag]
        check(row['sha'][tag]==f.sha(f.assemble(model)),'program commitment')
        loss,_,z=cost_of(model,x,y)
        check(min(witness)<=loss+1e-8,'chosen candidate improves on minimum')
        if tag=='posterior' and not b.get('profile_fallback'):
            f.near(f.fit(z,y),b['decision_head'])
    if lock is not None:
        check(lock[h]['prefix']==row['prefix'],'tape differs from earlier lock')
        prior=lock[h]['models'].values()
    else:
        prior=[tape['choices'][h]]
    for model in prior:
        loss,_,_=cost_of(model,x,y)
        i={'Keep':0,'Flip':0,'Local':1,'Direct':2,'Transit':3}[model[0]]
        check(witness[i]<=loss+1e-8,'previous method beats that law minimum')
        total['earlier_checks']+=1
    true,_=f.draw(*ids[:2])
    loss,_,_=cost_of(f.topology(true),x,y)
    i={'Keep':0,'Flip':0,'Local':1,'Direct':2,'Transit':3}[true[0]]
    check(witness[i]<=loss+1e-8,'source graph beats reported minimum')
    total['source_checks']+=1
    total['locks']+=1
    total['witnesses']+=len(witness)
    total['sampling_caps']+=int(b['sampling_cap'])
    total['fallbacks']+=int(b.get('profile_fallback',False))
    for index in ('cells','bounded_cells','proposals','posterior_draws','candidates','duplicates',
                  'expanded_structures','rounded_cdf_additions','cell_replays','edge_responses',
                  'dot_products','blocks','decision_forecasts','risk_queries'):
        total[index]+=b[index]


def grade(ids,tape,locks,grade,total,seen):
    g,k,b=ids
    model,gain=f.draw(g,k)
    # Replay only the previously committed assessment histories for this group.
    q=f.goals(g)
    target=[gain*f.trace(model,w)[-1] for w in q]
    check(grade['truth']==f.sha(target) and set(grade['steps'])=={'16','32'},'target')
    x,y=tape['x'],tape['y']
    lines=x+q
    records={}
    for h in ('16','32'):
        rows=grade['steps'][h]
        check(set(rows)==set(TAGS+('oracle',)),'arms')
        for tag,m in dict(locks[h]['models'],oracle=f.topology(model)).items():
            raw=f.assemble(m)
            sha=f.sha(raw)
            row=rows[tag]
            check(row['sha']==sha and row['size']==len(raw),'graded graph')
            if tag!='oracle':
                check(locks[h]['sha'][tag]==sha,'graph changed')
            if sha not in records:
                machine=p.machine(raw,lines)
                direct=[f.trace(m,w) for w in lines]
                for j,counts in enumerate(direct):
                    check(machine[j,:len(counts)].tolist()==counts,'execution trace')
                records[sha]=[v[-1] for v in direct]
                total['machine_steps']+=sum(map(len,lines))
            z=records[sha]
            check(f.sha(z)==row['counts'],'count vector')
            check(set(row['fits'])==({'16','32'} if h=='16' else {'32'}),'fitting budget')
            for refit,detail in row['fits'].items():
                p.grade_one(detail,z,y,int(refit),gain,target,total)
                seen[(b,k,tag,int(h),int(refit))].append(detail['score'][0])
    total['grades']+=1


def run(folder,root=None,partial=False):
    strong=sealed(folder/'pooled') if root is None else {
        file.name:json.loads(file.read_bytes()) for file in root.iterdir()
        if file.is_file() and file.suffix in ('.0','.16','.32')}
    wanted={f'{j:03}.{h}' for j in range(160) for h in PHASES}
    check((set(strong)<=wanted if partial else set(strong)==wanted),'receipt set')
    total=Counter()
    seen=defaultdict(list)
    timings=[]
    for j,(ids,tape,old) in enumerate(tapes(folder)):
        g,k,b=ids
        x,y=tape['x'],tape['y']
        check(len(x)==len(y)==32 and x[:2]==[[4],[22]],'opening')
        m,s=f.draw(g,k)
        check(f.canonical(f.measurements(m,s,g,x))==f.canonical(y),'paired sensor')
        rows={}
        for h in PHASES:
            name=f'{j:03}.{h}'
            if name not in strong:
                continue
            record=strong[name]
            check(record['ix']==list(ids) and f.sha(record['data'])==record['sha'],'seal '+name)
            rows[h]=record['data']
            if h=='0':
                grade(ids,tape,rows,rows[h],total,seen)
            else:
                verify(rows[h],ids,tape,old,h,total)
                t=record['timing']
                check(0<t['enumeration_cpu_ns']<=t['cpu_ns']<=t['cpu']*1e9+1e4 and
                      0<t['cpu']<=record['cpu']+.001 and record['wall']>0 and record['peak']>0,
                      'clock fields')
                timings.append((t['cpu_ns'],record['peak']))
    summary={}
    for buyer,case,tag,u,v in sorted(seen):
        key='/'.join((buyer,case,tag))
        summary.setdefault(key,[]).append(sum(seen[buyer,case,tag,u,v]))
    if not partial:
        check(total['locks']==320 and total['grades']==160 and total['fits']==1440
              and all(len(q)==8 for q in seen.values()),'coverage')
    return dict(archive=f.sha(strong),counts=total,hits=summary,
                cpu_ns=sum(t for t,_ in timings),above_three=sum(t>3e9 for t,_ in timings),
                max_cpu_ns=max(t for t,_ in timings),peak_kib=max(m for _,m in timings))


if __name__=='__main__':
    args=sys.argv[1:]
    files=[Path(w) for w in args if w!='--partial']
    print(f.canonical(run(*files,partial='--partial' in args)).decode())
