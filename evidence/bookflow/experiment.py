"""First event ledger pilot. Hold all task identity outside inference."""
import base64
import json
import lzma
from pathlib import Path
from random import Random
from time import process_time,monotonic
import resource
import sys
import numpy as np
from lab.graph import Program,check
from work.route import canonical,digest,commit_once
from . import host
from .compile import build,flatten
from .inverse import prepare,reduce_bank,choose,select,specs,size,BASE

ROOT=Path(__file__).parent
TMP=ROOT/'.cache'
BUYERS=('passive','fixed','feedback')
GROUPS=range(8)


def cases(h):
    rng=Random(9855930+h)
    q,p,a,b,c=rng.sample(range(8),5)
    f,g,w,u=rng.sample(range(1,8),4)
    for kind in ('status','balance'):
        for j,(src,tgt) in enumerate([(p,b),(b,p)]):
            spec=(kind,q,src,a,tgt)
            yield kind,j,spec+((f,g,w) if kind=='status' else (c,f,g,w,u))
    for s in [BASE,('invert',),('wire',w)]:
        yield s[0],0,s


def draw(h,phase,count,length=12,turn=0):
    rng=Random(f'ledger-dev-v1/{h}/{phase}/{turn}')
    out=[]
    for i in range(count):
        rows=[]
        for j in range(length):
            ids=[rng.randrange(4) for _ in range(8)]
            flags=[rng.randrange(2) for _ in range(8)]
            if phase=='commission':
                ids=[ids[0]]*8
                if i==0 and j<2:
                    flags=[j]*8
            if phase=='spread':
                if j%4==0:
                    table=[rng.sample(range(4),4) for _ in range(8)]
                ids=[col[j%4] for col in table]
            rows.append(ids+flags)
        out.append(rows)
    return out


def pilot_inputs(h):
    return dict(commission=draw(h,'commission',8),
        offered=[draw(h,'offer',16,turn=i) for i in range(8)],
        spread=draw(h,'spread',8),late=draw(h,'late',16),
        design=draw(h,'quadrature',32,24))


def path(inputs,buyer,ask):
    tic=process_time()
    paid=[(x,ask(x)) for x in inputs['commission']]
    bank,flips,meter=prepare(paid)
    events=[]
    counts=[size(bank)]
    choices={}
    for i in range(8):
        if buyer=='feedback':
            options=inputs['offered'][i]
        elif buyer=='fixed':
            options=[inputs['spread'][i]]
        else:
            options=inputs['offered'][i][:1]
        ix,proposal=choose(bank,flips,options,meter)
        x=options[ix]
        entry=dict(proposal,tape=digest(canonical(x)),prefix=digest(canonical(paid)))
        entry['commitment']=digest(canonical(entry))
        events.append(entry)
        row=(x,ask(x))
        paid.append(row)
        bank,flips=reduce_bank(bank,flips,row,meter)
        counts.append(size(bank))
    for cap in (16,32):
        if cap==32:
            for x in inputs['late']:
                row=(x,ask(x))
                bank,flips=reduce_bank(bank,flips,row,meter)
                paid.append(row)
        best,detail=select(bank,flips,inputs['design'],meter)
        choices[str(cap)]=dict(detail,best=best,work=dict(meter),cpu=process_time()-tic)
    check(len(paid)==32 and len({canonical(x) for x,y in paid})==32)
    return dict(events=events,counts=counts,selection=choices,cpu=process_time()-tic),paid


def fresh(prefix,design):
    tic=process_time()
    bank,flips,meter=prepare(prefix)
    best,info=select(bank,flips,design,meter)
    return dict(info,best=best,work=dict(meter),cpu=process_time()-tic),specs(bank)


def library(paid):
    tic=process_time()
    x,y=map(np.asarray,zip(*paid))
    diff=(x[:,:,8:]!=y[:,:,None]).sum((0,1))
    ix=int(np.argmin(np.minimum(diff,y.size-diff)))
    return ('wire',ix) if ix else BASE,dict(rows=y.size*8,cpu=process_time()-tic)


def run_bit(machine,x):
    return machine.run(flatten(x))[15::16]


def fit(machine,paid):
    c=[[0,0],[0,0]]
    for x,y in paid:
        for z,v in zip(run_bit(machine,x),y,strict=True):
            c[z][v]+=1
    return [int(a<b) for a,b in c],c


def deployment(spec,paid,target,cache,costs):
    raw=build(spec).dump()
    machine=Program.load(raw)
    check(raw==machine.dump())
    code=digest(raw.encode())
    head,votes=fit(machine,paid)
    costs['fits']+=1
    costs['fit_tokens']+=sum(len(x)*16 for x,y in paid)
    if code not in cache:
        cache[code]=[run_bit(machine,x) for x,y in target]
        costs['programs']+=1
        costs['test_tokens']+=sum(len(x)*16 for x,y in target)
    predictions=np.array(head)[cache[code]]
    y=np.array([v for x,v in target])
    ok=(predictions==y)
    return dict(spec=spec,hash=code,bytes=len(raw.encode()),cells=len(machine.initial),
                nodes=len(machine.ops),head=head,votes=votes,
                digest=digest(canonical(predictions.tolist())),
                terminal=int(ok[:,-1].sum()),histories=int(ok.all(1).sum()),rows=int(ok.sum()))


def unit(h,kind,side,spec):
    t,w=process_time(),monotonic()
    inputs=pilot_inputs(h)
    design=inputs.pop('design')
    digest_input=digest(canonical(inputs))
    def ask(tape):
        return host.answer(spec,tape)
    paths={}
    for buyer in BUYERS:
        info,paid=path(dict(inputs,design=design),buyer,ask)
        paths[buyer]=dict(info,paid=paid)
    # Fresh goals are generated only after every decision is committed.
    goals=draw(h,'goals',128,24)
    check(len(set(map(canonical,goals+design)))==160)
    target=[(x,ask(x)) for x in goals]
    cache={}
    bill=dict(fits=0,programs=0,fit_tokens=0,test_tokens=0)
    for buyer,entry in paths.items():
        results={}
        graphs=dict(start=BASE)
        paid=entry['paid']
        for n in (16,32):
            k=str(n)
            prefix=paid[:n]
            cold,bank=fresh(prefix,design)
            selected=entry['selection'][k]
            for key in ('first','count','slates','space','selected','best'):
                check(cold[key]==selected[key])
            cold['covers']=spec in bank or (kind=='invert' and BASE in bank)
            check(cold['covers'])
            entry['cold'+k]=cold
            suffix='' if n==16 else '32'
            graphs['library'+suffix],entry['library'+k]=library(prefix)
            graphs['medoid'+suffix]=selected['best']
            graphs['first'+suffix]=selected['first']
            graphs['reference']=spec
            tick=process_time()
            out={a:deployment(g,prefix,target,cache,bill) for a,g in graphs.items()}
            bill['grade_cpu']=bill.get('grade_cpu',0.)+process_time()-tick
            check(out['reference']['histories']==128)
            results[k]=out
        check(all(v['hash']==results['32'][a]['hash'] for a,v in results['16'].items()))
        entry['results']=results
    return dict(group=h,kind=kind,side=side,spec=spec,source=digest_input,goals=digest(canonical(target)),
                paths=paths,judge=bill,cpu=process_time()-t,wall=monotonic()-w,
                peak=resource.getrusage(0).ru_maxrss)


def run(h,archive=False):
    check(h in GROUPS)
    data=[]
    TMP.mkdir(exist_ok=True)
    for kind,side,spec in cases(h):
        f=TMP/f'unit-{h}-{kind}-{side}.json'
        if not archive and not f.exists():
            commit_once(f,canonical(unit(h,kind,side,spec)))
        row=json.loads(f.read_bytes())
        check((row['group'],row['kind'],row['side'],tuple(row['spec']))==(h,kind,side,spec))
        if side==1:
            a=json.loads(data[-1])
            check(a['paths']['passive']['paid'][:8]==row['paths']['passive']['paid'][:8])
        data.append(canonical(row)+b'\n')
        print(h,kind,side,flush=True)
    if archive:
        raw=base64.b64encode(lzma.compress(b''.join(data)))+b'\n'
        commit_once(ROOT/f'pilot-{h}.xz.b64',raw)


if __name__=='__main__':
    save=sys.argv[1]=='archive'
    for h in GROUPS if save else map(int,sys.argv[1:]):
        run(h,save)
