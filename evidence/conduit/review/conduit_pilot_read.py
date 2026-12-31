"""Independent consumer of archived binary-line experiments. No acquisition or fitting."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from lab.graph import Program
from lab.integer_batch import run as evaluate
if __package__:
    from . import conduit_math as c,conduit_offers as offers
else:
    import conduit_math as c,conduit_offers as offers

check=c.check
BUYERS=('uniform','density','design')
CAPS=('initial','frozen','fresh')


def encode(x):
    z=np.asarray(x,dtype=np.int64)
    check(z.ndim==2 and z.min()>=0 and z.max()<=c.FULL,'frame')
    return ((z[:,:,None]>>np.array([0,10,20]))&1023).reshape(len(z),-1)


def audit_masks():
    # Boundary changes, each singleton in isolation and a little-endian
    # cross-chunk test. These are interpreter tests with no device replies.
    rows=[[0,c.FULL,0,c.FULL,c.FULL,0,0,c.FULL]]
    rows.extend([[0,1<<i,0,c.FULL^(1<<i),1<<i,c.FULL,0,0] for i in range(30)])
    return rows


def validate(arm):
    raw=arm['raw']
    vm=Program.load(raw)
    check(vm.dump()==raw and c.sha(raw.encode())==arm['sha'],'artifact')
    work=sum(1+(len(o[2]) if o[0]=='gather' else o[4] if o[0]=='repeat' else 0)
             for o in vm.ops)
    for name,value in [('nodes',len(vm.ops)),('cells',len(vm.initial)),('charge',work),('bytes',len(raw))]:
        if name in arm:
            check(arm[name]==value,('size',name))
    return vm


def batch(vm,x,spec,stats):
    words=encode(x)
    ticks=evaluate(vm,words)
    for i in {0,len(words)//2,len(words)-1}:
        check(vm.run(words[i].tolist())==ticks[i].tolist(),'scalar')
        stats['scalar_words']+=1
    signal=ticks[:,2::3]
    expected=c.feature(spec,x)
    check(np.array_equal(signal,expected),'route graph')
    return expected


def execute(arm,orders,goal,stats):
    vm=validate(arm)
    x=np.vstack([np.pad([*orders,*audit_masks()],((0,0),(0,8))),goal])
    full=batch(vm,x,arm['spec'],stats)
    stats['batch_replays']+=1
    stats['d01_commands']+=3*x.size
    return full[:len(orders),:8].copy(),full[-len(goal):].copy()


def tariff(n):
    return dict(moves=n*26,requests=n,resets=n,payloads=24*n,readings=n*8,settings=n*240)


def tape(row):
    g,k,x,y=[row[q] for q in ('g','k','x','y')]
    check(len(x)==len(y)==32 and x[:2]==c.OPEN and all(type(a) is list and len(a)==8
          for a in x+y),'orders')
    check(all(type(v) is int and 0<=v<=c.FULL for a in x for v in a) and
          all(type(v) is int and v in (0,1) for a in y for v in a),'range')
    check(y==c.actual(g,k,x).tolist() and row['sha']==c.sha([x,y]),'responses')
    check(row['ok']==c.eligible(row['cost']),'acquisition')
    if 'seals' in row:
        check(row['seals']==[c.sha([x[:i+1],y[:i]]) for i in range(32)],'order precommit')
    check([row[k] for k in ('moves','replies','bits')]==[832,256,7680],'tariff')


def score(t,arm,n,row,paid,f,truth,current_floor,stats):
    x,y=t['x'][:n],t['y'][:n]
    head=c.fit(paid[:n],y)
    prediction=f^head
    matches=prediction==truth
    hits=int(matches.sum())
    lower,flip=c.floors(f,truth)
    check(lower<=flip<=4096-hits,'error limit')
    if not c.uses_previous(arm['spec']):
        check(lower>=current_floor,'instantaneous alias')
    charge=c.total(arm['cost'],row['fee'])
    c.eligible(row['execution'])
    ok=t['ok'] and c.eligible(charge)
    core=dict(artifact=arm['sha'],prefix=c.sha([x,y]),head=head,ok=ok,hits=hits,
              first=int(matches[:128].sum()),tail=int(matches[:,8:].sum()),
              q=hits/4096 if ok else 0.,feature=c.sha(f.tobytes()),prediction=c.sha(prediction.tobytes()),
              mask=np.packbits(matches).tobytes().hex(),floor=lower)
    for key,v in core.items():
        check(c.dump(row[key])==c.dump(v),('grade',key,row[key],v))
    stats['grades']+=1
    stats['tied']+=int(2*np.count_nonzero(paid[:n]!=y)==n*8)
    stats['over_cap']+=int(not ok)
    stats['peak_cpu']=max(stats['peak_cpu'],charge['cpu'])
    stats['peak_kib']=max(stats['peak_kib'],charge['kib'])
    return [hits if ok else 0,core['first'],hits-core['first'],core['tail'],lower,flip,
            int(ok and hits*20>=19*4096)]


def audit_unit(t,build,judgment,stats,buyer,stage):
    g,k=t['g'],t['k']
    tape(t)
    check(t['sha']==build['sha']==judgment['sha'],'join')
    stats['tapes']+=1
    stats['purchase_miss']+=int(not t['ok'])
    for field,value in tariff(len(t['x'])).items():
        stats[field]+=value
    goal=c.goals(g)
    truth=c.actual(g,k,goal)
    mask_floor=c.instant_floor(goal,truth)
    if 'goal' in judgment:
        check(judgment['goal']==c.sha(goal.astype('<i4').tobytes()),'future inputs')
    if 'gold' in judgment:
        check(judgment['gold']==c.sha(truth.tobytes()),'future truth')
    expected={'old','single','library','tree','random','search'} if stage=='fit' else {'mass','role'}
    if stage=='fit' and buyer=='design':
        expected.add('routes')
    check(set(build['arms'])==expected|{k+'-cold' for k in expected},'methods')
    check(set(judgment['extras'])==({'oracle'} if stage=='fit' else set()),'privileged')
    releases={**build['arms'],**judgment['extras']}
    check(set(releases)==set(judgment['arms']) and 'oracle' not in build['arms'],'roster')
    actual,flip=c.draw(g,k)
    if stage=='fit':
        check(releases['oracle']['spec']==actual,'true graph')
    scores={}
    aliases={}
    cache={}
    for name,arm in releases.items():
        try:
            cold=name.endswith('-cold')
            if cold:
                check(name[:-5] in releases,'matching frozen')
            reports=judgment['arms'][name]
            check(set(reports)==({'32'} if cold else {'16','32'}),'endpoints')
            if name!='oracle':
                offers.inspect(t,arm,name.removesuffix('-cold'),32 if cold else 16,stats)
            c.eligible(arm['cost'])
            validate(arm)
            stats['programs']+=1
            stats['max_nodes']=max(stats['max_nodes'],arm.get('nodes',0))
            stats['max_cells']=max(stats['max_cells'],arm.get('cells',0))
            stats['max_work']=max(stats['max_work'],arm.get('charge',0))
            key=arm['sha'],c.sha(arm['spec'])
            if key not in cache:
                cache[key]=execute(arm,t['x'],goal,stats)
            paid,f=cache[key]
            if name!='oracle' and actual[0] and arm['spec'][0] in (1,2):
                equivalent,common=offers.routes.equivalence(arm['spec'],actual)
                horizon=32 if cold else 16
                normalized=np.array(t['y'][:horizon])^t['y'][0][0]
                errors=int(np.count_nonzero(normalized!=paid[:horizon]))
                aliases[name]=[int(equivalent),int(arm['spec']==actual),common,errors]
                if equivalent:
                    check(errors==0 and np.array_equal(f^flip,truth),'functional recovery')
            if name=='oracle':
                check(np.array_equal(f^flip,truth) and np.array_equal(paid^flip,t['y']),'true agreement')
            for stamp,row in reports.items():
                n=int(stamp)
                record=score(t,arm,n,row,paid,f,truth,mask_floor,stats)
                if name=='oracle':
                    check(row['head']==flip and row['hits']==4096 and row['floor']==0,'oracle')
                scores[name.removesuffix('-cold'),'fresh' if cold else 'initial' if n==16 else 'frozen']=record
        except Exception as exc:
            raise ValueError(name) from exc
    return scores,mask_floor,aliases


def grouped(rows):
    methods=set(rows[0])
    check(all(set(r)==methods for r in rows) and len(rows)==8,'paired history')
    out={}
    for name,cap in sorted(methods):
        table=np.array([r[name,cap] for r in rows],dtype=int)
        out.setdefault(name,{})[cap]=dict(total=table.sum(0).tolist(),hits=table[:,0].tolist())
    return out


def run(root,buyers,stage):
    out={}
    aggregate=Counter()
    floors={}
    evidence={}
    for buyer in buyers:
        rows=defaultdict(list)
        datasets=[c.read(root,a+'-'+buyer) for a in ('buy',stage,'grade-'+stage)]
        for t,p,q in zip(*datasets,strict=True):
            try:
                if buyer in ('uniform','density'):
                    offers.check_blind(t,buyer)
                elif buyer=='design':
                    offers.routes.schedule(t,aggregate)
                values,gap,aliases=audit_unit(t,p,q,aggregate,buyer,stage)
                k=t['k']
                key=f"{t['g']}/{k}"
                if key in floors:
                    check(floors[key]==gap,'same goals')
                floors[key]=gap
                rows[k].append(values)
                for label,vals in aliases.items():
                    line=evidence.setdefault('/'.join([buyer,k,label]),[None]*8)
                    line[t['g']-c.START]=vals
            except Exception as exc:
                raise ValueError((buyer,t['g'],t['k'])) from exc
        out[buyer]={k:grouped(v) for k,v in rows.items()}
    check(all(not v for k,v in floors.items() if not k.endswith('/Staged')),'instantaneous')
    result=dict(coverage=aggregate,here_only=[floors[f'{g}/Staged'] for g in range(c.START,c.START+8)],
                population=c.population(),totals=['hits','uniform','persistent','tail',
                'feature_loss','best_flip_loss','served'],by_buyer=out)
    if evidence:
        result['wiring']=evidence
    if stage=='pool':
        result['probabilities']=offers.counts.report()
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--buyers',nargs='+',default=BUYERS)
    parser.add_argument('--stage',choices=('fit','pool'),default='fit')
    args=parser.parse_args()
    print(c.dump(run(args.root,args.buyers,args.stage)).decode())
