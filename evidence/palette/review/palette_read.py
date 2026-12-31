"""Independent archived device, scope, support and D01 grade readback."""
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
import argparse
import numpy as np
from lab.graph import Program
from lab.integer_batch import run as batch
if __package__:
    from . import palette_math as c,palette_choices as inference
else:
    import palette_math as c,palette_choices as inference

check=c.check


def validate_device(row,stats):
    g,k,x,y=(row[name] for name in ('g','k','x','y'))
    check(len(x)==len(y)==32 and x[:2]==c.OPEN and
          all(type(z) is list and len(z)==8 for z in x+y) and
          all(type(p) is list and len(p)==2 and all(type(v) is int for v in p) for w in x for p in w) and
          all(type(v) is int and v in (0,1) for w in y for v in w),'order syntax')
    env=c.environment(x)
    spec,flip=c.draw(g,k)
    check(row['sha']==c.sha([x,y]) and np.array_equal(c.feature(spec,env)^flip,y),'replies')
    check(flip==y[0][0] and row['ok']==c.eligible(row['cost']),'acquisition')
    check((row['moves'],row['bits'],row['replies'])==(576,2048,256),'tariff')
    if 'seals' in row:
        check(row['seals']==[c.sha([x[:j+1],y[:j]]) for j in range(32)],'pre-reply')
    stats.update(tapes=1,orders=32,moves=576,bits=2048,replies=256,acquire_cpu=row['cost']['cpu'],
                 late_acquisition=int(not row['ok']))
    return env,spec,flip


def supports(t,env,spec,n,evidence):
    y=t['y']
    if not spec[0]:
        exposed=((env['current'][:n,None]>>np.arange(8)[None,:,None])&1)
        ids=np.flatnonzero((exposed==(np.array(y)[:n,None]^y[0][0])).all(axis=(0,2)))
        check(ids.tolist()==spec[1],'unique control')
        return None
    keep=c.supports(env,y,n,spec[0])
    opposite=c.supports(env,y,n,3-spec[0])
    check(c.agree(spec,keep) and c.balanced(spec[1]),'true theme')
    size=keep.sum(1)
    kind,alt=c.alternative(spec,keep)
    expanded=0
    if not alt and np.any(size>1):
        kind,other,expanded=c.complete(keep,spec[1])
        if other:
            alt=[spec[0],other]
    elif not alt:
        kind='forced'
    data=dict(candidates=int(size.sum()),expanded=expanded,local_forced=int((size==1).sum()),
              largest=int(size.max()),wrong_empty=int((~opposite.any(1)).sum()),
              wrong_original=c.agree(spec,opposite),witness=kind)
    if alt:
        check(c.balanced(alt[1]) and c.agree(alt,keep),'alternative legal')
        a=c.feature(alt,env)
        b=c.feature(spec,env)
        check(np.array_equal(a[:n],b[:n]),'alternative purchase')
        word=c.separator(spec,alt)
        trial=c.environment([word])
        check(c.feature(alt,trial)[0,0]!=c.feature(spec,trial)[0,0],'separator')
        changed=[(i,r) for i,r in enumerate(alt[1]) if r!=spec[1][i]]
        data.update(changed=changed,opening=word[0])
    if data['wrong_empty']:
        data.update(other='eliminated')
    elif data['wrong_original']:
        data.update(other='same')
    else:
        status,theme,tried=c.complete(opposite)
        data.update(other=status,other_expanded=tried)
        if theme:
            variant=[3-spec[0],theme]
            check(c.balanced(theme) and c.agree(variant,opposite) and
                  np.array_equal(c.feature(variant,env)[:n],c.feature(spec,env)[:n]),'wrong timing fit')
            data.update(other_theme=theme)
    if n==32:
        data['joint']=c.upper(keep,testdata(t['g'])[1],spec[0])
    evidence[str(n)]=data
    return {spec[0]:keep,3-spec[0]:opposite}


def boundary():
    # Every single installation palette and all five pushes, including a root restoration.
    all_inputs=np.stack(np.indices((24,256)),axis=-1).reshape(-1,8,2)
    seq=[[24,255],[25,0],[26,8],[27,2],[28,7],[9,128],[48,1],[49,2]]
    other=[[24,0],[48,255],[49,0],[1,16],[26,0],[3,8],[48,129],[49,15]]
    return np.concatenate((all_inputs,np.array([seq,other])))


@lru_cache(maxsize=1)
def fixtures():
    x=boundary()
    return x,c.environment(x)


def charge(arm,vm):
    m,p=arm['spec']
    tables=[op[2] for op in vm.ops if op[0]=='gather']
    amount=len(vm.ops)+sum(map(len,tables))+sum(o[4] for o in vm.ops if o[0]=='repeat')
    check(arm['nodes']==len(vm.ops) and arm['cells']==len(vm.initial) and arm['charge']==amount and
          arm['bytes']==len(arm['raw'].encode()),'program fees')
    if m:
        fields={tuple((r[i]*(256 if i<3 else 1)) for r in p)+(0,) for i in range(5)}
        check({t for t in tables if len(t)==25}==fields and
              all(len(t) in (2,25,50,256,2048) for t in tables),'rule tables')
        check(vm.initial==(0,0,24,24,24,24,24,24),'state')
    else:
        check(not vm.initial and tables==[tuple((x>>p[0])&1 for x in range(256))],'control table')


def replay(arm,orders,env,goal,goalenv,stats):
    vm=Program.load(arm['raw'])
    check(vm.dump()==arm['raw'] and c.sha(arm['raw'].encode())==arm['sha'],'byte hash')
    c.validate(arm['spec'])
    charge(arm,vm)
    checked=[]
    probe,context=fixtures()
    for x,e in ((orders,env),(goal,goalenv),(probe,context)):
        cmd=np.asarray(x).reshape(len(x),-1)
        trace=batch(vm,cmd)
        for i in {0,len(cmd)-1}:
            check(vm.run(cmd[i].tolist())==trace[i].tolist(),'scalar execution')
            stats['scalar_words']+=1
        expected=c.feature(arm['spec'],e)
        check(np.array_equal(trace[:,1::2],expected),'independent scope')
        checked.append(expected)
        stats['tokens']+=cmd.size
    stats['vm_programs']+=1
    return checked[:2]


def collision(signal,gold):
    _,groups=np.unique(signal.ravel(),return_inverse=True)
    counts=np.bincount(2*groups+gold.ravel(),minlength=2*(groups.max()+1)).reshape(-1,2)
    return int(counts.min(1).sum())


def score(t,arm,report,n,paid,f,gold,ge,stats):
    errors=int(np.count_nonzero(paid[:n]!=t['y'][:n])) if n else 0
    h=int(errors>4*n)
    pred=f^h
    matches=pred==gold
    hits=int(matches.sum())
    fee=c.combine(arm['cost'],report['fee'])
    c.eligible(report['execution'])
    ok=t['ok'] and c.eligible(fee)
    low=collision(f,gold)
    check(low<=6144-hits,'head collision bound')
    core=dict(artifact=arm['sha'],prefix=c.sha([t['x'][:n],t['y'][:n]]),
              head=h,ok=ok,hits=hits,floor=low,exact=int(matches.all(1).sum()),
              tail=int(matches[:,-8:].sum()),nested=int(matches[ge['nested']].sum()),
              restored=int(matches[ge['restored']].sum()),q=hits/6144 if ok else 0.,
              feature=c.sha(f.tobytes()),prediction=c.sha(pred.tobytes()),
              mask=np.packbits(matches).tobytes().hex())
    for name,v in core.items():
        check(c.canonical(report[name])==c.canonical(v),('grade',name))
    stats.update(grades=1,tied_heads=int(n>0 and errors==4*n),misses=int(not ok),
                 refit_cpu=report['fee']['cpu'],exec_cpu=report['execution']['cpu'])
    stats['max_cpu']=max(stats['max_cpu'],fee['cpu'])
    stats['max_kib']=max(stats['max_kib'],fee['kib'])
    return [hits if ok else 0,core['exact'],core['tail'],core['nested'],core['restored'],low,
            int(ok and hits*20>=19*6144),errors if not h else 8*n-errors]


@lru_cache(maxsize=16)
def testdata(g):
    goal=c.future(g)
    return goal,c.environment(goal)


def inspect(t,fit,grade,stats,evidence,buyer,stage):
    env,spec,flip=validate_device(t,stats)
    g=t['g']
    goal,ge=testdata(g)
    gold=c.feature(spec,ge)^flip
    check(t['sha']==fit['sha']==grade['sha'] and grade['goal']==c.sha(goal.astype('<i4').tobytes())
          and grade['gold']==c.sha(gold.tobytes()),'grade join')
    evidence['current_only']=collision(256*goal[:,:,0]+goal[:,:,1],gold)
    support={n:supports(t,env,spec,n,evidence) for n in (16,32)}
    if spec[0]:
        check(all((support[16][m]|~support[32][m]).all() for m in (1,2)),'support contraction')
    if stage=='fit':
        inference.purchase(t,buyer,stats)
        for n in (16,32):
            inference.fitted(t,fit['arms'],n,env,support[n],stats)
    if stage in ('fit','rivals'):
        names=inference.METHODS if stage=='fit' else ('challenger','quota')
        check(set(fit['arms'])=={m+a for m in names for a in ('','-cold')},'fit roster')
    expected={'oracle'} if stage=='fit' else set()
    check(set(grade['extras'])==expected and not expected.intersection(fit['arms']),'extras')
    programs={**fit['arms'],**grade['extras']}
    check(set(programs)==set(grade['arms']),'release roster')
    if expected:
        check(programs['oracle']['spec']==spec,'oracle rule list')
    result={}
    memo={}
    for method,arm in programs.items():
        cold=method.endswith('-cold')
        horizon=32 if cold else 16
        records=grade['arms'][method]
        check(set(records)==({'32'} if cold else {'16','32'}),'points')
        if method!='oracle':
            check(arm['prefix']==c.sha([t['x'][:horizon],t['y'][:horizon]]) and
                  (not cold or method[:-5] in programs),'fitted prefix')
        stats.update(releases=1,release_cpu=arm['cost']['cpu'])
        key=arm['sha']
        if key not in memo:
            memo[key]=arm,replay(arm,t['x'],env,goal,ge,stats)
        else:
            check(all(memo[key][0][k]==arm[k] for k in ('spec','raw','charge','bytes','cells','nodes')),
                  'same hash')
        paid,f=memo[key][1]
        if method=='oracle':
            check(np.array_equal(f^flip,gold) and np.array_equal(paid^flip,t['y']),'true execution')
        model=arm['spec']
        right_mode=model[0]==spec[0]
        matches=0
        on_support=0
        legal=int(not model[0] or c.balanced(model[1]))
        if spec[0] and model[0]:
            matches=sum(a==b for a,b in zip(spec[1],model[1]))
            ok=support[horizon][model[0]]
            names=c.domain()[2]
            on_support=sum(int(ok[j,names[tuple(r)]]) for j,r in enumerate(model[1]))
            exact=np.array_equal(paid[:horizon]^flip,t['y'][:horizon])
            check((on_support==24)==exact,'rule membership')
        for mark,row in records.items():
            try:
                n=int(mark)
                label='fresh' if cold else 'initial' if n==16 else 'frozen'
                out=score(t,arm,row,n,paid,f,gold,ge,stats)
                result[method.removesuffix('-cold'),label]=out+[int(right_mode),matches,on_support,
                                                                 legal,int(model==spec)]
            except Exception as exc:
                raise ValueError((method,mark)) from exc
    return result


def summary(group):
    check(len(group)==8 and all(set(r)==set(group[0]) for r in group),'paired rows')
    out={}
    for method,cap in sorted(group[0]):
        values=np.array([r[method,cap] for r in group])
        out.setdefault(method,{})[cap]=dict(total=values.sum(0).tolist(),hits=values[:,0].tolist())
    return out


def run(root,buyers,stage):
    report={}
    denom=Counter()
    for g in range(c.START,c.START+8):
        goal,env=testdata(g)
        denom.update(ticks=6144,words=256,tail=2048,nested=int(env['nested'].sum()),
                     restored=int(env['restored'].sum()))
    for buyer in buyers:
        records=[c.read(root,key+'-'+buyer) for key in ('buy',stage,'grade-'+stage)]
        stats=Counter()
        groups=defaultdict(list)
        evidence={}
        for t,fit,grade in zip(*records,strict=True):
            key=f"{t['g']}/{t['k']}"
            record={}
            try:
                groups[t['k']].append(inspect(t,fit,grade,stats,record,buyer,stage))
            except Exception as exc:
                raise ValueError((buyer,key)) from exc
            if t['k'] in c.LAWS[-2:]:
                evidence[key]=record
        report[buyer]=dict(counts=stats,groups={k:summary(v) for k,v in groups.items()},support=evidence)
    return dict(method=stage,buyers=report,denominators=denom,
          fields='hits exact_words tail nested restored feature_floor met paid_errors correct_mode true_rules in_support balanced true_spec'.split())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--buyers',nargs='+',default=c.BUYERS)
    p.add_argument('--stage',default='fit')
    args=p.parse_args()
    print(c.canonical(run(args.root,args.buyers,args.stage)).decode())
