"""Read retained receiver graphs and independently reconstruct their recorded executions."""
from collections import defaultdict, Counter
from pathlib import Path
import json
import sys
from receiver.review import execution_check as vm
from receiver.review.preflight_check import check, wire, sha
from receiver.review.grade_check import KINDS, OPEN, load


BUYERS=('seek','approval','entropy','toggle','fixed')
ARMS=('live','hundred','thousand','shuffled','inclusive','flat','directed',
      'common','random','large','exact')
LABELS={f'{name}-{n}' for name in ARMS for n in (16,32)}
ALL=(1<<256)-1
BLOCK=(1<<64)-1


def bits(v):
    check(all(k in (0,1) for k in v),'nonbinary outcome')
    return sum(int(k)<<j for j,k in enumerate(v))


def values(b):
    return [(b>>i)&1 for i in range(256)]


def membership(pool,target):
    # Diversity can place a costlier entry before a cheaper entry. Retain
    # storage order, including every matching index in that order.
    check(1<=len(pool)<=8 and len({wire(v) for _,v in pool})==len(pool),'pool')
    indexes=dict(exact=[],short=[],full=[])
    for i,(_,m) in enumerate(pool,1):
        short,full=vm.equivalent(wire(m),wire(target))
        if m==target:
            indexes['exact'].append(i)
        if short:
            indexes['short'].append(i)
        if full:
            indexes['full'].append(i)
    return indexes


def grade(raw,n,y,goal,focus,tag,size):
    prefix=(1<<n)-1
    loss=((raw^y)&prefix).bit_count()
    sign=int(2*loss>n)
    prediction=(raw>>32)^(ALL*sign)
    misses=prediction^goal
    check(prediction>=0 and prediction<=ALL,'terminal count')
    return dict(sha=tag,size=size,sign=sign,paid=[loss,n-loss],answers=values(prediction),
                hits=256-misses.bit_count(),focus=(focus&~misses).bit_count(),
                parts=[64-((misses>>(64*j))&BLOCK).bit_count() for j in range(4)])


def compare_edit(live,alt,goal,ix,edit):
    a,b=bits(live['answers']),bits(alt['answers'])
    diff=a^b
    lost=(diff&(b^goal)).bit_count()
    gained=(diff&(a^goal)).bit_count()
    check(lost+gained==diff.bit_count() and live['hits']+gained-lost==alt['hits'],'change count')
    if edit!='cut' or ix is None:
        check(diff==0 and live['paid']==alt['paid'] and live['sign']==alt['sign'],'neutral edit')
    if edit=='restored' or ix is None:
        check((live['sha'],live['size'])==(alt['sha'],alt['size']),'restored bytes')
    alt.update(edit=ix,lost=lost,gained=gained)


def replay(gid,k,tape,chosen):
    x,y=tape['x'],tape['y']
    check(len(x)==len(y)==32 and x[:2]==OPEN and wire(vm.p.charges(x))==wire(tape['bill']),
          'invalid tape')
    check(set(chosen)==LABELS,'lock coverage')
    target,flip,words,truth,focus=vm.witness(gid,k,x,y)
    goal=bits(truth)
    rated=bits(y)
    paired=sum(1<<j for j in focus)
    source=sha(chosen)
    ans={n:dict(prefix=sha([x[:n],y[:n]]),source=source,truth=sha(truth),
                split=len(focus),scores={}) for n in (16,32)}
    for label,rec in chosen.items():
        m=int(label.split('-')[1])
        model=rec['graph']['model']
        check(rec['prefix']==ans[m]['prefix'] and model==rec['pool'][0][1],'grade selection')
        key=wire(model)
        expected=vm.p.machine(key)[2]
        check(wire(rec['graph'])==wire(dict(model=model,**expected)),'graph bytes')
        ranks=membership(rec['pool'],target)
        raw=bits(vm.responses(key,'',words))
        for n in sorted({m,32}):
            out=grade(raw,n,rated,goal,paired,expected['sha'],expected['size'])
            if n==m:
                check(out['sign']==flip and out['paid'][flip]==0,'signed fit')
            out.update(approval=model[1]==target[1],eligibility=model[2]==target[2],
                       law=model[0]==target[0],ranks=ranks)
            ans[n]['scores'][label]=out
    live_key=wire(chosen['live-16']['graph']['model'])
    for edit in vm.EDITS:
        at,size,tag=vm.graph(live_key,edit)[4:]
        edited=bits(vm.responses(live_key,edit,words))
        if edit=='cut' and at is not None:
            # There is no way to create a pending dot from reset. Hence
            # the edited machine also agrees with legal Latch using D=A.
            a=vm.p.machine(live_key)[4]
            hits={(i,j) for i in range(32) for j in range(32) if a[i,j]}
            other=bits([vm.bound.raw('latch',hits,hits,w) for w in words])
            check(edited==other,'disabled path')
        for n in (16,32):
            live=ans[n]['scores']['live-16']
            out=grade(edited,n,rated,goal,paired,tag,size)
            compare_edit(live,out,goal,at,edit)
            ans[n]['scores'][edit+'-16']=out
    return ans


def ticket(root,b):
    key=load(root/'pool'/b/'key')
    home=Path(vm.__file__).resolve().parents[2]
    check(key['purchases']==load(root/'buy'/b/'key'),'purchase source')
    for f,d in key['files'].items():
        check(sha((home/f).read_bytes())==d,'recorded source '+f)
    check('receiver/deploy.py' in key['files'] and 'receiver/retain.py' in key['files'],'source coverage')
    expected={f'{i}-{k}.json' for i in range(16) for k in KINDS}
    for phase in ('buy','pool','cold16','cold32'):
        folder=root/phase/b
        check({f.name for f in folder.glob('*.json')}==expected,'coverage '+str(folder))
        if phase.startswith('cold'):
            check(load(folder/'key')==key,'execution lock')
    return sha(key)


def check_pair(grades,expected):
    for n in (16,32):
        check(wire(grades[n])==wire(expected[n]),'complete grade '+str(n))


def predict(root):
    # Materialize the entire expected panel before opening any cold grades.
    expected={}
    for b in BUYERS:
        for gid in range(16):
            for k in KINDS:
                file=f'{gid}-{k}.json'
                tape=load(root/'buy'/b/file)[0]['tape']
                choices=load(root/'pool'/b/file)[0]['choices']
                grades=replay(gid,k,tape,choices)
                expected[b+'/'+file]=[sha(tape),sha(choices),grades[16],grades[32]]
    return expected


def compare_panel(root,predictions):
    receipts=[]
    totals=Counter()
    identities={}
    report={}
    for b in BUYERS:
        hits=defaultdict(lambda:[0]*len(KINDS))
        sign_changes=Counter()
        impact=defaultdict(Counter)
        restored=Counter()
        for gid in range(16):
            for j,k in enumerate(KINDS):
                file=f'{gid}-{k}.json'
                tape=load(root/'buy'/b/file)[0]['tape']
                choices=load(root/'pool'/b/file)[0]['choices']
                paid,choice,first,last=predictions[b+'/'+file]
                check((paid,choice)==(sha(tape),sha(choices)),'changed inputs')
                expected={16:first,32:last}
                for label,r in choices.items():
                    key=(r['prefix'],label)
                    check(identities.setdefault(key,r['graph'])==r['graph'],'matched byte lock')
                    totals['locks']+=1
                recorded={n:load(root/f'cold{n}'/b/file)[0] for n in (16,32)}
                check_pair(recorded,expected)
                receipts.append([b,gid,k,sha(tape),sha(choices),sha(expected[16]),sha(expected[32])])
                for n,record in expected.items():
                    scores=record['scores']
                    totals['grades']+=len(scores)
                    for label,item in scores.items():
                        hits[f'{n}/{label}'][j]+=item['hits']
                        if n==32 and label.endswith('-16'):
                            sign_changes[label]+=int(item['sign']!=expected[16]['scores'][label]['sign'])
                    live=scores['live-16']
                    cut=scores['cut-16']
                    if cut['edit'] is None:
                        totals['skipped']+=1
                        continue
                    totals['edited']+=1
                    val=impact[f'{n}/{k}']
                    val['lost']+=cut['lost']
                    val['gained']+=cut['gained']
                    val['focused_net']+=cut['focus']-live['focus']
                    change=live['sign']^cut['sign']
                    val['flips']+=change
                    fixed=256-cut['hits'] if change else cut['hits']
                    val['fixed_delta']+=fixed-live['hits']
                    val['refit_delta']+=cut['hits']-fixed
                    if n==16:
                        for edit in vm.EDITS:
                            delta=scores[edit+'-16']['size']-live['size']
                            restored[f'{edit}_{delta}']+=1
        report[b]=dict(lock=ticket(root,b),hits=hits,cut=impact,
                       sign_changes=sign_changes,byte_deltas=restored)
    check(totals['locks']==8800 and totals['grades']==15600 and len(receipts)==400,'scope')
    return dict(content=sha(receipts),cases=len(receipts),counts=totals,unique_locks=len(identities),
                order=KINDS,buyers=report)


if __name__=='__main__':
    path=Path(sys.argv[1])
    print(json.dumps(compare_panel(path,predict(path)),sort_keys=True,separators=(',',':')))
