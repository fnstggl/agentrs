"""Read reserved contradictions, restarts, counterfactuals, cuts and forecast releases."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from lab.graph import Program
from lab.integer_batch import run
if __package__:
    from . import read_rival as rr, read_grade as rg, read_project as rp
    from .read_samples import KEYS
    from .read_nominees import pages
    from .read_cold import extra
    from .read_tapes import archive,check,display,eligible,goals,pack,sha,tally,weights
else:
    import read_rival as rr, read_grade as rg, read_project as rp
    from read_samples import KEYS
    from read_nominees import pages
    from read_cold import extra
    from read_tapes import archive,check,display,eligible,goals,pack,sha,tally,weights

LOCKED=('frozen','cut','sham','restore')
FEATURE={16:LOCKED,24:('frozen','reopen','repeat','empty'),
         32:LOCKED+('reopen','repeat','empty','suppress','conventional','audit')}
PULSES=[[1,1,255],[2,2,255]]


def branch(n,m):
    ids=np.arange(n)
    if m=='repeat':
        ids%=16
    if m=='empty':
        ids[16:]=0
    if m=='suppress':
        ids[24:]=0
    return ids


def ticket(t,ids):
    return {k:[t[k][i] for i in ids] for k in ('x','y')}|{'ok':t['ok']}


def deviation(y,x,forecast):
    for j,observed in enumerate(y):
        if not np.array_equal(observed,forecast[j]):
            return dict(order=j+1,actual=observed,word=x[j],forecast=forecast[j].tolist())


def cut_check(v):
    mode,ranks=v['spec']
    tree=rg.assemble(v['spec'])
    marks=[]
    for j,node in enumerate(tree['nodes']):
        if node[0]=='select' and tree['nodes'][node[2]][0]=='read':
            tree['nodes'][j]=('select',node[1],node[3],node[3])
            marks.append(j)
    check(v['cuts']==marks and len(marks)==6*mode)
    raw=pack(tree)
    check(raw==v['raw'].encode() and sha(raw)==v['sha'] and len(raw)==v['bytes'])
    return Program.load(v['raw']),[0,ranks]


def simulate(vm,spec,x):
    a=tally(spec,x)
    z=a@rg.RADIX
    check(np.array_equal(run(vm,np.asarray(x)),z))
    for i in (0,len(x)-1):
        check(vm.run(list(map(int,x[i])))==z[i].tolist())
    return a[:,-1]


def bank(v,t,tab,mode,y,offset,observed,synth,key):
    w=v['work']
    n=len(y)
    check(v['prefix']==sha([t['x'],t['y']]) and v['spec'][0]==mode)
    if key=='conventional32':
        check(w['offset']==offset and w['mode']==mode)
        if w['literal']:
            check(offset<2 and not mode and v['spec']==[0,[list(range(8))]*6])
        else:
            group=rr.classes(tab,y,w)
            draws,tape=rr.support(group,y,w,1024)
            rp.replay(mode,y,group,draws,tape,w,v['spec'])
        for candidate,field in ((v['spec'],'error'),(w['medoid'],'medoid_error')):
            z=tally(candidate,t['x'])[:,-1]
            check(np.abs(z-y).sum()==w[field])
        return
    allowed=(np.take_along_axis(y,tab,axis=1)>0).all(0)
    direct=not mode and (y.max(1)==6).all() and allowed.any()
    check(w['common']==direct)
    if direct:
        check(v['spec']==[0,[rr.P[allowed.argmax()].tolist()]*6])
        return
    witness=dict(zip(KEYS,w['work'][:7]))
    check(w['exhausted'] and w['work'][6]==1 and not any(w['work'][7:]))
    group=rr.classes(tab,y,witness)
    draws,unused=rr.support(group,y,witness,1024)
    check(sha(draws.astype('<u2').tobytes())==w['bank'])
    check(len(np.unique(draws,axis=0))==w['distinct'])
    predictions=rr.unpack(rr.histogram(t['x'],mode,draws))
    hits=np.minimum(predictions,y[:,None]).sum((0,2))
    check(np.all(hits==6*n) and w['exact']==1024 and w['peak']==6*n)
    check(sha(hits.astype('<u2').tobytes())==w['paid'])
    check(sha(rr.unpack(rr.histogram(synth,mode,draws)).tobytes())==w['synthetic'])
    j=w['choice']
    check(type(j) is int and j in range(1024) and v['spec']==[mode,rr.P[draws[j]].tolist()])
    check(w['correction']['parameters']==observed and w['correction']['eligible']==allowed.sum())
    check(w['tape']==sha(np.random.default_rng([664891,n]).random(12800).astype('<f8').tobytes()))


def audit(root):
    summary=Counter()
    adjust=extra(root)
    maxcpu=maxcold=maxkib=0
    details={}
    seals=[]
    paired=archive(root,'proposal-rival')
    synth=pages()
    for t,r,old in zip(archive(root,'buy-late'),archive(root,'late'),paired):
        g,k=t['g'],t['k']
        check(t['installation']==r['installation']==g+2000 and t['sha']==r['sha']==sha([t['x'],t['y']]))
        mode,y=rr.registered(t)
        truth,offset=weights(g+2000,k)
        check(truth[0]==mode and np.array_equal(tally(truth,t['x'])[:,-1],y))
        table=rr.choices(t['x'])[mode]
        field=goals(g+2000)
        gold=display(tally(truth,field)[:,-1],offset)
        params=old['arms']['learned']['work'].get('parameters')
        check(set(r['decisions'])=={'16','24','32'})
        entries=r['entries']
        frozen=entries['frozen']
        check(frozen['raw']==entries['restore']['raw'])
        base=frozen['spec'][1]
        check(entries['sham']['spec']==[mode,base[1:]+base[:1] if mode else base])
        check(entries['cut']['spec']==frozen['spec'] and entries['cut']['work']==frozen['work'])
        check(entries['cut']['prefix']==frozen['prefix'])
        check(entries['reopen32']['work']==entries['audit32']['work'] and
              entries['reopen32']['raw']==entries['audit32']['raw'])
        for m in ('sham','cut','restore'):
            z=entries[m]
            for flag in ('nodes','charge','cells'):
                check(z[flag]==frozen[flag])
            for flag in ('cpu','wall','kib'):
                check(z['cost'][flag]>=frozen['cost'][flag])
        computations={}
        results={}
        for n,names in FEATURE.items():
            calls=r['decisions'][str(n)]
            check(set(calls)==set(names))
            for m in names:
                key=m if m in LOCKED else m+str(n)
                check(calls[m]['key']==key)
                v=entries[key]
                ids=branch(n,m)
                paid=ticket(t,ids)
                if key not in computations:
                    if m not in ('sham','restore','cut'):
                        bank(v,paid,table[ids],mode,y[ids],offset,params,synth,key)
                        if m!='conventional' and not v['work']['common']:
                            summary['banks']+=1
                    vm,spec=cut_check(v) if m=='cut' else (rg.program(v),v['spec'])
                    ticks=simulate(vm,spec,t['x']+PULSES)
                    output=simulate(vm,spec,field)
                    computations[key]=ticks,output
                    summary['programs']+=1
                ticks,output=computations[key]
                result=calls[m]['result']
                ok,h,score=rg.row_score(paid,v,result,n,ticks[ids],output,gold)
                results[m+str(n)]=score*int(ok)
                summary['eligible']+=int(ok)
                summary['grades']+=1
                summary['other_rotation']+=int(h!=offset)
                cold=m not in LOCKED and m!='conventional' and not v['work']['common']
                if m in LOCKED:
                    cold=not frozen['work']['common']
                bills=[v['cost'],result['fee']]
                cpu=sum(a['cpu'] for a in bills)
                maxcpu=max(maxcpu,cpu)
                if cold:
                    bills.append(adjust)
                maxcold=max(maxcold,sum(a['cpu'] for a in bills))
                maxkib=max(maxkib,max(a['kib'] for a in bills))
                summary['sensitive']+=int(ok and not eligible(*bills))
                if m in ('sham','restore'):
                    original=calls['frozen']['result']
                    for flag in ('prediction','head','errors','q','strata','feature'):
                        check(result[flag]==original[flag])
                seals.append([g,k,key,n,result['artifact'],result['prefix'],score,h])
        check(set(entries)==set(computations))
        before=r['decisions']['16']['frozen']['result']
        check(before['head']==offset and before['errors'][offset]==0)
        for m in ('frozen','sham','cut'):
            z=display(computations[m][0][-2:],offset)
            check(z.tolist()==r['pulse'][m])
            check(bool((z[0]!=z[1]).any())==bool(mode and m!='cut'))
        error=deviation(t['y'],t['x'],display(computations['frozen'][0][:32],offset))
        check(r['first']==error)
        first=error and error['order']
        check(first is None or first>16)
        summary['late']+=int(first is not None)
        summary['last_eight']+=int(first is not None and first>24)
        if not frozen['work']['common']:
            for n in (24,32):
                repeat,empty=(entries[m+str(n)]['work'] for m in ('repeat','empty'))
                summary['same_bank_repeat_empty']+=int(repeat['bank']==empty['bank'])
                summary['same_choice_repeat_empty']+=int(repeat['choice']==empty['choice'])
        if k in ('Static','Sticky'):
            details[f'{g} {k}']=dict(first=first,votes=results)
        else:
            check(first is None and all(a==1536 for a in results.values()))
            summary['perfect_controls']+=1
    return dict(counts=dict(summary),changed=details,original_maxcpu=maxcpu,
                sensitive_maxcpu=maxcold,peak_kib=maxkib,seal=sha(seals))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    print(json.dumps(audit(cli.parse_args().root),indent=2,sort_keys=True))
