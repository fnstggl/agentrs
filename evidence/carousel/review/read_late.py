"""Post-release audit of reserved late-evidence branches and first-error cohorts."""
from collections import Counter,defaultdict
import argparse
from pathlib import Path
import json
import numpy as np
if __package__:
    from .read_motion import archive,device,jobs,require,sha,machine,trajectory,exercise
    from .read_grade import scored,calibrate,BASELINE
    from .read_factor import on
    from .read_picker import check
    from .read_arrivals import delayed
    from .read_assembly import combined,lower,plan_state,predictions,total,physical
else:
    from read_motion import archive,device,jobs,require,sha,machine,trajectory,exercise
    from read_grade import scored,calibrate,BASELINE
    from read_factor import on
    from read_picker import check
    from read_arrivals import delayed
    from read_assembly import combined,lower,plan_state,predictions,total,physical


NAMES=('learned','medoid','project')
BLOCKS=('early','true','audit','repeat','empty','suppress')


def view(t,b):
    idx=list(range(32))
    if b=='early':
        idx=idx[:16]
    elif b=='empty':
        idx[16:]=[0]*16
    elif b=='repeat':
        idx[16:]=[i-16 for i in idx[16:]]
    elif b=='suppress':
        idx[24:]=[0]*8
    else:
        require(b in ('true','audit'))
    a=[[t[k][i] for i in idx] for k in ('x','y')]
    return dict(x=a[0],y=a[1],sha=sha(a),ok=t['ok'])


def first(t,z,offset):
    wrong=np.flatnonzero((z+offset)%7!=t['y'])
    if not len(wrong):
        return None
    j=int(wrong[0])
    return dict(order=j+1,word=t['x'][j],forecast=int((z[j]+offset)%7),actual=t['y'][j])


def binning(item):
    if item is None:
        return 'none'
    n=item['order']
    return 'early' if n<=16 else 'middle' if n<=24 else 'last'


def confirm_choices(t,block,path,a):
    x,y=block['x'],block['y']
    n=len(x)
    z=(y[0]-2)%7
    med=a['medoid']
    f=a['project']
    v=a['learned']
    b=med['work']
    require(b==f['work'] and med['spec']==b['medoid'])
    require(all(a[name]['prefix']==block['sha'] for name in NAMES))
    require((b['orders'],b['offset'])==(n,z) and all(len(on(w))<=2 for w in x))
    cold=trajectory(BASELINE,x)[0][:,-1]
    direct=z<=1 and ((cold+z)%7).tolist()==y
    require(b['literal']==direct)
    counts=None
    if direct:
        require(BASELINE==med['spec']==f['spec'] and b['hits']==n)
    else:
        # Same compatible counts alone do not fix the projected choice. Verify
        # draws, votes and paid-head filters for each branch and its new replay.
        counts,_=check(x,y,med['spec'],f['spec'],b)
    require(plan_state(path,y)==(1 if direct else 9))
    require(v['upstream']==med['sha'] and v['cost']==total(med['cost'],path['cost'],v['emit']))
    require(v['work']==dict(method='learned',index=path['best']))
    rows=med['spec'][1]
    require(v['spec']==[path['programs'][path['best']],rows])
    from_words=np.array(x,dtype=int)
    commands=from_words[:,:-1].copy()
    commands[:,-1]+=8*from_words[:,-1]
    for i,links in enumerate(path['programs']):
        actual=physical([links,rows],commands)[0][:,-1]
        selected,hits=calibrate(actual,y)
        require(path['agreements'][i]==max(hits))
        if i:
            require(path['events'][i-1]['head']==selected)
    return counts


def replay(t,rec,s,numbers,totals,denoms):
    delayed(t)
    g=t['installation']
    k=t['k']
    require((g,t['sha'])==(rec['installation'],rec['sha']))
    blocks=rec['branches']
    require(set(blocks)==set(BLOCKS) and set(rec['first'])==set(NAMES))
    tests=jobs(g)
    truth,d=device(g,k)
    gold=np.hstack([(trajectory(truth,q)[0][:,-1]+d)%7 for q in tests])
    x,last=combined(t,g)
    estimates={}
    counts={}
    outcomes={m:{} for m in NAMES}
    for label in BLOCKS:
        b=view(t,label)
        n=len(b['x'])
        delivered=blocks[label]
        require(delivered['sha']==b['sha'])
        a=delivered['programs']
        scores=delivered['grades']
        frozen={'frozen-'+name for name in NAMES} if label=='true' else set()
        require(set(a)==set(scores)==set(NAMES)|frozen)
        counts[label]=confirm_choices(t,b,delivered['path'],a)
        s['branch_histories']+=1
        s['programs']+=len(a)
        s['orders_by_budget']+=n
        for name,v in a.items():
            slot=name.removeprefix('frozen-')
            tag=label
            if name in frozen:
                require(v==blocks['early']['programs'][slot])
                tag='frozen'
            if slot=='learned':
                layout=lower(v['spec'])
                require(all(v[q]==value for q,value in layout.items()))
                if v['sha'] not in estimates:
                    estimates[v['sha']]=predictions(v,x,last,False)
            else:
                vm=machine(v)
                if v['sha'] not in estimates:
                    estimates[v['sha']]=np.hstack([exercise(vm,v['spec'],u) for u in (t['x'],*tests)])
            values=estimates[v['sha']]
            branch=view(dict(x=t['x'],y=values[:32].tolist(),ok=t['ok']),label)
            preds=np.array(branch['y'])
            grade=scores[name]
            n_hits=scored(b,v,n,preds,values[32:],gold,grade)
            s['grades']+=1
            s['max_fit_cpu']=max(s['max_fit_cpu'],v['cost']['cpu']+grade['fee']['cpu'])
            s['max_fit_kib']=max(s['max_fit_kib'],v['cost']['kib'],grade['fee']['kib'])
            s['ineligible']+=int(not grade['ok'])
            if name not in frozen and slot in ('medoid','project'):
                require(grade['head']==d and max(grade['hits'])==v['work']['hits' if slot=='project' else 'medoid_hits'])
                if slot=='medoid':
                    require(max(grade['hits'])==n)
            outcomes[slot][tag]=n_hits
            if k in ('Keep','Code'):
                s['imperfect_control']+=int(n_hits<256)
        if label=='audit':
            orig=blocks['true']
            require(delivered['path']|{'cost':None}==orig['path']|{'cost':None})
            for m in NAMES:
                require(all(v==orig['programs'][m][key] for key,v in a[m].items()
                            if key not in ('emit','cost')))
                require(all(v==orig['grades'][m][key] for key,v in scores[m].items()
                            if key not in ('fee','execution')))
    require(counts['repeat']==counts['empty']==counts['early'])
    require(counts['true']==counts['audit'])
    if counts['true'] is not None:
        require(all(0<=v<=w<=u for v,w,u in zip(counts['true'],counts['suppress'],counts['early'])))
    entry={}
    for m in NAMES:
        o=blocks['early']
        old=o['grades'][m]['head']
        vals=estimates[o['programs'][m]['sha']]
        error=first(t,vals[:32],old)
        require(rec['first'][m]==error)
        apparent=first(t,vals[:32],d)
        require(error==apparent or binning(error)=='early')
        category=binning(error)
        hits=outcomes[m]
        entry[m]=dict(first=None if error is None else error['order'],
                      forced=None if apparent is None else apparent['order'],hits=hits)
        for q in (k,'control' if k in ('Keep','Code') else 'changed'):
            totals[f'{m} {q}'].update(hits)
            denoms[f'{m} {q}'][category]+=1
        if k not in ('Keep','Code'):
            rows=numbers[f'{m} {category}']
            rows['n']+=1
            rows['wrong_head16']+=old!=d
            rows['recalibration']+=int(blocks['true']['grades']['frozen-'+m]['head']!=old)
            for q in ('suppress','repeat','empty','frozen'):
                z=hits['true']-hits[q]
                rows[q+'_difference']+=z
                rows[q+'_wins']+=z>0
                rows[q+'_losses']+=z<0
                lab='true' if q=='frozen' else q
                field='frozen-'+m if q=='frozen' else m
                live=blocks['true']['grades'][m]
                ref=blocks[lab]['grades'][field]
                rows[q+'_body_changed']+=live['artifact']!=ref['artifact']
                rows[q+'_feature_changed']+=live['feature']!=ref['feature']
                rows[q+'_decision_changed']+=live['prediction']!=ref['prediction']
                rows[q+'_head_changed']+=live['head']!=ref['head']
            rows['perfect_true']+=hits['true']==256
    s['distinct_per_tape']+=len(estimates)
    s['actual_moves']+=t['moves']
    return dict(by_method=entry,mass=[counts[m] for m in ('early','suppress','true')])


def audit(root):
    tapes=archive(root,'buy-late')
    records=archive(root,'late')
    s=Counter()
    numbers=defaultdict(Counter)
    totals=defaultdict(Counter)
    denoms=defaultdict(Counter)
    cases={}
    for t,r in zip(tapes,records,strict=True):
        q=replay(t,r,s,numbers,totals,denoms)
        if t['k'] not in ('Keep','Code'):
            cases[f"{t['g']} {t['k']}"]=q
    return dict(stats=s,cohorts=numbers,totals=totals,first=denoms,rows=cases)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    print(json.dumps(audit(p.parse_args().root),sort_keys=True,separators=(',',':')))
