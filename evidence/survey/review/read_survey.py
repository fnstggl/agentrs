"""Check survey purchases, admissibility, pre-reply proposals and fresh readings."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import numpy as np
if __package__:
    from . import survey_math as a
else:
    import survey_math as a

GROUPS=range(452400,452408)
KEYS=[(g,k) for g in GROUPS for k in a.INSTALL]
BUYERS=['scatter','strips','mesh','adapt','rival']


def archive(root,name):
    raw=gzip.decompress((Path(root)/(name+'.json.gz')).read_bytes())
    items=json.loads(raw)
    a.check(raw==a.canonical(items) and [(q['g'],q['k']) for q in items]==KEYS,name)
    return items


def cost(v,limit=None):
    a.check(set(v)=={'kib','cpu','wall'} and type(v['kib']) is int and v['kib']>0 and
            all(math.isfinite(t) and t>=0 for t in v.values()),'telemetry')
    return limit is None or (v['kib']<=512*1024 and v['cpu']<=limit)


def compact(x,d):
    possible=[dict(kind='flat')]+[dict(kind='key',direction=j) for j in range(4)]
    return [m for m in possible if np.array_equal(a.predict(m,x),d)]


def components(x,d,mode):
    # Each path fixes signs relative to its launch. Merge intersecting patches
    # after reconciling their relative sign on the first common site.
    patches=[]
    for w,answer in zip(x,d,strict=True):
        seen={w[0]:1}
        history=[1]
        site=w[0]
        prev=None
        for cmd,v in zip(w[1:],answer,strict=True):
            site=a.neighbor(site,cmd)
            if cmd!=prev:
                run=history[-1]
            ref=run if mode=='run' else history[-2] if len(history)>=2 else history[0]
            label=ref if v==1 else -ref
            if seen.setdefault(site,label)!=label:
                return None
            prev=cmd
            history.append(label)
        left=[]
        for patch in patches:
            joint=seen.keys() & patch.keys()
            if not joint:
                left.append(patch)
                continue
            shared=min(joint)
            flip=seen[shared]*patch[shared]
            for p,r in patch.items():
                sign=flip*r
                if seen.setdefault(p,sign)!=sign:
                    return None
        patches=left+[seen]
    order=sorted(patches,key=min)
    labels=np.zeros(576,dtype=np.int8)
    tags=np.full(576,-1,dtype=np.int32)
    for i,patch in enumerate(order):
        first=patch[min(patch)]
        for site,v in patch.items():
            labels[site]=v*first
            tags[site]=i
    sizes=[len(p) for p in order]
    return (dict(sizes=sizes,visits=sum(sizes),free=575+len(sizes)-sum(sizes)),labels,tags)


def laws(x,d):
    return {k:z for k in ('lag','run') if (z:=components(x,d,k)) is not None}


def torus():
    side=np.arange(24)
    diff=((side[:,None]-side+12)%24)-12
    return (diff[:,None,:,None]**2+diff[None,:,None,:]**2).reshape(576,576)


DIST=torus()


def scheduled():
    rng=np.random.default_rng(455091)
    scatter=[[int(rng.integers(576))]+[int(rng.integers(4)) for _ in range(12)]
             for _ in range(30)]
    rows=(0,12,6,18,3,15,9,21,1,13,7,19,4,16,10,22,2,14,8,20,5,17,11,23)
    strips=[[r*24+c]+12*[0] for r in rows for c in (0,12)]
    return dict(scatter=scatter,strips=strips)


FIXED=scheduled()


def menu(x):
    rng=np.random.default_rng(455092+len(x))
    used=np.unique(a.locations(x))
    reach=DIST[:,used].min(1)
    starts=rng.integers(576,size=32).tolist()+used[rng.integers(len(used),size=32)].tolist()
    starts+=np.argsort(reach+rng.random(576))[-32:].tolist()
    paths=[]
    for i,site in enumerate(starts):
        straight=i%4
        cmds=12*[straight]
        if i%3:
            j=int(rng.integers(3,10))
            turn=(straight+2*int(rng.integers(2))-1)%4
            for q in range(j,12 if i%3==1 else 9):
                cmds[q]=turn
        paths.append([site]+cmds)
    paths=[paths[j] for j in rng.permutation(96)]
    pos=a.locations(paths)
    return paths,pos,reach



def rival_support(x,y,logs):
    d=np.abs(y)
    states=laws(x,d)
    simple=compact(x,d)
    flat=int(dict(kind='flat') in simple)
    a.check(logs['orders']==len(x) and logs['flat_possible']==flat
            and logs['key_options']==len(simple)-flat,'Rival controls')
    # Active path components count sites independent of law validity.
    groups=[]
    for path in x[2:]:
        points=set(a.locations([path])[0])
        other=[]
        for before in groups:
            if points & before:
                points.update(before)
            else:
                other.append(before)
        groups=other+[points]
    for k in ('lag','run'):
        a.check(logs[k+'_possible']==int(k in states),'Rival policy')
        a.check(logs[k+'_visited']==sum(map(len,groups))
                and logs[k+'_components']==len(groups),'Rival coverage')
    return states,simple


def rival_prefix(x,y,logs,path):
    states,simple=rival_support(x,y,logs)
    d=np.abs(y)
    if len(x)==2:
        code=1
        a.check(path==[0]*13,'Rival first')
    elif len(states)==2 and 2 in d:
        code=2
        i,j=map(int,np.unravel_index(int((d==2).argmax()),d.shape))
        v=x[i][j+1]
        launch=int(a.locations([x[i]])[0,j])
        a.check(path==[launch,v,v^2,v]+[(v+1)%4]*9,'Rival contrast')
    elif len(x)==3:
        code=3
        a.check(path==[0]+6*[1]+4*[2]+2*[3],'Rival second')
    else:
        code=(4,6,5)[len(states)]
    a.check(logs['design']==code,'Rival branch')
    return path,logs


def action(b,x,y,work,original):
    n=len(x)
    if n<2:
        return a.OPENING[n],{}
    if b=='rival':
        return rival_prefix(x,y,work,original)
    if b in FIXED:
        return FIXED[b][n-2],{}
    if n<4:
        return [300*(n-2),0,2,1,3,2,0,3,1,0,0,0,0],{}
    paths,pos,dist=menu(x)
    value=dist[pos].sum(1)
    meta=dict(words=paths,geometry=value.tolist())
    if b=='adapt':
        d=np.abs(y)
        states=laws(x,d)
        simple=compact(x,d)
        meta.update(modes={k:z[0] for k,z in states.items()},control=simple[0] if simple else None)
        if len(states)==2 and 2 in d:
            row,col=map(int,np.unravel_index(int((d==2).argmax()),d.shape))
            launch=int(a.locations([x[row]])[0,col])
            cmd=x[row][col+1]
            meta.update(contrast=[row,col],forecast=[[2,1],[2,2]])
            return [launch,cmd,cmd^2]+10*[cmd],meta
        if states:
            h,label,tags=next(iter(states.values()))
            observed=np.flatnonzero(label)
            one_hot=(tags[observed,None]==np.arange(len(h['sizes']))).astype(float)
            weight=np.exp(-DIST[:,observed].astype(float)/7.)
            strength=np.abs(weight@(one_hot*label[observed,None]))
            # Match the reference matrix product order for exact FP byte seals.
            u=1-strength.max(axis=1)/(.25+(weight@one_hot).sum(axis=1))
            u[observed]=0.
            bonus=[max(len(set(map(int,row)) - {-1})-1,0) for row in tags[pos]]
            value=u[pos].sum(1)+.07*np.sqrt(dist[pos]).sum(1)+1.8*np.asarray(bonus)
            meta.update(merge=bonus,uncertain=a.sha(u.tobytes()))
    pick=int(value.argmax())
    meta.update(scores=value.tolist(),pick=pick)
    return paths[pick],meta


def snapshot(t,n):
    x=t['x'][:n]
    d=np.abs(t['y'][:n])
    states=laws(x,d)
    aliases=compact(x,d)
    model,s=a.source(t['g'],t['k'])
    nodes=int(np.unique(a.locations(x)).size)
    if model['kind'] in ('lag','run'):
        a.check(model['kind'] in states,'true policy')
        _,labels,tags=states[model['kind']]
        sign=labels*(1-2*np.array(model['field']))
        for tag in np.unique(tags[tags>=0]):
            a.check(np.ptp(sign[tags==tag])==0,'wrong phase')
    else:
        a.check(model in aliases,'compact miss')
    for mode,(desc,z,tags) in states.items():
        spec=dict(kind=mode,field=(z>0).astype(int).tolist())
        a.check(desc['visits']==nodes and np.array_equal(a.predict(spec,x),d),'relative signs')
    return dict(compact=len(aliases),sites=nodes,laws=list(states),
                free={k:z[0]['free'] for k,z in states.items()})


def bought(b,t,r):
    a.check(set(t)=={'g','k','x','y','sha','log','prices','cost'},'tape')
    a.check(len(t['log'])==len(t['x'])==len(t['y'])==32,'length')
    x,y=[],[]
    counts=Counter()
    model,s=a.source(t['g'],t['k'])
    for i,(w,o,log) in enumerate(zip(t['x'],t['y'],t['log'],strict=True)):
        a.word(w,12,i)
        a.check(len(o)==12 and all(type(v) is int and abs(v) in (1,2) for v in o),'reply')
        path,info=action(b,x,y,log['work'],w)
        a.check(path==w,'order')
        a.check(a.canonical(log)==a.canonical(dict(before=a.sha([x,y,path,info]),work=info)),
                ('precommit',b,t['g'],t['k'],i))
        actual=s*a.predict(model,[w])[0]
        a.check(o==actual.tolist(),'response')
        if b=='rival' and i>=2:
            counts['branch_'+str(info['design'])]+=1
        if 'words' in info and b in ('mesh','adapt'):
            counts['menus']+=1
            counts['offers']+=len(info['words'])
            if 'contrast' in info:
                counts['contrast']+=1
                if model['kind'] in ('lag','run'):
                    j=int(model['kind']=='run')
                    a.check(np.abs(actual[:2]).tolist()==info['forecast'][j],'contrast forecast')
        x.append(w)
        y.append(o)
    core=dict(x=x,y=y,log=t['log'],prices={str(n):a.fees(n) for n in (16,32)},sha=a.sha([x,y]))
    a.check(core['sha']==t['sha'] and a.canonical(core['prices'])==a.canonical(t['prices']),'ledger')
    playback=dict(g=t['g'],k=t['k'],sha=core['sha'],replay=a.sha(core),actions=0,cost=r['cost'])
    a.check(a.canonical(playback)==a.canonical(r),'replay')
    counts['eligible']+=cost(t['cost'],10)
    counts['playback']+=cost(r['cost'])
    return counts


def read_goals(root):
    goals=archive(root,'goals')
    for row in goals:
        g,k=row['g'],row['k']
        x=a.fresh(g)
        m,s=a.source(g,k)
        a.check(a.canonical(row['x'])==a.canonical(x),'goals stream')
        for w in x:
            a.word(w,24)
        truth=(s*a.predict(m,x)).tolist()
        a.check(a.canonical(truth)==a.canonical(row['y']),'target answers')
        cost(row['cost'])
    return goals


def review(root,b):
    tapes=archive(root,'tapes-'+b)
    replay=archive(root,'repeat-'+b)
    total=Counter()
    summary={str(n):{} for n in (16,32)}
    for t,r in zip(tapes,replay,strict=True):
        total.update(bought(b,t,r))
        for n in (16,32):
            z=snapshot(t,n)
            h=summary[str(n)].setdefault(t['k'],Counter())
            h.update(sites=z['sites'],compact=z['compact'],both_laws=int(len(z['laws'])==2),
                     ambiguous_compact=int(z['compact']>1),structural=int(bool(z['laws'])))
            if t['k'] in ('Run','Lag'):
                h['free']+=z['free'][t['k'].lower()]
    divergence=[]
    for i in range(0,len(tapes),5):
        flat,flip,key,lag,run=tapes[i:i+5]
        if b!='rival':
            a.check(flat['x']==flip['x'],'display dependence')
        for j in range(32):
            a.check(lag['x'][j]==run['x'][j],'paired chronology')
            if lag['y'][j]!=run['y'][j]:
                divergence.append(j+1)
                break
        else:
            divergence.append(None)
    return dict(orders=a.fees(32*len(tapes)),cases=len(tapes),costs=dict(total),signed_first=divergence,
                summary=summary,sha=a.sha(tapes),repeat=a.sha(replay))


def main(root,buyers):
    receipts={b:review(root,b) for b in buyers}
    goals=read_goals(root)
    return dict(groups=len(GROUPS),per_case={str(n):a.fees(n) for n in (16,32)},
                buyers=receipts,goal_readings=len(goals)*128*24,goals_hash=a.sha(goals),
                min_abs_field=min(a.surface(g)[3] for g in GROUPS))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--buyers',choices=BUYERS,nargs='+',default=BUYERS)
    args=p.parse_args()
    print(a.canonical(main(args.root,args.buyers)).decode())
