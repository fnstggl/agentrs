"""Replay the six value-based acquisition policies from complete paid prefixes."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import uniform_filter1d
if __package__:
    from . import read_survey as u,survey_math as a,waypoint_math as w
    from . import read_calibration as c,waypoint_forward as f,relative_math as r
else:
    import read_survey as u,survey_math as a,waypoint_math as w
    import read_calibration as c,waypoint_forward as f,relative_math as r


BUYERS=('delayed','short','blindpath','miscredit','spread','dissent')
STEPTABLE=np.asarray(a.STEPS)
BLIND=('blindpath','spread')


def histories(root):
    def get(name):
        return json.loads(gzip.decompress((root/(name+'.json.gz')).read_bytes()))
    calibration=c.calibration(root)
    policies=get('policies')
    value=get('value')
    a.check(len(calibration)==len(policies)==len(value)==8,'group coverage')
    for i,(v,p,z) in enumerate(zip(value,policies,calibration,strict=True)):
        a.check(v['group']==p['group']==z['g']==i and p['history']==a.sha(v),'policy source')
        a.check(v['prior']==p['weight']==z['weight'],'surface snapshot')
        for mode,trained in p['fits'].items():
            model=trained['parameters']
            a.check(a.sha(model)==trained['sha'] and len(model['mean'])==(12 if mode=='blindpath' else 36),
                    'policy integrity')
    return policies,calibration


def branch(x,y,blind):
    n=len(x)
    if n<2:
        return a.OPENING[n],dict(kind='rest')
    if n==2:
        return [0]*13,dict(kind='start')
    d=np.abs(y[2:])
    states={} if blind else u.laws(x[2:],d)
    if n==3 or (len(states)>1 and 2 in d):
        if not blind and 2 in d:
            i,j=divmod(int((d==2).argmax()),12)
            site=x[i+2][0]
            for cmd in x[i+2][1:j+1]:
                site=a.neighbor(site,cmd)
            move=x[i+2][1+j]
            turns=[0,2,0,1,3,2]+[0]*6
            chosen=[site]+[(move+k)%4 for k in turns]
            return chosen,dict(kind='test',observed=[i+2,j],alternatives=[[2,1,1],[2,2,2],[2,1,2]])
        return [12]+[1,3,2,0]*3,dict(kind='cover')
    return None,states


def menu(x):
    seen=np.unique(a.locations(x[2:]))
    rng=np.random.default_rng(503963+len(x))
    head=rng.integers(4,size=256)
    commands=np.broadcast_to(head[:,None],(256,12)).copy()
    for i in range(128,256):
        j=int(rng.integers(3,10))
        turn=1 if rng.integers(2) else -1
        commands[i,j:9 if i>=224 else 12]=(head[i]+turn)%4
    anchor=seen[rng.integers(len(seen),size=256)]
    contact=rng.integers(13,size=256)
    contact[::4]=0
    # Walk backward from each chosen contact using opposite steps.
    launch=anchor.copy()
    for i in range(11,-1,-1):
        prev=STEPTABLE[5*launch+(commands[:,i]^2)]
        launch=np.where(i<contact,prev,launch)
    paths=np.column_stack((launch,commands)).astype(np.int32)
    pos=a.locations(paths)
    a.check(np.array_equal(pos[np.arange(256),contact],anchor),'contact')
    return paths,pos,seen


def features(grid,score,pos,slow=False):
    def square(x,n):
        if slow:
            return sum(np.roll(x,(r,c),(0,1)) for r in range(-(n//2),n//2+1)
                       for c in range(-(n//2),n//2+1))/float(n*n)
        return uniform_filter1d(uniform_filter1d(x,n,axis=0,mode='wrap'),n,axis=1,mode='wrap')
    z=score.reshape(24,24).astype(float)/31
    seen=(grid.reshape(24,24)!=0).astype(float)
    uncertainty=1-np.square(z)
    mats=[seen]+[square(seen,k) for k in (3,7,11)]
    mats+=[uncertainty,square(uncertainty,3),square(uncertainty,7)]
    for k in (3,7):
        mats.append(square(z*z,k)-square(z,k)**2)
    mats.append(abs(square(z,7)))
    columns=[]
    for matrix in mats:
        gathered=matrix.ravel()[pos]
        columns.extend((gathered.mean(1),gathered.max(1),gathered.min(1)))
    along=z.ravel()[pos]
    dx=np.abs(along[:,1:]-along[:,:-1])
    columns.extend([dx.mean(1),dx.max(1),(dx*dx).mean(1),along.std(1),abs(along.mean(1)),
                    (np.sign(along[:,1:])!=np.sign(along[:,:-1])).mean(1)])
    return np.column_stack(columns)


def score(params,h):
    as32=lambda q:np.asarray(q,dtype=np.float32)
    mean=as32(params['mean'])
    x=(as32(h[:,:len(mean)])-mean)/as32(params['std'])
    v,b,g,c=map(as32,params['layers'])
    hidden=np.tanh(np.matmul(x,v.T)+b)
    return (.01*(hidden@g.T+c)).ravel()


def choose(b,x,y,policy,cal,directory):
    blind=b in BLIND
    w0,states=branch(x,y,blind)
    if w0 is not None:
        return w0,states
    paths,pos,visited=menu(x)
    control=None
    if not blind:
        simple=u.compact(x,np.abs(y))
        control=simple[0] if simple else None
    grid=np.zeros(576,np.int8)
    grid[visited]=1
    confidence=np.zeros(576,np.int16)
    meta=dict(kind=b,laws={k:v[0] for k,v in states.items()},menu=a.sha(paths.tobytes()),
              size=len(paths),unique=len(set(map(tuple,paths))))
    if not blind and not control:
        mode=next(iter(states))
        desc,grid,tag=states[mode]
        a.check(len(desc['sizes'])==1 and np.array_equal(np.flatnonzero(grid),visited),'one phase')
        z=f.forward(f.weights(directory,cal['g'],'live',cal['weight']),grid)
        confidence=c.anchors(grid,z)
        meta.update(mode=mode,prior=cal['weight'],logits=a.sha(z.tobytes()),confidence=a.sha(confidence.tobytes()))
    h=features(grid,confidence,pos)
    meta['features']=a.sha(h.astype(np.float32).tobytes())
    if len(x)==16:
        a.check(np.allclose(h,features(grid,confidence,pos,True),atol=2e-13,rtol=2e-13),'box statistics')
    if control or b=='spread':
        vals=-h[:,0]-.1*h[:,3]-.01*h[:,6]
        meta['control']=control
    elif b=='dissent':
        vals=h[:,12]
    else:
        policy_arm=policy['fits'][b]
        vals=score(policy_arm['parameters'],h)
        meta['policy']=policy_arm['sha']
    pick=int(vals.argmax())
    path=paths[pick].tolist()
    meta.update(pick=pick,values=vals.tolist())
    if not blind and not control:
        ij=w.refer([path],w.TARGET[mode])
        spec=dict(values=confidence,tau=cal['live']['tau'],cut=False,blank=False)
        meta['forecast']=(r.predict(ij,spec)[0]*y[0][0]).tolist()
    return path,meta


def check_case(b,t,again,policy,cal,directory,stats):
    x,y=[],[]
    a.check(len(t['x'])==len(t['y'])==len(t['log'])==32,'length')
    spec,s=a.source(t['g'],t['k'])
    for i,(path,obs,row) in enumerate(zip(t['x'],t['y'],t['log'],strict=True)):
        a.word(path,12,i)
        a.check(len(obs)==12 and all(type(v) is int and abs(v) in (1,2) for v in obs),'answers')
        chosen,meta=choose(b,x,y,policy,cal,directory)
        a.check(chosen==path,'proposal')
        a.check(a.canonical(row)==a.canonical(dict(work=meta,before=a.sha([x,y,path,meta]))),
                ('precommit',b,t['g'],t['k'],i,[k for k in meta if meta[k]!=row['work'].get(k)]))
        a.check((s*a.predict(spec,[chosen])[0]).tolist()==obs,'sensor')
        if 'values' in meta:
            stats.update(menus=1,offers=len(meta['values']),rejected=len(meta['values'])-1,
                         duplicates=len(meta['values'])-meta['unique'],
                         ties=int(meta['values'].count(max(meta['values']))>1))
            if 'forecast' in meta:
                stats.update(forecast_values=12,forecast_hits=sum(u==v for u,v in zip(obs,meta['forecast'])))
        if meta['kind']=='test':
            a.check(np.abs(obs[:3]).tolist()==meta['alternatives'][['Lag','Run','Key'].index(t['k'])],
                    'contrast')
            stats['contrasts']+=1
        x.append(path)
        y.append(obs)
    data=dict(x=x,y=y,log=t['log'],sha=a.sha([x,y]),prices={str(n):a.fees(n) for n in (16,32)})
    a.check(data['sha']==t['sha'] and data['prices']==t['prices'],'seal')
    a.check(again['sha']==data['sha'] and again['replay']==a.sha(data) and again['actions']==0,'repeat')
    stats.update(eligible=int(u.cost(t['cost'],10)),repeat=int(u.cost(again['cost'])))
    return {str(n):u.snapshot(t,n) for n in (16,32)}


def read(root,b,directory,banks):
    policies,calibration=banks
    tapes=u.archive(root,'tapes-'+b)
    replay=u.archive(root,'repeat-'+b)
    stats=Counter()
    summary={k:defaultdict(list) for k in ('Lag','Run')}
    for j,(t,z) in enumerate(zip(tapes,replay,strict=True)):
        group=j//5
        if b in BLIND:
            base=tapes[0 if b=='spread' else group*5]
            a.check(t['x']==base['x'] and all(i['work']==q['work'] for i,q in zip(t['log'],base['log'])),
                    'blind condition')
        snap=check_case(b,t,z,policies[group],calibration[group],directory,stats)
        if t['k'] in summary:
            for n,row in snap.items():
                summary[t['k']][n].append([row['sites'],len(row['laws']),row['free'][t['k'].lower()]])
    return dict(stats=stats,structural=summary,orders=a.fees(len(tapes)*32),sha=a.sha(tapes),repeat=a.sha(replay))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--buyers',nargs='+',choices=BUYERS,default=BUYERS)
    opt=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source=histories(opt.root)
    print(a.canonical({b:read(opt.root,b,opt.weights,source) for b in opt.buyers}).decode())
