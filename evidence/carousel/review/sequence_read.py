"""Reconstruct every paid-only path and emitted dependency graph. One CPU."""
from collections import Counter
from ctypes import CDLL,c_int,c_void_p
from itertools import combinations
from pathlib import Path
import gzip
import json
import sys
import time
import numpy as np
if __package__:
    from .practice_read import ensure,digest,solve,ashex
else:
    from practice_read import ensure,digest,solve,ashex

BUYERS=('rival','single','plain','pulse','pairs','mixed')
METHODS=('learned','identity','exchange','marginal','paid','random')
NAMES=('Keep','Code','Direct','Yield','Dwell')
BASE=[[1,-1,1,-1,1,-1,0]]*6
EDGES=list(combinations(range(6),2))
LINKS=[(0,0)]+[link for link in EDGES for _ in range(2)]
MENU=[(j,0) for j in range(31)]+[(i,j) for i in range(1,31) for j in range(i+1,31) if LINKS[i]!=LINKS[j]]
A,B=np.asarray(MENU).T
MOTION=np.zeros((451,15),dtype=np.int8)
for i,links in enumerate(MENU):
    for link in links:
        if link:
            MOTION[i,(link-1)//2]=2-link%2
CANCEL=(MOTION==1).sum(1)
PAUSE=(MOTION==2).sum(1)
GAP=np.asarray([min(2*(v-u),13-2*(v-u))/6 for u,v in EDGES])
LENGTH=(GAP*(MOTION>0)).sum(1)
DELAY=(GAP*(MOTION==2)).sum(1)
INTERSECT=np.asarray([int(bool(b and set(LINKS[a])&set(LINKS[b]))) for a,b in MENU])


def engine(path):
    native=CDLL(str(Path(path).resolve())).stage
    native.argtypes=[c_int,c_int]+[c_void_p]*4
    native.restype=None
    def predict(rows,masks,x):
        values=[]
        for a in (rows,masks,x):
            v=np.asarray(a)
            ensure(v.dtype.kind=='i' and -1<=v.min() and v.max()<=12,'integer')
            values.append(np.ascontiguousarray(a,dtype=np.int8))
        table,edges,tapes=values
        ensure(table.shape==(6,7) and table.max()<=1,'table')
        ensure(edges.ndim==2 and edges.shape[1]==15 and 1<=len(edges)<=451 and
               edges.min()>=0 and edges.max()<=2,'edges')
        ensure(tapes.ndim==2 and tapes.shape[1]==6 and 1<=len(tapes)<=32 and
               tapes.min()>=0 and tapes[:,:5].max()<8,'x')
        results=np.empty((len(edges),len(tapes)),np.int8)
        native(len(edges),len(tapes),*(a.ctypes.data for a in values+[results]))
        return results
    return predict


def features(p,y):
    # Same public feature specification, computed in single-trajectory form.
    f=np.empty((451,39))
    r=(p-y)%7
    ok=r==0
    exact=ok.sum(1)/len(y)
    diff=exact-exact[0]
    f[:,0]=1
    f[:,1]=exact[0]
    f[:,2]=exact
    f[:,3]=diff
    f[:,4]=np.minimum(r,7-r).mean(1)
    f[:,5]=(p!=p[0]).mean(1)
    f[:,6]=(ok&~ok[0]).mean(1)
    f[:,7]=(~ok&ok[0]).mean(1)
    f[:,8]=CANCEL
    f[:,9]=PAUSE
    f[:,10]=LENGTH
    f[:,11]=DELAY
    f[:,12]=(CANCEL==2)|(PAUSE==2)
    f[:,13]=INTERSECT
    f[:,14]=np.minimum(diff[A],diff[B])
    f[:,15]=np.maximum(diff[A],diff[B])
    f[:,16]=diff[A]*diff[B]
    f[:,17]=((p[A]!=p[0])&(p[B]!=p[0])).mean(1)
    f[:,18]=((p!=p[A])&(p!=p[B])).mean(1)
    f[:,19]=((p+p[0]-p[A]-p[B])%7!=0).mean(1)
    f[:,20]=diff-diff[A]-diff[B]
    for i in range(3):
        f[:,21+6*i:27+6*i]=f[:,[3,5,10,13,19,20]]*(PAUSE==i)[:,None]
    return f


def score(kind,theta,f,last):
    if kind in ('random','paid'):
        return f[:,3]
    if last:
        return (f@theta['single'])[:,int(kind=='exchange')]
    if kind=='marginal':
        marginal=(f@theta['single'])[:,0]
        return marginal[A]+marginal[B]
    return (f@theta['joint'])[:,int(kind=='exchange')]


def slate(kernel,rows,x,y,bound):
    # Permit overwrites for the diagnostic forecast matrix only. A selectable
    # modification must be entirely disjoint from all locked edge sites.
    masks=np.where(MOTION>0,MOTION,bound)
    raw=kernel(rows,masks,x)
    offsets=(y-raw)%7
    votes=np.stack([(offsets==i).sum(1) for i in range(7)],axis=1)
    heads=votes.argmax(1).astype(np.int8)
    p=(raw+heads[:,None])%7
    return heads,p,features(p,y),votes.max(1)


def path(kernel,theta,m,rows,x,y,prior,protected):
    kind='learned' if m=='identity' else m
    random=np.random.default_rng([248911,len(y)])
    agreements=[]
    log=[]
    programs=[[]]
    total=[0.]
    current=np.zeros(15,dtype='i1')
    costs=[]
    if protected:
        ensure(rows==BASE,'protected rows')
        agreements=[len(y)]
    else:
        for step in range(8):
            heads,p,f,hits=slate(kernel,rows,x,y,current)
            if step==0:
                agreements.append(int(hits[0]))
            ensure(hits[0]==agreements[-1],'paid prefix continuity')
            # Last step contains only the two remaining single actions.
            free=np.flatnonzero((CANCEL+PAUSE==(1 if step==7 else 2))&
                                ~((MOTION>0)&(current>0)).any(axis=1))
            ensure(len(free)==[420,312,220,144,84,40,12,2][step],'menu size')
            eligible=score(kind,theta,f,step==7)[free]
            k=int(random.integers(len(free))) if kind=='random' else int(np.argmax(eligible.round(12)))
            chosen=int(free[k])
            value=float(eligible[k])
            current+=MOTION[chosen]
            ensure(current.max()<=2,'site collision')
            items=[int(i*2+current[i]) for i in np.flatnonzero(current)]
            programs.append(items)
            agreements.append(int(hits[chosen]))
            total.append(total[-1]+value)
            log.append(dict(candidates=len(free),attempts=451,index=chosen,head=int(heads[chosen]),
                            forecasts=digest(p.tobytes()),score=digest(eligible.tobytes()),
                            feature=digest(f.tobytes()),step=value))
            if not step and kind!='random':
                old=prior[m]
                ensure(old['work']['scores']==log[-1]['score'] and old['work']['feature']==log[-1]['feature'] and
                       old['work']['responses']==log[-1]['forecasts'] and
                       old['work']['rotation']==digest(heads.tobytes()),'first-slate scores')
                select=chosen if np.round(value,12)>0 else 0
                ensure(old['spec']==[list(MENU[select]),rows] and select==old['work']['index'],'two-link agreement')
    return dict(events=log,cumulative=total,agreements=agreements,programs=programs,
                parameter=None if protected or kind in ('random','paid') else digest(ashex(theta)),
                best=int(np.argmax(np.round(total,12))),paid=agreements.index(max(agreements)))


def graph(program,table):
    nodes={}
    def add(op,*args):
        return nodes.setdefault((op,*args),len(nodes))
    sensor=add('input')
    token=add('gather',sensor,tuple(range(8))*13)
    window=add('gather',sensor,tuple((i//8)*13 for i in range(104)))
    yes=add('constant',1)
    no=add('constant',0)
    holds={}
    for link in program:
        if link%2==0:
            for p in LINKS[link]:
                holds.setdefault(p,len(holds)+6)
    initial=[0,2,4,6,8,10]+[0]*len(holds)
    current=[add('read',i) for i in range(6)]
    tentative=[]
    for j,row in enumerate(table):
        movement=add('gather',token,tuple([1]+[x+1 for x in row]))
        if j in holds:
            active=add('compare',add('read',holds[j]),yes)
            movement=add('select',active,yes,movement)
        shifted=add('combine',current[j],movement)
        tentative.append(add('gather',shifted,(12,*range(13),0)))
    flags={}
    for link in program:
        p,q=LINKS[link]
        match=add('compare',tentative[p],tentative[q])
        for i in (p,q):
            key=(link%2,i)
            flags[key]=add('select',match,yes,flags.get(key,no))
    total=no
    read=tuple(int((b-a)%13<4) for a in range(13) for b in range(13))
    for i,step in enumerate(tentative):
        if (1,i) in flags:
            stop=add('compare',flags[1,i],yes)
            step=add('select',stop,current[i],step)
        if i in holds:
            was=add('compare',add('read',holds[i]),yes)
            add('write',holds[i],add('select',was,no,flags[0,i]))
        add('write',i,step)
        total=add('combine',total,add('gather',add('combine',step,window),read))
    data=dict(initial=initial,nodes=list(nodes),out=total)
    raw=json.dumps(data,separators=(',',':'),sort_keys=True)
    charge=sum(1+(len(op[2]) if op[0]=='gather' else 0) for op in nodes)
    ensure(len(nodes)<=256 and charge<=65536 and len(initial)<=32,'graph limit')
    return dict(spec=[program,table],raw=raw,bytes=len(raw),sha=digest(data),nodes=len(nodes),
                cells=len(initial),charge=charge)


def add(*bills):
    return dict(cpu=sum(a['cpu'] for a in bills),wall=sum(a['wall'] for a in bills),kib=max(a['kib'] for a in bills))


def unpack(root,name):
    return json.loads(gzip.decompress((root/(name+'.json.gz')).read_bytes()))


def matched(root,folder,h):
    receipt=unpack(root,f'practice-{h}')
    last=(folder/str(h)/'100.json').read_bytes()
    ensure(digest(last)==receipt['end'],'checkpoint commitment')
    state={k:np.frombuffer(bytes.fromhex(raw),'<f8').reshape(39,41) for k,raw in json.loads(last)['state'].items()}
    params=solve(state)
    ensure(digest(ashex(params))==receipt['params']['100'],'ridge digest')
    return params


def check_path(row,computed):
    for k,v in computed.items():
        ensure(row[k]==v,'recorded path '+k)


def unit(kernel,theta,t,a,c,d,n,counters):
    suffix='' if n==16 else '-cold'
    x=t['x'][:n]
    observed=t['y'][:n]
    y=np.array(observed)
    prefix=digest([x,observed])
    parent=a['arms']['medoid'+suffix]
    rows=parent['spec'][1]
    protected=(y[0]-2)%7<=1 and np.all((kernel(BASE,np.zeros((1,15),int),x)[0]+y[0]-2)%7==y)
    ensure(prefix==parent['prefix'],'anchor fit')
    paths=d['paths'][str(n)]
    ensure(set(paths)==set(METHODS),'paths')
    previous={m:c['arms'][m+suffix] for m in METHODS}
    records={}
    for m in METHODS:
        trajectory=path(kernel,theta,m,rows,x,y,previous,protected)
        check_path(paths[m],trajectory)
        records[m]=trajectory
        counters['paths']+=1
        counters['steps']+=len(trajectory['events'])
        counters['protected']+=int(protected)
        if m!='random':
            old=previous[m]
            links=[k for k in old['spec'][0] if k]
            ensure(old['prefix']==prefix and old['upstream']==parent['sha'],'anchor identity')
            ensure(links in trajectory['programs'][:2],'earlier eligibility')
            counters['first_agreements']+=1
        if m=='learned' and not protected:
            initial=trajectory['events'][0]['step']
            counters['learned_openings']+=1
            counters['nonpositive_start']+=int(np.round(initial,12)<=0)
            counters['changes_after_initial']+=int(trajectory['best']>1)
            counters['stops_at_zero']+=int(trajectory['best']==0)
            counters['strictly_worse_paid']+=int(trajectory['agreements'][trajectory['best']]<max(trajectory['agreements']))
            counters['all_delay']+=int(all(k%2==0 for k in trajectory['programs'][-1]))
            counters['all_cancel']+=int(all(k%2 for k in trajectory['programs'][-1]))
        actions={m:trajectory['paid' if m in ('paid','random') else 'best']}
        if m in ('learned','marginal','exchange'):
            actions[m+'-paid']=trajectory['paid']
        if m=='learned':
            actions['all']=len(trajectory['programs'])-1
        for name,j in actions.items():
            v=d['arms'][name+suffix]
            want=graph(trajectory['programs'][j],rows)
            ensure(all(v[k]==val for k,val in want.items()),'artifact '+name)
            ensure(v['work']==dict(method=m,index=j) and v['prefix']==prefix and
                   v['upstream']==parent['sha'],'release')
            ensure(add(parent['cost'],paths[m]['cost'],v['emit'])==v['cost'],'prices')
            counters['artifacts']+=1
            counters['price_excess']+=int(v['cost']['cpu']>5 or v['cost']['kib']>512*1024)
    ensure(records['identity']==records['learned'],'identity')


def run(root,folder,kernel):
    weights=[matched(root,folder,i) for i in range(8)]
    totals=Counter()
    schedules={}
    for buyer in BUYERS:
        start=time.process_time()
        logs=[unpack(root,s+'-'+buyer) for s in ('buy','challenge','contact','assembly')]
        for items in logs:
            ensure([(a['g'],a['k']) for a in items]==[(g,k)for g in range(1046400,1046408) for k in NAMES],'roster')
        counts={}
        for n in (16,32):
            aggregate=Counter()
            for i,data in enumerate(zip(*logs)):
                t=data[0]
                ensure(all(z['sha']==digest([t['x'],t['y']]) for z in data),'tapes')
                unit(kernel,weights[i//5],*data,n,aggregate)
            counts[n]=aggregate
            totals.update(aggregate)
        schedules[buyer]=counts
        print(buyer,'CPU seconds',time.process_time()-start,file=sys.stderr)
    return dict(totals=totals,schedules=schedules)


if __name__=='__main__':
    root=Path(sys.argv[2] if len(sys.argv)>2 else 'carousel')
    statfolder=Path(sys.argv[3] if len(sys.argv)>3 else 'work/.cache/carousel/training')
    print(json.dumps(run(root,statfolder,engine(sys.argv[1])),sort_keys=True,separators=(',',':')))
