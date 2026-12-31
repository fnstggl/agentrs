"""Independent comparison equations, motion reachability, and restricted graph template."""
from functools import lru_cache
import json
import math
import numpy as np
if __package__:
    from . import survey_math as a, read_survey as u, waypoint_math as w
    from .read_calibration import RANGES,errors
else:
    import survey_math as a, read_survey as u, waypoint_math as w
    from read_calibration import RANGES,errors


TILES=4*31**2
LOOK=[2]*TILES+[1]*(TILES+3601)
BINS=np.digitize(np.arange(289),RANGES,right=True)
GEOM=[round(900*(1-2*math.acos(math.exp(-j/9))/math.pi)) for j in RANGES]
METHODS=('direct','blank','pooled','geometry','shift','cut','sham','restore')


def specification(m,record,code,values):
    thresholds=dict(blank=[0]*7,pooled=record['pooled']['tau']*7,geometry=GEOM,
                    shift=record['shifted']['tau'])
    a.check(m in METHODS,'arm')
    return dict(values=(values*(-1 if m=='sham' else 1)).tolist(),code=code,
                tau=thresholds.get(m,record['live']['tau']),cut=m=='cut',blank=m=='sham')


def template(spec):
    # Initial position, launch flag, command and pending cell operator indices.
    code=spec['code']
    q,t=spec['values'],spec['tau']
    a.check(len(q)==576 and all(type(v) is int and abs(v)<=31 for v in q),'confidence')
    a.check(len(t)==7 and all(type(v) is int and 0<=v<=900 for v in t),'thresholds')
    a.check(tuple(code) in w.CODES and all(type(v) is int for v in code),'operand')
    nodes=[['input'],['constant',1],['constant',2],['read',0],['constant',0],['compare',3,4],
           ['write',0,1],['constant',4],['select',5,7,0],['read',1],['affine',9,5,0],
           ['combine',10,8],['gather',11,a.STEPS],['select',5,0,12],['write',1,13],
           ['read',3],['compare',15,8],['write',3,8],['read',2]]
    def add(*op):
        item=list(op)
        if item not in nodes:
            nodes.append(item)
        return nodes.index(item)
    def choose(i,possibilities):
        l,r=[possibilities[c] for c in code[i:i+2]]
        return l if l==r else add('select',16,r,l)
    ref,pending=choose(0,[9,18]),choose(2,[18,9,13])
    add('write',2,add('select',5,13,pending))
    def diff(i,j,delta):
        return add('combine',i,add('affine',j,-1,delta))
    distances=[((z+12)%24-12)**2 for z in range(-23,24)]
    squares=[]
    for table in (np.arange(576)//24,np.arange(576)%24):
        row=table.tolist()
        offset=diff(add('gather',13,row),add('gather',ref,row),23)
        squares.append(add('gather',offset,distances))
    bands=[4*t[-1 if spec['cut'] else i] for i in BINS]
    adjust=add('gather',add('combine',*squares),bands)
    data=[]
    for site in [13,ref]:
        cursor=add('gather',site,q)
        addr=add('combine',cursor,add('constant',31))
        sign=add('gather',addr,[0]*(32-int(spec['blank']))+[1]*(31+int(spec['blank'])))
        lock=add('gather',addr,[1]+[0]*61+[1])
        data.append((cursor,sign,lock))
    (p,i,lp),(r,j,lr)=data
    binary=add('select',add('compare',i,j),1,2)
    square=[pow(k,2) for k in range(-62,63)]
    plus=add('gather',add('combine',add('combine',p,r),add('constant',62)),square)
    minus=add('gather',diff(p,r,62),square)
    both_free=add('gather',add('combine',diff(plus,minus,TILES),adjust),LOOK)
    out=add('select',add('compare',add('combine',lp,lr),4),both_free,binary)
    return dict(nodes=nodes,initial=[0,0,0,4],out=out)


def artifact(spec):
    if 'code' in spec:
        graph=template(spec)
        raw=a.canonical(graph)
    else:
        raw=a.encode(spec)
        graph=json.loads(raw)
    short=raw.replace(a.canonical(a.STEPS),b'@move@').replace(a.canonical(LOOK),b'@change@')
    nodes=graph['nodes']
    units=len(nodes)+sum(len(v[-1]) for v in nodes if v[0]=='gather')
    a.check(len(nodes)<=256 and units<=65536 and len(graph['initial'])<=32,'caps')
    return graph,dict(spec=spec,raw=short.decode(),sha=a.sha(raw),nodes=len(nodes),
                      units=units,cells=len(graph['initial']))


def execute(graph,paths):
    # D01 subset validated by template equality. All reads see pre-step memory.
    data=np.asarray(paths)
    state=graph['initial']
    ops=[(op,args if op!='gather' else [args[0],np.asarray(args[1])]) for op,*args in graph['nodes']]
    out=[]
    for token in data.T:
        v=[]
        later=state.copy()
        for op,args in ops:
            if op=='input':
                z=token
            elif op=='read':
                z=state[args[0]]
            elif op=='write':
                later[args[0]]=v[args[1]]
                z=None
            elif op=='constant':
                z=args[0]
            elif op=='combine':
                z=v[args[0]]+v[args[1]]
            elif op=='select':
                z=np.where(v[args[0]],v[args[1]],v[args[2]])
            elif op=='affine':
                z=v[args[0]]*args[1]+args[2]
            elif op=='compare':
                z=v[args[0]]==v[args[1]]
            else:
                a.check(op=='gather' and np.min(v[args[0]])>=0,'table')
                z=args[1][v[args[0]]]
            v.append(z)
        state=later
        out.append(np.broadcast_to(v[graph['out']],token.shape))
    return np.stack(out[1:],axis=1)


def predict(sites,spec):
    i,j=sites
    values=np.asarray(spec['values'],int)
    left,right=values[i],values[j]
    observed=np.maximum(abs(left),abs(right))==31
    tau=np.asarray(spec['tau'])
    threshold=tau[-1] if spec['cut'] else tau[BINS[u.DIST[i,j]]]
    split=0 if spec['blank'] else 1
    ordinary=(left>=split)!=(right>=split)
    return 1+np.where(observed,ordinary,left*right < -threshold)


def held_upper(sites,spec,target):
    # Examiner diagnostic. Compute the maximum number of hits only. The
    # threshold choices achieving this value are never exported or used.
    i,j=sites
    v=np.asarray(spec['values'],int)
    left,right=v[i],v[j]
    unlocked=(abs(left)<31)&(abs(right)<31)
    p=-left*right
    variable=unlocked&(p>0)
    same=(target==1)
    fixed_different=((left>0)!=(right>0))&~unlocked
    fixed_ok=int(np.count_nonzero(~variable&(fixed_different!=same)))
    band=BINS[u.DIST[i,j]]
    idx=1802*band[variable]+901*(~same[variable])+p[variable]
    bins=np.bincount(idx,minlength=7*1802).reshape((7,2,901))
    return fixed_ok+int(variable.sum())-int(errors(bins).min(1).sum())


def relations(spec):
    row=np.arange(576)
    z=predict((row[:,None],row[None,:]),spec)==2
    a.check(np.array_equal(z,z.T) and not z.diagonal().any(),'symmetric')
    return z


def primary_triangle(changes):
    # If a binary labeling realizes all changes, fixing site zero fixes
    # the rest. Failure must give an odd triangle with that site.
    expected=changes[0,None,:]^changes[0,:,None]
    bad=np.flatnonzero(changes!=expected)
    if len(bad):
        i,j=map(int,divmod(int(bad[0]),576))
        bits=[int(changes[0,i]),int(changes[i,j]),int(changes[0,j])]
        a.check(sum(bits)==1,'nontransitive')
        return dict(sites=[0,i,j],bits=bits)


@lru_cache(25)
def support(code):
    # Track (last direction, saved position relative to previous position).
    # Translation invariance allows all launches for every reachable offset.
    states={(4,0,0)}
    able=np.zeros((24,24),bool)
    for _ in range(24):
        new=set()
        for last,sy,sx in states:
            for cmd,(dy,dx) in enumerate(((0,1),(1,0),(0,-1),(-1,0))):
                repeat=int(cmd==last)
                old=code[repeat]
                able[(dy-old*sy)%24,(dx-old*sx)%24]=True
                save=code[repeat+2]
                y,x=[(sy-dy,sx-dx),(-dy,-dx),(0,0)][save]
                new.add((cmd,y%24,x%24))
        states=new
    row,col=np.divmod(np.arange(576),24)
    mask=able[row[:,None]-row,col[:,None]-col]
    a.check(np.array_equal(mask,mask.T),'reflected offsets')
    return mask


def restricted_triangle(changes,support):
    equal=support&~changes
    # Two equalities and a change. Each change requires opposite underlying
    # signs, so a triangle of three changes is impossible for these rules.
    rows=[int.from_bytes(row,'little') for row in np.packbits(equal,axis=1,bitorder='little')]
    for i,j in zip(*np.nonzero(np.triu(changes&support,1))):
        shared=rows[i]&rows[j]
        if shared:
            return [int(i),int(j),(shared&-shared).bit_length()-1]
