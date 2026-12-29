"""Interpose separately at buyer and fit inputs while keeping the real port.
Development only. Neither host nor evaluator is an argument of the policy.
"""
from copy import deepcopy
from dataclasses import replace
from .worlds.bench import READ,STOP,press,Console
from .worlds.pairs import motion
from .reader import Reader
from .schema import require,load,Step,View,dump
from .deploy import Challenge,matched
from .run import episode,digest
from .panel import fast
from .oracle import support
from .credit import replay_step


class Separated:
    bytes=0

    def __init__(self,initialized,shadow,mode,meter):
        self.initialized=initialized
        self.shadow=shadow
        self.mode=mode
        self.meter=meter

    def begin(self,v):
        self.agent,self.reader,self.view=deepcopy(self.initialized)
        require(v==self.view==self.shadow.reset())
        self.fit=[]
        self.inputs=[]

    def choose(self,v):
        self.inputs.append(dump(self.view))
        return self.agent.choose(self.view)

    def update(self,row):
        a=row.decision.command
        alt,price=self.shadow.step(a)
        require(price==row.paid)
        self.meter.add('verification',steps=1,readings=int(a==READ),fees=price,resets=int(a[0]==3))
        post=alt if self.mode=='buyer' else row.post
        self.agent.update(replace(row,pre=self.view,post=post))
        self.view=post
        measured=alt if self.mode=='reader' else row.post
        self.reader.update(replace(row,post=measured))
        self.fit.append(dump(measured))

    def export(self,v):
        return self.reader.export(v)


class Replay(Challenge):
    def step(self,a):
        return replay_step(self,a)


def restart(record):
    # Refit all twelve signed projections exhaustively from the raw trace.
    v=load(record['initial'],View)
    events=[load(e,Step).post for e in record['steps']]
    d=dict(v.items)
    data=[([d[j][i] for j in range(6)],d[v.goal.handle][i]) for i in range(1,9)]
    for event in events:
        d=dict(event.items)
        if d[event.goal.handle][-1]>=0:
            data.append(([d[j][-1] for j in range(6)],d[event.goal.handle][-1]))
    _,j,b=min((sum((x[h]^z)!=y for x,y in data),h,z) for h in range(6) for z in range(2))
    return [((x>>j)&1)^b^v.goal.target for x in range(64)]


def fork(pair,index,buyer,cap,meter):
    """Clone all persistent actor state before choose. No test-time optimizer.
    The alternate actuation only affects buyer observations. Reader intervention
    keeps actual settings but uses the other driver's lamp.
    """
    w=pair[index]
    alternate=replace(w,movement=tuple(w.movement[((x<<1)&63)|(x>>5)] for x in range(64)))
    root=Challenge(w,support(pair),cap)
    v=root.reset()
    buyer.begin(v)
    r=Reader()
    r.begin(v)
    snap=deepcopy((buyer,r,v))
    raw={}
    info={}
    for mode in ('live','replay','buyer','reader','restored'):
        shadow=Console(pair[1-index] if mode=='reader' else alternate,cap)
        host=Replay(w,support(pair),cap) if mode=='replay' else deepcopy(root)
        if mode=='replay':
            shadow=Replay(w,support(pair),cap)
        p=Separated(snap,shadow,mode,meter)
        result=episode(host,p,meter,scorer=fast)
        raw[mode]=result
        steps=[load(e,Step) for e in result['steps']]
        genuine=p.fit==[dump(e.post) for e in steps]
        if mode!='reader':
            require(genuine)
        if mode=='replay':
            meter.add('verification',replays=len(steps))
            require(all(z.post.items==v.items for z in steps))
        if mode=='buyer':
            require(restart(result)==result['table'])
            meter.add('verification',fits=1,calls=1)
        info[mode]=dict(seq=''.join(str(z.pre.legal.index(z.decision.command)) for z in steps),
            digest=digest([result['log'],p.inputs,p.fit,result['table']]),fee=result['cost'],
            novel=len(host.observed-set(w.rows)),true_fit=genuine)
    require(info['restored']==info['live'] and info['reader']['seq']==info['live']['seq'])
    require(root.observe()==v and root.left==cap and root._frozen is None)
    fresh=restart(raw['live'])
    meter.add('verification',fits=1,calls=1,stored=len(bytes(fresh)))
    require(fresh==raw['live']['table'])
    raw['restart']=dict(raw['live'],table=fresh)
    info['restart']=dict(info['live'],digest=digest(fresh))
    for name,x in zip(raw,matched(list(raw.values()))):
        info[name]['quality']=x
    return info
