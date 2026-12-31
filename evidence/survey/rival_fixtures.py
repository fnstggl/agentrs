"""Separate fixtures with unsigned sensor replay, synthetic goals and measured native calls."""
import hashlib
import json
import resource
import time
import unittest

import numpy as np
if __package__:
    from .rival import buy,solve
else:
    from rival import buy,solve

OPEN=[[0]+[4]*12,[300]+[4]*12]


def field(seed):
    r=np.random.default_rng(73084352+seed)
    a=r.standard_normal((24,24))
    for axis in range(2):
        a=sum(np.exp(-i*i/4.5)*np.roll(a,i,axis=axis) for i in range(-6,7))
    return list(map(int,a.ravel()>=0))


def read(spec,word,sign=1):
    row,col=divmod(word[0],24)
    out=[]
    classes=spec.get('field')
    track=[word[0]]
    for t,d in enumerate(word[1:],1):
        row=(row+(0,1,0,-1,0)[d])%24
        col=(col+(1,0,-1,0,0)[d])%24
        track.append(row*24+col)
        if classes is not None:
            j=t-1
            if spec['kind']=='run':
                while j>0 and word[j]==d:
                    j-=1
            else:
                j=max(0,j-1)
            bit=classes[track[j]]!=classes[track[t]]
        else:
            bit=d==spec.get('direction')
        out.append(sign*(1+bit))
    return out


def paths(seed):
    r=np.random.default_rng(83690251+seed)
    for i in range(128):
        word=[int(r.integers(576))]
        for j in range(24):
            word.append(word[-1] if i>=64 and j and r.random()<.75 else int(r.integers(4)))
        yield word


def trial(k,seed,style):
    source=dict(kind=k)
    if k in ('lag','run'):
        source['field']=field(seed)
    elif k=='key':
        source['direction']=seed%4
    sign=1 if seed%2 else -1
    x=[w.copy() for w in OPEN]
    y=[read(source,v,sign) for v in x]
    r=np.random.default_rng(87630914+seed)
    faces={}
    total=0.
    summary=dict(seed=seed,law=k,policy=style,results=faces)
    resets=0
    for n in range(2,33):
        if n in (16,32):
            t=time.process_time()
            program,work=solve(x,y)
            dt=time.process_time()-t
            assert all(read(program,w,sign)==v for w,v in zip(x,y)) and work['paid_wrong']==0
            hits=sum(sum(a==b for a,b in zip(read(program,w),read(source,w))) for w in paths(seed))
            f=None
            if 'field' in source and 'field' in program:
                e=sum(a!=b for a,b in zip(source['field'],program['field']))
                f=min(e,576-e)
            faces[n]=dict(cpu=dt,chosen=program['kind'],matched=hits,field_errors_up_to_flip=f,
                          visited=work['lag_visited'],components=work['lag_components'],
                          samples=work['samples'],resets=work['resets'],fallback=work['fallback'],
                          orientations=work['orientations'],reflections=work['reflections'])
        if n==32:
            break
        if style=='active':
            t=time.process_time()
            v,details=buy(x,y)
            total+=time.process_time()-t
            resets+=details['resets']
        elif style=='independent':
            v=[int(r.integers(576))]+list(map(int,r.integers(4,size=12)))
        else:
            v=[int(r.integers(576))]+[int(r.integers(4))]*12
        assert 0<=v[0]<576 and len(v)==13 and all(d in range(4) for d in v[1:])
        x.append(v);y.append(read(source,v,sign))
    summary.update(buyer_cpu=total,buyer_resets=resets,
                   receipt=hashlib.sha256(json.dumps([x,y],separators=(',',':')).encode()).hexdigest())
    return summary


class RivalChecks(unittest.TestCase):
    def test_switch(self):
        s=field(71)
        b=next(i for i,v in enumerate(s) if s[(i//24)*24+(i+1)%24]!=v)
        x=OPEN+[[b]+[0,2]*6]
        for k in ('lag','run'):
            y=[read(dict(kind=k,field=s),q) for q in x]
            self.assertEqual(y[-1][1],1 if k=='lag' else 2)

    def test_control(self):
        x=OPEN+[[0]+[1,2,3,0]*3]
        for spec in [dict(kind='flat')]+[dict(kind='key',direction=i) for i in range(4)]:
            y=[read(spec,w,-1) for w in x]
            self.assertEqual(spec,solve(x,y)[0])

    def test_replay(self):
        s=dict(kind='run',field=field(71))
        x=OPEN.copy()
        y=[read(s,v) for v in x]
        for j in range(6):
            q,d=buy(x,y)
            self.assertEqual((q,d),buy(x,[[-v for v in row] for row in y]))
            x.append(q);y.append(read(s,q))
        v,w=solve(x,y)
        self.assertEqual((v,w),solve(x,[[-z for z in row] for row in y]))
        self.assertEqual(y,[read(v,q) for q in x])
        with self.assertRaises(ValueError):
            buy(x+[OPEN[0]],y+[y[0]])


if __name__=='__main__':
    rows=[trial(k,j,'active') for j in (13,14,15,16) for k in ('lag','run')]
    rows+=[trial(k,13,m) for k in ('lag','run') for m in ('independent','straight')]
    rows+=[trial('flat',13,'active')]+[trial('key',j,'active') for j in range(4)]
    print(json.dumps(dict(cases=rows,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                     sort_keys=True,indent=1))
