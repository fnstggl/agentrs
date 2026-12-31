"""Sequential single-preset acquisition and reconstruction."""
import ctypes as ct
import hashlib
import json
import math
import os
import numpy as np

OPEN=[[31]*6,[31]*5+[1023]]
COUNTERS=['static_profiles','local_contexts','local_ticks','survey_scores','trimmed_rows',
          'joined_rows','stored_rows','joined_ticks','evidence_scores','sample_scores',
          'draw_ticks','candidates']
METRICS=['static_sse','fade_gain','fade_offset','fade_log','trail_gain','trail_offset',
         'trail_log','trail_weight','best_context','medoid','refined','output_sse']


def _lib():
    lib=ct.CDLL(os.getenv("AFTERGLOW_RIVAL_LIB","work/.cache/afterglow/rival.so"))
    lib.solve.argtypes=[ct.c_int]+[ct.c_void_p]*6
    lib.solve.restype=None
    return lib


def _check(x,y):
    if len(x)!=len(y) or x[:2]!=OPEN or not 2<=len(x)<=32:
        raise ValueError('prefix')
    for a,b in zip(x,y):
        if len(a)!=6 or any(type(t)is not int or t<0 or t>=8192 for t in a):
            raise ValueError('word')
        if len(b)!=6 or any(not math.isfinite(t) or abs(t)>1e8 for t in b):
            raise ValueError('response')
    return all(len(set(t//1024 for t in w))==1 for w in x)


def _spec(a):
    mode=int(a[0])
    if mode==0:
        return [0,[],[]]
    if mode==1:
        return [1,[a[1:6].tolist()],[]]
    return [mode,a[1:81].reshape((8,10)).tolist(),a[81:].tolist()if mode==3 else []]


def solve(x,y):
    if len(x)not in (16,32):
        raise ValueError('deadline')
    if not _check(x,y):
        return None,dict(fallback='orders mixing presets')
    if len(set(q[0]//1024 for q in x[2:]))!=8:
        return None,dict(fallback='missing preset')
    out=np.zeros(172,'i4')
    counts=np.zeros(len(COUNTERS),'u8')
    values=np.zeros(len(METRICS),'f8')
    lengths=np.zeros(8,'i4')
    inp=np.array(x,'i4')
    obs=np.array(y,'f8')
    _lib().solve(len(x),inp.ctypes.data,obs.ctypes.data,out.ctypes.data,
                 counts.ctypes.data,values.ctypes.data,lengths.ctypes.data)
    work=dict(zip(COUNTERS,counts.tolist()))
    info=dict(zip(METRICS,values.tolist()))
    if out[0] in (0,1):
        return _spec(out[:86]),dict(work,static_sse=info['static_sse'],peak=_spec(out[:86]))
    return _spec(out[:86]),dict(work,**info,widths=lengths.tolist(),peak=_spec(out[86:]))


def _hash(x):
    return hashlib.sha256(json.dumps(x,separators=(',',':'),sort_keys=True).encode()).hexdigest()


def buyer(ask):
    lib=_lib()
    void=ct.c_void_p
    lib.begin_order.argtypes=[void]
    lib.begin_order.restype=void
    lib.finish_order.argtypes=[void]
    lib.finish_order.restype=None
    lib.advance.argtypes=[void,ct.c_int]+5*[void]
    lib.advance.restype=None
    counts=np.zeros(8,'u8')
    state=lib.begin_order(counts.ctypes.data)
    x,y,events=[],[],[]
    try:
        for n in range(32):
            detail={}
            if n<2:
                w=OPEN[n].copy()
                pred=[0.]*6
                if n:pred=[sum(y[0])/6]*6
                rule='opening'
            else:
                words=np.array(x,'i4')
                answers=np.array(y,'f8')
                choice=np.zeros(6,'i4')
                estimates=np.zeros(6,'f8')
                scores=np.zeros(9,'f8')
                lib.advance(state,n,words.ctypes.data,answers.ctypes.data,choice.ctypes.data,
                            estimates.ctypes.data,scores.ctypes.data)
                w,pred=choice.tolist(),estimates.tolist()
                rule='static' if scores[0] else 'separate'
                if not scores[0]:
                    detail=dict(trail=float(scores[1]),dispersion=float(scores[2]),gain=scores[3:].tolist())
            events.append(dict(n=n,rule=rule,forecast=pred,before=_hash([x,y,w]),
                               counts=counts.tolist(),**detail))
            ans=ask(w[:])
            if len(ans)!=6 or any(not math.isfinite(t)or abs(t)>1e8 for t in ans):
                raise ValueError('reply')
            x.append(w)
            y.append(ans)
    finally:
        lib.finish_order(state)
    work=dict(zip(['static_profiles','local_contexts','local_ticks','survey_scores',
                  'command_candidates','pair_scores','predictions','static_ticks'],counts.tolist()))
    return dict(x=x,y=y,events=events,work=work)
