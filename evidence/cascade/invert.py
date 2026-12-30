"""Conventional exact-consistency inverse. No simulator, data or evaluator imports."""
from ctypes import CDLL, c_int, c_int64, c_void_p
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import subprocess
import numpy as np


MAX_TESTS = 60_000_000
MAX_PATHS = 32768
COUNTERS = ('extensions','interval_checks','pruned','solutions','stop','transition_images',
            'reach_images','reach_rows','impossible_classes','nodes','reserved','partial')


def check(ok,why):
    if not ok:
        raise ValueError(why)


@lru_cache(None)
def _library():
    # Load only the adjacent reviewed source. No input string enters the command.
    source = Path(__file__).resolve().with_name('backward.cpp')
    with TemporaryDirectory(prefix='sensor-inverse-') as tmp:
        lib = Path(tmp)/'inverse.so'
        subprocess.run(['c++','-std=c++17','-O3','-shared','-fPIC',str(source),'-o',str(lib)],
                       check=True,env=dict(os.environ,TMPDIR=tmp))
        dll = CDLL(str(lib))
    dll.recover.argtypes = [c_int,c_void_p,c_void_p,c_int,c_void_p,c_int64]
    dll.recover.restype = c_int
    return dll


def _data(rows):
    check(1<=len(rows)<=32,'tape count')
    out = []
    for x,y in rows:
        check(len(x)==6 and len(y)==7 and all(type(t) is int for t in y),'tape framing')
        prior = [0]*4
        smooth = [0]*4
        for frame,v in zip(x,y[1:],strict=True):
            check(len(frame)==5 and all(type(a) is int and -2<=a<=2 for a in frame),'input range')
            check(-12<=v-y[0]<=12,'output range')
            sample = [12+4*frame[0],12+v-y[0]]
            for i,a in enumerate(frame[1:]):
                now = 2*a
                sample.extend([now,now-prior[i],prior[i],smooth[i]])
                smooth[i] = round((smooth[i]+now)/2)
                prior[i] = now
            out.append(sample)
    return np.asarray(out,np.int8)


def predict(program,tape):
    """Return baseline-subtracted readings without the initial camera measurement."""
    p = s = [0]*5
    output = []
    for row in tape:
        z = [v*2 for v in row]
        result = 4*row[0]
        for c,m,op in program:
            u = (z[c],z[c]-p[c],p[c],s[c])[m]
            if op%2:
                u = -u
            result = result+u if op<2 else round(result*(8+u)/8)
            result = min(12,max(-12,result))
        s = [round((a+b)/2) for a,b in zip(s,z)]
        p = z
        output.append(result)
    return output


def _encoded(programs):
    return np.array([[(c-1)*16+m*4+op for c,m,op in p] for p in programs],np.uint8)


def _program(tokens):
    return [[int(v)//16+1,(int(v)//4)%4,int(v)%4] for v in tokens]


def enumerate_programs(rows,limit=MAX_TESTS,capacity=MAX_PATHS):
    """Enumerate consistent structural programs. Include [] for a fitted control."""
    check(type(limit) is int and 1<=limit<2**62,'limit')
    check(type(capacity) is int and 1<=capacity<=1_000_000,'storage')
    data = _data(rows)
    info = np.zeros(len(COUNTERS),np.int64)
    output = np.empty((capacity,8),np.uint8)
    status = _library().recover(len(data),data.ctypes.data,output.ctypes.data,
                                capacity,info.ctypes.data,limit)
    check(status==0,'kernel input')
    stats = dict(zip(COUNTERS,map(int,info)))
    control = bool(np.array_equal(data[:,0],data[:,1]))
    programs = ([[]] if control else [])+[_program(q) for q in output[:stats['solutions']]]
    stats.update(control=int(control),complete=int(not stats['stop']),capped=int(bool(stats['stop'])),
                 survivors=len(programs),empty=int(not programs),limit=limit,capacity=capacity,
                 work=stats['extensions']+stats['interval_checks'])
    return programs,stats
