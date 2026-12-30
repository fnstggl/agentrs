"""Conventional exact-consistency inverse. No simulator, data or evaluator imports."""
from ctypes import CDLL, c_int, c_int64, c_void_p
from functools import lru_cache
from pathlib import Path
from itertools import product
from collections import Counter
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
    dll.analyze.argtypes = [c_int]+[c_void_p]*8
    dll.analyze.restype = c_int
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
    check(all((not p or len(p)==8) and all(
              all(isinstance(v,(int,np.integer)) and not isinstance(v,bool) for v in (c,m,op))
              and 1<=c<=4 and 0<=m<=3 and 0<=op<=3
              for c,m,op in p) for p in programs),'program shape')
    return np.array([[(c-1)*16+m*4+op for c,m,op in p] if p else [255]*8
                     for p in programs],np.uint8)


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


@lru_cache(None)
def _alphabet():
    # A side's first ten raw values determine h10. Its two final samples
    # select the previous update and current input. The final h is h11.
    update = lambda h,x: round((h+2*x)/2)
    values = range(-2,3)
    initial = {}
    for x in product(values,repeat=4):
        h = 0
        for v in x:
            h = update(h,v)
        initial.setdefault(h,x)
    check(set(initial)==set(range(-4,5)),'smoother reach')
    frequency = Counter({0:1})
    for _ in range(10):
        later = Counter()
        for h,n in frequency.items():
            for v in values:
                later[update(h,v)] += n
        frequency = later
    profile,weights,paths = [],[],[]
    for x,r in product(values,repeat=2):
        for h in range(r-2,r+3):
            profile.append([2*x,2*(x-r),2*r,h])
            weights.append(sum(w for u,w in frequency.items() if update(u,r)==h))
            paths.append((*initial[2*(h-r)],r,x))
    check(sum(weights)==5**12 and min(weights)>0,'profile masses')
    return np.array(profile,np.int8),np.array(weights,np.int32),paths


def _witness(ids):
    paths = _alphabet()[2]
    columns = [[0]*5+[int(ids[0])-2]]+[paths[j] for j in ids[1:]]
    return [list(v) for v in zip(*columns)]


def _diagram(programs):
    n = len(programs)
    info = dict(diagram_work=0,diagram_nodes=0,diagram_pairs=0,diagram_attempts=0,diagram_capped=0)
    if n>512:
        info['diagram_capped'] = 1
        return None,info
    code = _encoded(programs)
    if n==1:
        info.update(classes=1,terminal_loss=0,terminal_total=5**49,selection=0,
                    exact_medoid=1,probes=0)
        return [],info
    side,mass,_ = _alphabet()
    def domain(c):
        modes = sorted({m for p in programs for j,m,o in p if j==c})
        return len(set(map(tuple,side[:,modes])))
    first = tuple(sorted(range(1,5),key=domain))
    last = tuple(sorted(first,key=lambda c:-sum(i for p in programs
                 for i,(j,_,_) in enumerate(p) if j==c)))
    groups = np.zeros(n,np.int32)
    distance = np.zeros((n,n,2),np.uint64)
    proof = np.zeros((n,n,5),np.uint8)
    swapped = first[:2]+first[2:][::-1]
    for permutation in tuple(dict.fromkeys((first,swapped,last,first[::-1])))[:3]:
        order = np.array([0,*permutation],np.int32)
        stats = np.zeros(3,np.int64)
        status = _library().analyze(n,*(z.ctypes.data for z in
            (code,side,mass,order,groups,distance,proof,stats)))
        check(status<=1,'decision diagram')
        info['diagram_attempts'] += 1
        for key,value in zip(('diagram_work','diagram_nodes','diagram_pairs'),stats):
            info[key] += int(value)
        if status==0:
            break
    else:
        info['diagram_capped'] = 1
        return None,info
    losses = [0]*n
    tests = {}
    for i in range(n):
        for j in range(i):
            if groups[i]!=groups[j]:
                low,high = distance[i,j]
                misses = int(low)+(int(high)<<64)
                check(0<misses<=5**49,'terminal mass')
                losses[i] += misses
                losses[j] += misses
                bits = proof[i,j]
                tests.setdefault(bytes(bits),bits)
    best = losses.index(min(losses))
    info.update(classes=len(set(groups)),terminal_loss=losses[best],terminal_total=n*5**49,
                selection=best,exact_medoid=1,probes=len(tests))
    return [_witness(v) for v in tests.values()],info


def _approximate(programs,info):
    # Only reached if the exact diagram exceeds its fixed size or work bound.
    count = min(2048,max(1,2_000_000//len(programs)))
    sides,weights,_ = _alphabet()
    rng = np.random.default_rng(9329133)
    ref = rng.integers(-2,3,size=count,dtype=np.int16)*4
    sampled = np.searchsorted(np.cumsum(weights),rng.integers(0,5**12,size=(4,count)),
                               side='right')
    x = sides[sampled].transpose((0,2,1)).reshape(16,count)
    values = np.tile(ref,(len(programs),1))
    for column in _encoded(programs).T:
        active = np.flatnonzero(column!=255)
        op = column[active]
        u = x[op//4]*np.where(op[:,None]%2,-1,1)
        before = values[active]
        values[active] = np.clip(np.where((op[:,None]%4)<2,before+u,
                                         np.rint(before*(8+u)/8)),-12,12)
    index = values+12+25*np.arange(count)
    counts = np.bincount(index.ravel())
    score = counts[index].sum(1)
    info.update(selection=int(score.argmax()),exact_medoid=0,design=count,
                design_stages=len(programs)*count*8)


def separators(programs):
    """Return one or more length-six witnesses when the terminal laws differ.

    The second return value records the finite-alphabet analysis and medoid.
    An empty list with diagram_capped=1 gives no equivalence certificate.
    """
    check(len(programs)>0,'no candidate')
    examples,info = _diagram(programs)
    if examples is None:
        _approximate(programs,info)
        examples = []
    return examples,info


def acquire(programs,menu):
    """Choose the first menu item maximizing ordered full-response disagreement."""
    check(len(menu)>0 and len(programs)>0,'empty acquisition')
    scores = []
    n = len(programs)
    for tape in menu:
        vote = Counter(tuple(predict(p,tape)) for p in programs)
        scores.append(n*n-sum(x*x for x in vote.values()))
    return scores.index(max(scores)),dict(scores=scores,
        forecast_frames=sum(map(len,menu))*n)


def solve(rows):
    programs,stats = enumerate_programs(rows)
    if not programs or stats['control']:
        stats.update(selection=0 if programs else -1,control_priority=int(bool(programs)),
                     full_medoid=0,exact_medoid=0)
        return [],stats
    _,analysis = separators(programs)
    stats.update(analysis,control_priority=0,
                 full_medoid=int(analysis['exact_medoid'] and stats['complete']))
    return programs[analysis['selection']],stats
