"""Conventional first-lag inverse for noise-free aggregate calibration."""
from ctypes import CDLL, POINTER, c_int, c_int64, c_char_p
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
from subprocess import run
from tempfile import TemporaryDirectory


def require(ok):
    if not ok:
        raise ValueError('invalid thermal observation or limit')


@lru_cache(maxsize=1)
def prepare():
    """Compile the integer join once. The run itself is in process."""
    src = Path(__file__).resolve().with_suffix('.cpp')
    cache = src.parent/'.cache'
    cache.mkdir(exist_ok=True)
    library = cache/('thermal-'+sha256(src.read_bytes()).hexdigest()+'.so')
    if not library.exists():
        with TemporaryDirectory(dir=cache) as work:
            tmp = Path(work)/'plugin.so'
            run(['g++','-O3','-std=c++17','-fPIC','-shared',str(src),'-o',str(tmp)],
                check=True,env=dict(os.environ,TMPDIR=work))
            os.replace(tmp,library)
    function = CDLL(str(library)).thermal
    function.argtypes = [c_int,POINTER(c_int),POINTER(c_int),POINTER(c_int),
                         c_int64,c_int,POINTER(c_int)]
    function.restype = c_char_p
    return function


def initial():
    return [[i,i,0] for i in range(8)]


def recover(rows,weights,limit=2_000_000,capacity=4096):
    """Return exact changed candidates and stats, or stop at the compatible old graph."""
    seq = (list,tuple)
    require(type(rows) in seq and 1<=len(rows)<=32 and type(weights) in seq
            and all(type(v) is int for v in weights) and sorted(weights)==[1,1,2,2,3,3,4,4])
    require(type(limit) is int and 0<=limit<2**63 and type(capacity) is int and 1<=capacity<=65536)
    x,y = [],[]
    for row in rows:
        require(type(row) in seq and len(row)==2)
        tape,obs = row
        require(type(tape) in seq and len(tape)==8 and type(obs) in seq and len(obs)==9)
        require(all(type(t) is int for t in obs) and obs[0]==rows[0][1][0]
                and all(abs(t-obs[0])<=1000 for t in obs))
        for v in tape:
            require(type(v) in seq and len(v)==8 and all(type(u) is int and -1<=u<=1 for u in v))
            x.extend(v)
        y.extend(t-obs[0] for t in obs[1:])
    def array(data):
        return (c_int*len(data))(*data)
    answer = (c_int*(capacity*24))()
    raw = prepare()(len(rows),array(weights),array(x),array(y),limit,capacity,answer)
    if raw is None:
        raise RuntimeError('thermal inverse failed')
    log = json.loads(raw)
    log.update(limit=limit,capacity=capacity)
    bank = [[answer[i:i+3] for i in range(base,base+24,3)]
            for base in range(0,24*log['solutions'],24)]
    if log['old_match']:
        bank = [initial()]
    bank.sort()
    support = json.dumps(bank,separators=(',',':')).encode()
    log.update(count=len(bank),support=sha256(support).hexdigest())
    return bank,log


def medoid(bank,weights,design=64):
    """Choose one allowed graph by agreement on public, fresh terminal commands."""
    import numpy as np
    w = np.array(weights)
    p,q,d = np.asarray(bank).transpose(2,0,1)
    j = np.arange(len(bank))[:,None]
    mass = np.where(d.any(1),1,56)
    scores = np.zeros(len(bank),np.int64)
    rng = Random(6193479)
    for _ in range(design):
        t = s = np.zeros((len(bank),8),int)
        for _ in range(16):
            u = np.array([rng.randrange(-1,2) for _ in range(8)])
            v = 3*t+2*np.where(d,s[j,p],t[j,p])+t[j,q]
            t,s = np.rint(v/8).astype(int)+2*u,t
        values = t@w+160
        scores += np.bincount(values,weights=mass)[values].astype(np.int64)
    return int(scores.argmax())


def solve(rows,weights,limit=2_000_000,capacity=4096):
    bank,log = recover(rows,weights,limit,capacity)
    index = medoid(bank,weights) if len(bank)>1 else 0
    log.update(selected=index if bank else None,design_steps=64*16*len(bank) if len(bank)>1 else 0)
    return (bank or [initial()])[index],log
