"""Exact combinatorial support counts and a sampled posterior medoid."""
from ctypes import CDLL, POINTER, c_int, c_char_p, c_uint64
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
from random import Random
from subprocess import run
from tempfile import TemporaryDirectory

PAIRS = list(combinations(range(8),2))


def require(ok):
    if not ok:
        raise ValueError('invalid comparison or search parameter')


@lru_cache(maxsize=1)
def prepare():
    src = Path(__file__).resolve().with_suffix('.cpp')
    cache = src.parent/'.cache'
    cache.mkdir(exist_ok=True)
    library = cache/('duo-'+sha256(src.read_bytes()).hexdigest()+'.so')
    if not library.exists():
        with TemporaryDirectory(dir=cache) as work:
            tmp = Path(work)/'plugin.so'
            run(['g++','-O3','-march=native','-std=c++17','-fPIC','-shared',str(src),'-o',str(tmp)],
                check=True,env=dict(os.environ,TMPDIR=work))
            os.replace(tmp,library)
    function = CDLL(str(library)).duo_inverse
    function.argtypes = [c_int,POINTER(c_int),c_int,c_int,c_uint64,POINTER(c_int)]
    function.restype = c_char_p
    return function


def decode(k):
    i,j = PAIRS[k//6]
    v = k%6
    if v>=4:
        i,j = j,i
    return [i,j,int(v>=2),2*(v%2)-1]


def checked(rows):
    seq = (tuple,list)
    require(type(rows) in seq and 1<=len(rows)<=32)
    packed = []
    old = True
    for index,row in enumerate(rows):
        require(type(row) in seq and len(row)==3)
        a,b,y = row
        for plan in (a,b):
            require(type(plan) in seq and len(plan)==5
                    and all(type(t) is int and 0<=t<256 for t in plan))
        require(type(y) is int and y in (0,1))
        if index==0:
            require(list(a)==list(b))
            flip = 1-y
        bit = y^flip
        old &= bit==int(sum(map(int.bit_count,a))>=sum(map(int.bit_count,b)))
        packed.extend([*a,*b,bit])
    return packed,flip,old


def search(data,sample,design,seed):
    raw = (c_int*(12*sample))()
    result = prepare()(len(data)//11,(c_int*len(data))(*data),sample,design,seed,raw)
    if not result:
        raise RuntimeError('native combination search failed')
    return raw,json.loads(result)


def bank(rows,size=512,sample=4096,design=512,shortcut=True):
    """Recommended graph first. An empty graph denotes the original score."""
    require(type(size) is int and 1<=size<=32768 and type(sample) is int and 1<=sample<=16384
            and type(design) is int and 1<=design<=8192 and type(shortcut) is bool)
    data,flip,old = checked(rows)
    stats = dict(flip=flip,old=int(old),shortcut=0,rows=len(rows),sample=sample,design=design)
    if flip or (shortcut and old):
        models = [[]] if old else []
        stats.update(shortcut=1,direct=0 if flip else None,delayed=0 if flip else None)
    else:
        raw,result = search(data,sample,design,72264591)
        stats.update(result)
        a,b = stats['sample_direct'],stats['sample_delayed']
        kept = min(a+b,size)
        models = []
        if kept:
            pick = stats['recommended']
            # Reserve the chosen graph. Allocate remaining places by posterior
            # family mass subject to available distinct candidates.
            direct = stats['direct']*160
            delayed = stats['delayed']
            take = round(kept*direct/(direct+delayed))
            take = min(kept-int(pick>=a),a,max(take,kept-b,int(pick<a)))
            rng = Random(7945104)
            extra = rng.sample([i for i in range(a) if i!=pick],take-int(pick<a))
            extra += rng.sample([i for i in range(a,a+b) if i!=pick],kept-take-int(pick>=a))
            rng.shuffle(extra)
            models = [[decode(k) for k in raw[6*i:6*i+6]] for i in [pick,*extra]]
            stats.update(kept_direct=take,kept_delayed=kept-take)
    stats.update(count=len(models),digest=sha256(json.dumps(models,separators=(',',':')).encode()).hexdigest())
    return models,stats


def solve(rows,**options):
    models,stats = bank(rows,**options)
    return (models or [[]])[0],stats


def draw(rows,size=4096,seed=70265,shortcut=False):
    """Equal-weight posterior draws with replacement, conditional on a change."""
    require(type(size) is int and 1<=size<=16384 and type(shortcut) is bool
            and type(seed) is int and 0<=seed<2**64)
    data,flip,old = checked(rows)
    stats = dict(flip=flip,old=int(old),shortcut=0,rows=len(rows),seed=seed,size=size)
    if flip or (shortcut and old):
        models = [[] for _ in range(size)] if old else []
        stats.update(shortcut=1,direct=0 if flip else None,delayed=0 if flip else None)
    else:
        raw,result = search(data,size,0,seed)
        for key in ('agreement','vote_agreement','recommended','ties'):
            result.pop(key)
        stats.update(result)
        a,b = stats['sample_direct'],stats['sample_delayed']
        # The native routine sorts the sampled ranks to share bitset
        # reconstruction. Restore a random order before mixing families.
        pools = [list(range(a)),list(range(a,a+b))]
        rng = Random(f'duo posterior/{seed}')
        for pool in pools:
            rng.shuffle(pool)
        direct = stats['direct']*160
        mass = direct+stats['delayed']
        models = []
        if mass:
            for _ in range(size):
                i = pools[int(rng.randrange(mass)>=direct)].pop()
                models.append([decode(k) for k in raw[6*i:6*i+6]])
        stats.update(kept_direct=a-len(pools[0]),kept_delayed=b-len(pools[1]))
    stats.update(count=len(models),digest=sha256(json.dumps(models,separators=(',',':')).encode()).hexdigest())
    return models,stats
