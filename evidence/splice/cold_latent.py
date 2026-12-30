"""Exact conventional search over labelled transition tables and binary decoders."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path

_FIELDS = ("visits observation_nodes forecast_nodes scans events trials trial_events "
           "forced splits forecast_splits rejected conflicts leaves forecast_terms "
           "peak_assigned peak_states symmetry_skipped constant_leaves suffixes "
           "projection_batches projected_words shared_extensions universal_forecasts").split()


@lru_cache(1)
def _native():
    path = (os.environ.get("SPLICE_COLD_LATENT_LIB")
            or Path(__file__).with_name("_cold_latent.so").resolve())
    fn = ct.CDLL(str(path)).latent_count_batch
    i, cost = ct.c_int, ct.c_longlong
    byte, totals = ct.POINTER(ct.c_uint8), ct.POINTER(cost)
    fn.argtypes = [i,i,i,i,byte,i,cost,totals,byte,totals]
    fn.restype = i
    return fn


def prepare():
    """Preload the local C++17 library."""
    _native()


def _number(x,lo,hi):
    if type(x) is not int or not lo <= x <= hi:
        raise ValueError(f"expected integer in {lo}..{hi}")
    return x


def _list(x,lo,hi):
    if not isinstance(x,(list,tuple)) or not lo <= len(x) <= hi:
        raise ValueError(f"expected sequence of length {lo}..{hi}")
    return x


def _bit(witness, k, word):
    table, decoder = witness
    state = 0
    for symbol in word:
        state = table[state*k+symbol]
    return decoder[state]


def solve(states, alphabet, rows, queries, limit=2_000_000):
    """Return exact labelled pair counts, a feasible pair and marginal bit counts.

    Limit bounds total observation and forecast search visits. At exhaustion
    no count or forecast is returned. A witness may survive if a feasible
    branch was reached. Conditional independence between queries is not assumed.
    """
    n = _number(states,2,6)
    k = _number(alphabet,1,256//n)
    _number(limit,0,100_000_000)
    _list(rows,0,1024)
    _list(queries,0,8192)
    cells = n*k

    def word(w):
        return tuple(_number(x,0,k-1) for x in _list(w,1,32))

    observed = set()
    for pair in rows:
        w,y = _list(pair,2,2)
        observed.add((word(w),_number(y,0,1)))
    labels = sorted(observed,key=lambda p:(len(p[0]),p))
    known = dict(labels)
    tests = list(map(word,queries))
    unseen = list(dict.fromkeys(w for w in tests if w not in known))
    raw = bytearray()
    for w,y in labels+[(q,0) for q in unseen]:
        raw.append(len(w))
        raw.extend(w)
        raw.append(y)
    data = (ct.c_uint8*len(raw)).from_buffer(raw)
    block = cells+1
    entries = block*(1+2*len(unseen))
    counts = (ct.c_longlong*entries)()
    answer = (ct.c_uint8*(cells+n))()
    costs = (ct.c_longlong*len(_FIELDS))()
    status = _native()(n,k,len(labels),len(unseen),data,len(raw),limit,counts,answer,costs)
    if status not in (0,1):
        raise ArithmeticError("invalid native result")
    stats = dict(zip(_FIELDS,costs,strict=True))
    stats.update(cells=cells,states=n,rows=len(rows),queries=len(queries),
                 reduced_rows=len(labels),independent_forecasts=len(unseen),
                 coefficient_bytes=entries*8,limit=limit,capped=not bool(status))
    witness = None
    if stats["leaves"]:
        witness = [answer[:cells],answer[cells:]]
        if (max(witness[0])>=n or max(witness[1])>1 or
                any(_bit(witness,k,w) != y for w,y in rows)):
            raise ArithmeticError("inconsistent witness")
    count,forecasts = None,None
    if status:
        def expand(i):
            total = 0
            for coeff in reversed(counts[i*block:(i+1)*block]):
                total = n*total+coeff
            return total

        count = expand(0)
        if not 0 <= count <= (1<<n)*n**cells or bool(count) != bool(witness):
            raise ArithmeticError("invalid labelled count")
        pred = {w:([count,0] if y==0 else [0,count]) for w,y in known.items()}
        for i,w in enumerate(unseen):
            pred[w] = [expand(2*i+1),expand(2*i+2)]
            if sum(pred[w]) != count:
                raise ArithmeticError("invalid marginal forecast")
        forecasts = [pred[q].copy() for q in tests]
    return dict(complete=bool(status),count=count,forecasts=forecasts,
                witness=witness,stats=stats)
