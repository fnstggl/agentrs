"""Exact terminal-only inference by demand-driven assignment of local returns."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path

_WORK = ("visits observation_nodes forecast_nodes scans events trials trial_events "
         "tail_comparisons forced splits forecast_splits rejected tail_conflicts "
         "leaves forecast_terms peak_assigned").split()


@lru_cache(1)
def _native():
    path = os.environ.get("SPLICE_COLD_LIB") or Path(__file__).with_name("_cold.so").resolve()
    fn = ct.CDLL(str(path)).cold_count
    i, cost = ct.c_int, ct.c_longlong
    u8 = ct.POINTER(ct.c_uint8)
    ptr = ct.POINTER(cost)
    fn.argtypes = [i,i,i,i,i,u8,i,cost,ptr,u8,ptr]
    fn.restype = i
    return fn


def prepare():
    """Load the C++17 library in advance of timing."""
    _native()


def _uint(x,lo,hi,name):
    if type(x) is not int or not lo <= x <= hi:
        raise ValueError(f"invalid {name}")
    return x


def _sequence(x,lo,hi,name):
    if not isinstance(x,(list,tuple)) or not lo <= len(x) <= hi:
        raise ValueError(f"invalid {name}")
    return x


def _run(op, word, alphabet, memory):
    state = 0
    for token in word:
        state = op[(state*alphabet if memory else 0)+token]
    return state


def solve(states, alphabet, rows, queries, memory=True, limit=2_000_000):
    """Count uniformly weighted total transition tables and exact marginal forecasts.

    The node allowance covers both observation and forecast recursion. A partial
    search with at least one accepted leaf may return a checked witness. Counts
    and forecasts are withheld on exhaustion. Witness and forecast values use
    numeric state order. A complete impossible system gives all-zero histograms.
    """
    _uint(states,1,32,"states")
    _uint(alphabet,1,256,"alphabet")
    _uint(limit,0,100_000_000,"limit")
    if type(memory) is not bool:
        raise ValueError("invalid memory")
    cells = (states if memory else 1)*alphabet
    if cells > 256:
        raise ValueError("too many cells")
    _sequence(rows,0,1024,"rows")
    _sequence(queries,0,8192,"queries")

    def word(x):
        seq = tuple(_uint(token,0,alphabet-1,"symbol")
                    for token in _sequence(x,1,256,"word"))
        return seq if memory else seq[-1:]

    observed = set()
    for row in rows:
        w,y = _sequence(row,2,2,"measurement")
        observed.add((word(w),_uint(y,0,states-1,"reply")))
    observations = sorted(observed,key=lambda pair:(len(pair[0]), pair))
    known = dict(observations)
    tests = list(map(word,queries))
    fresh = list(dict.fromkeys(q for q in tests if q not in known))
    block = cells+1
    bins = block*(1+states*len(fresh))
    if bins > 8_388_608:
        raise ValueError("too many forecast coefficients")
    raw = bytearray()
    for w,y in observations+[(q,0) for q in fresh]:
        raw.append(len(w)-1)
        raw.extend(w)
        raw.append(y)
    data = (ct.c_uint8*len(raw)).from_buffer(raw)
    coeff = (ct.c_longlong*bins)()
    first = (ct.c_uint8*cells)()
    work = (ct.c_longlong*len(_WORK))()
    status = _native()(states,alphabet,int(memory),len(observations),len(fresh),
                       data,len(raw),limit,coeff,first,work)
    if status not in (0,1):
        raise ArithmeticError("native search failed")
    stats = dict(zip(_WORK,work,strict=True))
    stats.update(cells=cells, rows=len(rows), queries=len(queries),
                 reduced_rows=len(observations), independent_forecasts=len(fresh),
                 coefficient_bytes=8*bins, limit=limit, capped=not bool(status))
    witness = list(first) if stats["leaves"] else None
    if witness is not None:
        if max(witness) >= states or any(_run(witness,w,alphabet,memory)!=y for w,y in rows):
            raise ArithmeticError("invalid witness")
    count, forecasts = None, None
    if status:
        def expand(i):
            # Every coefficient counts disjoint leaves with a given number
            # of free cells. Each free choice contributes a factor of states.
            total = 0
            for v in reversed(coeff[i*block:(i+1)*block]):
                total = total*states+v
            return total
        count = expand(0)
        if not 0 <= count <= states**cells or bool(count) != bool(witness):
            raise ArithmeticError("invalid total")
        answer = {q:[count if x==y else 0 for x in range(states)] for q,y in known.items()}
        for i,q in enumerate(fresh):
            row = [expand(1+i*states+y) for y in range(states)]
            if sum(row)!=count:
                raise ArithmeticError("invalid forecast total")
            answer[q] = row
        forecasts = [answer[q].copy() for q in tests]
    return dict(complete=bool(status), count=count, witness=witness,
                forecasts=forecasts, stats=stats)
