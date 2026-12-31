"""Pooled exhaustive graph and calibration likelihoods. Compile pool.cpp before use."""
import ctypes as C
from functools import lru_cache
import math
import operator

LIBRARY = 'work/.cache/gauge/pool.so'
GAINS = (-4, -2, 2, 4)
SECTORS = (('memoryless', 0), ('current', 3), ('current', 4), ('flux', 3), ('flux', 4))
FAMILIES = ('Rewire', 'Filter', 'Filter', 'Flux', 'Flux')
N = 4**8


class _Bin(C.Structure):
    _fields_ = [('gains', (C.c_double*4)*8), ('calibration', C.c_double*6),
                *((k, C.c_double) for k in ('keep', 'invert', 'mass', 'sumsq', 'weighted_log',
                                            'top_mass', 'family_mass', 'family_total')),
                ('top_id', C.c_int32), ('family_id', C.c_int32)]


@lru_cache(None)
def _scan(path):
    fn = C.CDLL(str(path)).gauge_pool
    fn.argtypes = [C.c_int, C.POINTER(C.c_uint8), C.POINTER(C.c_uint8), C.POINTER(_Bin), C.c_int]
    fn.restype = C.c_int
    return fn


def _flat(rows, upper):
    values = []
    for row in rows:
        if len(row) != 8:
            raise ValueError('expected eight entries per purchase')
        for k in row:
            if isinstance(k, bool) or not 0 <= operator.index(k) <= upper:
                raise ValueError('invalid observation')
            values.append(operator.index(k))
    return (C.c_uint8 * max(len(values), 1))(*values)


def _spec(i, gains):
    mode, r = SECTORS[i]
    return dict(mode=mode, r=r, gains=list(gains))


def _point(i, code):
    return _spec(i, (GAINS[(code >> (14-2*j)) & 3] for j in range(8)))


def _round(x):
    return (1 if x >= 0 else -1) * min(4, math.floor(abs(x)+.5))


def _stats(i, row, total):
    probabilities = [[p / row.mass for p in z] for z in row.gains]
    mean = [math.fsum(k*p for k, p in zip(GAINS, t)) for t in probabilities]
    return dict(mode=SECTORS[i][0], r=SECTORS[i][1], probability=row.mass/total,
                mean=mean, rounded=list(map(_round, mean)),
                modal=[GAINS[max(range(4), key=t.__getitem__)] for t in probabilities],
                gain_probability=probabilities, calibration=[v/row.mass for v in row.calibration],
                best=_point(i, row.top_id), best_given_sector=row.top_mass/row.mass)


def solve(x, y):
    """Return JSON data from up to 32 whole words. No device information is accepted."""
    n = len(x)
    if n != len(y) or not 0 <= n <= 32:
        raise ValueError('expected equal numbers of orders and replies, at most 32')
    a, b = _flat(x, 35), _flat(y, 1)
    rows = (_Bin * 5)()
    err = _scan(LIBRARY)(n, a, b, rows, C.sizeof(_Bin))
    if err:
        raise ValueError(f'pool scan failed ({err})')
    total = math.fsum(row.mass for row in rows)
    by_mode = {name:math.fsum(v.mass for (m, _), v in zip(SECTORS, rows) if name==m)/total
               for name in ('memoryless','current','flux')}
    family = dict(Keep=rows[0].keep/total, Invert=rows[0].invert/total)
    joint = [(rows[0].keep,'Keep',0,N-1), (rows[0].invert,'Invert',0,N-1)]
    for i, (name,row) in enumerate(zip(FAMILIES, rows)):
        family[name] = family.get(name, 0.) + row.family_total/total
        joint.append((row.family_mass,name,i,row.family_id))
    j_mass,j_name,j_id,j_code = max(joint, key=lambda z:z[0])
    cond = [_stats(i, row, total) for i,row in enumerate(rows)]
    graph = max(range(5), key=lambda i: rows[i].top_mass)
    index = max(range(5), key=lambda i: rows[i].mass)
    # Longest array contains connector-conditional summaries, never a trial or goal table.
    return dict(best=cond[graph]['best'], memoryless=cond[0]['best'],
                marginal=_spec(index, cond[index]['rounded']),
                modal=_spec(index, cond[index]['modal']),
                map_probability=rows[graph].top_mass/total, sector=index,
                joint=dict(family=j_name, spec=_point(j_id,j_code), probability=j_mass/total),
                mass=by_mode, family_mass=family, conditional=cond,
                calibration=[math.fsum(r.calibration[c] for r in rows)/total for c in range(6)],
                log_evidence=math.log(total/(5*N*2*6))-8*n*math.log(2.),
                entropy_nats=math.log(total)-math.fsum(r.weighted_log for r in rows)/total,
                effective_graphs=total**2/math.fsum(r.sumsq for r in rows),
                work=dict(words=n, states=65, gains=N, graphs=N*5, family_points=N*5+2,
                          calibration_products=N*5*6, latent_ticks=N*5*n*8,
                          factor_products=N*5*n*8*6, transition_entries=5*4*4*65,
                          calibration_entries=5*2*65*6, truncated=False))
