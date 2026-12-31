"""Direct-first acquisition and an exact direct-then-fork agreement benchmark."""
import ctypes as ct
from functools import lru_cache
import math
import os
import time

from receiver.review import solver

FIELDS = ('direct_scored','direct_ties','direct_models','direct_agreement','fork_agreement',
          'fork_ties','mask_words','side_visits','fork_slices','fork_candidates','early_terms',
          'latch_terms','retry_entries','recheck_terms','tie_breaks')


class Posterior(solver.Posterior):
    """Prefer unused direct questions until 16 paid rows, then ordinary entropy."""

    def propose(self):
        if len(self.data)>=14:
            return super().propose()
        start = time.process_time_ns()
        if len(self.head)!=2:
            raise ValueError('missing openings')
        if self.route:
            word,stats = super().propose()
            stats['direct_only'] = True
            return word,stats
        stats,votes,_ = self._solve(1,1)
        mass = stats['prior_units']
        seen = {k for k,_ in self.data if k<256}
        options = [c for c in range(256) if c not in seen]
        code = min(options,key=lambda c:abs(mass-2*votes[c]))
        yes = votes[code]
        p = yes/mass
        entropy = -p*math.log2(p)-(1-p)*math.log2(1-p) if 0<p<1 else 0.
        stats.update(action=code,direct_only=True,ranked_queries=len(options),
                     one_units=mass-yes if self.sign else yes,entropy_bits=entropy,
                     cpu_ns=time.process_time_ns()-start)
        return solver.probe(code),stats


@lru_cache(1)
def library():
    lib = ct.CDLL(os.environ['RECEIVER_APPROVAL_LIB'])
    lib.receiver_approval.argtypes = [ct.c_int]+[ct.c_void_p]*4
    lib.receiver_approval.restype = ct.c_int
    return lib


def fit(x,y):
    """Maximize posterior direct agreement, then fork agreement, then use syntax order."""
    start = time.process_time_ns()
    if len(x)!=len(y) or not 2<=len(x)<=32:
        raise ValueError('expected 2 to 32 purchases')
    p = solver.Posterior()
    for word,bit in zip(x,y):
        p.append(word,bit)
    if p.route or not any(v for _,v in p.data):
        model = ['route' if p.route else 'linear',[],[]]
        stats = p.counts()
        stats.update(engineering=True,work=dict.fromkeys(FIELDS,0))
    else:
        flat = (ct.c_int*(2*len(p.data)))(*(t for pair in p.data for t in pair))
        bill = (ct.c_uint64*len(solver.FIELDS))()
        work = (ct.c_uint64*len(FIELDS))()
        result = (ct.c_int*25)()
        status = library().receiver_approval(len(p.data),flat,bill,work,result)
        if status:
            raise ValueError('direct agreement fit failed %d' % status)
        model = solver._model(result)
        stats = dict(zip(solver.FIELDS,bill))
        stats.update(by_mode=[stats.pop('latch'),stats.pop('recheck')],
                     sign=p.sign,paid=len(y),prior_units=stats['count'],linear=False,
                     route=False,complete=True,engineering=False,work=dict(zip(FIELDS,work)))
    stats['cpu_ns'] = time.process_time_ns()-start
    return model,stats
