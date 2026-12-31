"""Independent relaxation and complete-recovery certificates when only one matrix survives."""
from itertools import product
import sys
if __package__:
    from . import row_alias as rows
else:
    import row_alias as rows

W = rows.W


def clauses(mode, x, y):
    conditions = {}
    for word, values in zip(x, y):
        a = b = p = q = 0
        for c,z in zip(word,values):
            terms = [(b,c),(a,b),(c,b)]
            unknown = tuple(sorted({t for t in terms if min(t) > 0}))
            viable = []
            for bits in product((0,1),repeat=len(unknown)):
                lookup = dict(zip(unknown,bits))
                pair, left, right = [lookup.get(t,0) for t in terms]
                options = [4]
                if pair:
                    options.append(5-q)
                if left and right:
                    options.append(8-p-q)
                if z == (min(options) if mode == 'optimal' else options[-1]):
                    viable.append(bits)
            if not viable:
                return None
            domain = conditions.setdefault(unknown,set(viable))
            domain.intersection_update(viable)
            if not domain:
                return None
            a,b,p,q = b,c,q,z
    return list(conditions.items())


def propagate(c, bits):
    while True:
        old = len(bits)
        for keys, options in c:
            good = [v for v in options if all(k not in bits or bits[k]==z for k,z in zip(keys,v))]
            if not good:
                return False
            for i,k in enumerate(keys):
                if all(v[i]==good[0][i] for v in good):
                    bits[k] = good[0][i]
        for i in W:
            ys = [bits[i,j] for j in W if (i,j) in bits]
            for mark in (0,1):
                if ys.count(mark)>12:
                    return False
                if ys.count(mark)==12:
                    for j in W:
                        bits.setdefault((i,j),1-mark)
        if old == len(bits):
            return True


def solve(words, answers):
    """Use only the two supplied sequences. Unresolved branches need not be feasible."""
    assert answers[0][0] in (4,-4)
    sign = answers[0][0]//4
    z = [[sign*v for v in q] for q in answers]
    valid = []
    counts = {}
    for mode in ('optimal', 'suffix'):
        c = clauses(mode, words, z)
        bits = {}
        if c is None or not propagate(c,bits):
            counts[mode] = None
            continue
        counts[mode] = len(bits)
        if len(bits) == 576:
            m = {i:{j for j in W if bits[i,j]} for i in W}
            assert all(len(r) == 12 for r in m.values())
            valid.append((mode,m,sign))
    controls = [('line',None,sign)]+[('key',i,sign) for i in W]
    valid.extend(e for e in controls if all(rows.base.quote(e,w)==y for w,y in zip(words,answers)))
    for env in valid:
        assert [rows.base.quote(env,w) for w in words] == answers
    complete = all(n in (None,576) for n in counts.values())
    counts['complete_models'] = len(valid)
    return valid[0] if complete and len(valid) == 1 else None, counts


def certificate(t):
    def local(n):
        return solve(t['x'][:n],t['y'][:n])
    m,j,s,_ = rows.base.fixture(t['g'])
    target = rows.base.rules(m,j,s)[rows.base.ABCDE.index(t['k'])]
    result, end = local(32)
    _, start = local(16)
    if result:
        assert result == target
        # Adding constraints never restores a deleted value.
        lo, hi = 0, 32
        while hi-lo > 1:
            k = (lo+hi)//2
            candidate,_ = local(k)
            if candidate:
                assert candidate == target
                hi = k
            else:
                lo = k
        assert local(hi)[0] == result and (hi == 1 or local(hi-1)[0] is None)
        n = hi
    else:
        n = None
    return dict(g=t['g'],k=t['k'],earliest=n,start=start,end=end)


def audit(root):
    locks = {}
    seq = rows.tape(rows.Path(root)/'tapes-rival.json.gz',locks)
    return dict(inputs=locks,cases=[certificate(d) for d in seq.values()])


if __name__ == '__main__':
    print(rows.raw(audit(sys.argv[1] if len(sys.argv)>1 else 'phrases')).decode())
