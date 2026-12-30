"""A design-time question planner over a bounded deterministic family."""
import numpy as np
from .certainty import words

W=words(6)
L=np.array(list(map(len,W)))

def split(x, n, setting):
    z=x.sum(0,dtype=int)
    if n>=12 or len(x)<=16:
        return int(abs(len(x)-2*z).argmin())
    # Short tests can reach distinctions that all long words erase.
    # Protect rare dissent: give extra mass to a device where few
    # probes falsify a default prediction. Ties favor 0 in canonical colors.
    power,penalty=setting
    m=np.where(z*2<=len(x),x,1-x)
    importance=(1.+m.sum(1))**(-power)
    d=importance@x
    score=np.minimum(d,importance.sum()-d)*np.exp(-penalty*L)
    return int(score.round(11).argmax())

def cells(D):
    """Partition by observable prefix only. Complementary output pairs
    use identical words. A singleton is padded to 16 paid tests.
    """
    def visit(r,ids,bits,setting):
        n=len(bits)
        if n==16 or len(r)==1:
            ext=[j for j in range(len(W)) if j not in ids][:16-n]
            paid=list(zip([W[j] for j in ids],bits))
            if ext:
                paid.extend((W[j],int(D[r[0],j])) for j in ext)
            yield r,paid
            return
        if n<3:
            j=n
        else:
            if n==3:
                # Calibrated on the full *prior*, using only equality of
                # the first three observations. No access to the world ID.
                if bits[1]!=bits[2]:
                    setting=1.,.08
                elif bits[1]==bits[0]:
                    setting=1.2,.01
                else:
                    setting=1.2,.06
            j=split(D[r]^bits[0],n,setting)
        if j in ids:raise ValueError('repeat')
        for b in (0,1):
            s=r[D[r,j]==b]
            if len(s):
                yield from visit(s,ids+[j],bits+[b],setting)
    yield from visit(np.arange(len(D)),[],[],None)

def complete(paid,access):
    """Non-adaptive suffix. No learner call after freeze except refitting."""
    prefix=[w for w,b in paid]
    out=list(dict.fromkeys(prefix+list(access)))
    if len(prefix)!=16 or len(set(prefix))!=16 or len(out)>32:
        raise ValueError('failed budget')
    return list(dict.fromkeys(out+W))[:32]
