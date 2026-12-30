import numpy as np
from core import *
from judge import run
from source import family,rows

def test():
    w=rows(43,12)
    t=table(w)
    rng=np.random.default_rng(5432)
    ids=rng.choice(len(FLAT),6,replace=False)
    mat=expand(np.array(w,dtype=np.uint32),t[ids])
    for i,h in enumerate(ids):
        for j,a in enumerate(BRANCH):
            g=FLAT[h],a
            check(np.array_equal(predict(g,w),(mat[i,j]>>14)&TAIL))
            if j%47==0:
                for edit in ('live','sham','cut'):
                    graph=(FLAT[0],a) if edit=='cut' else g
                    check(list(run(deploy(g,edit),w))==predict(graph,w).tolist())
    for seed in range(12):
        f=family(seed)
        for k in ('cascade','mixed'):
            m=f[k]
            part=(m.offsets,len(m.offsets)-m.rank)
            args=tuple(sorted(q+(8 if k=='cascade' or i<2 else 0) for i,q in enumerate(m.other)))
            g=part,(args,2)
            check(g[1] in BRANCH and part in FLAT)
            check((predict(g,w)^(TAIL*m.flip)).tolist()==m(w))
    print('Packed vs scalar',mat.shape,'cases per circuit',len(w),'D01 intact sham cut, host consistency OK')
if __name__=='__main__':
    test()
