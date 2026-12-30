"""Check the new canonical route on synthetic counterexamples and public input renamings."""
import json
from itertools import permutations
from random import Random
import numpy as np
from lab.graph import check
from .archive import read,HISTORIES
from .fit import configure,restore
from .equivariant import emit,normalize,remap,unmap
from .test_equivariant import counterexample,check_rows
from .project import build
from .compile import encode


def assess():
    configure()
    rng=Random(93136719)
    moved=ordinary=symmetric=ambiguous=0
    witness=[]
    for j in HISTORIES:
        agent=restore(j,10000)[0][0][0].eval()
        for row in read('rivals',j):
            for n in (16,32):
                rows=row['paid'][:n]
                ambiguous+=int(len(set(normalize(rows)[2]))<8)
                order=rng.sample(range(8),8)
                check_rows(agent,rows,[order])
                ordinary+=1
        fixture=counterexample()
        a,b=[17]*4+[0]*6,[1]*4+[16]*4+[0]*2
        p=[1,0,2,3,4,5,6,7]
        u,v,_=remap([[a,b,0]],p)[0]
        sparse,dense,plan=check_rows(agent,fixture,[p])
        marks=[]
        for spec in (sparse,dense):
            vm=build(spec)
            seq=[vm.run(encode(x,y))[-1] for x,y in ((a,b),(u,v))]
            check(seq[0]==seq[1])
            marks.append([int(np.count_nonzero(spec['edges'])),seq])
        witness.append(marks)
        rows=[fixture[0]]+[fixture[1]]*15
        a,b,_=emit(agent,rows)
        for x in permutations(range(4)):
            for y in permutations(range(4,8)):
                order=x+y
                check(remap(rows,order)==rows)
                # Invariance on coefficients implies equality for every future plan.
                for spec in (a,b):
                    w=np.asarray(spec['edges'])
                    moved+=int(not np.array_equal(w,unmap(w,order)))
                symmetric+=1
    check(moved==0)
    return dict(ordinary=ordinary,ambiguous=ambiguous,symmetric=symmetric,
                symmetric_mismatches=moved,first_fixture_terms_decisions=witness)


if __name__=='__main__':
    print(json.dumps(assess(),sort_keys=True,separators=(',',':')))
