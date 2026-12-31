"""Legal two-start witnesses and certificates for both conditional laws."""
from itertools import combinations,permutations,product
from math import log2
import json
import numpy as np

ID=(0,1,2,3)
START=(ID,)*6
CY=list(p for p in permutations(range(4)) if all(p[p[i]]!=i for i in range(4)))


def check(v):
    if not v:
        raise ValueError('certificate')


def visit(page,word,ret,root):
    path=[root]
    for a,b in word:
        cur=path[-1]
        z=page[a][cur]
        denied=(path[-2] if ret and len(path)>1 else cur)
        path.append(page[b][cur] if z==denied else z)
    return path


def answer(pages,word,ret):
    check(len(word)==9 and len(pages)==2)
    x=[0,1]
    for p in pages:
        x=[visit(p,word,ret,u)[-1] for u in x]
    return x


def witness():
    fields=((2,1,0,3),(0,2,3,1))+(ID,)*4
    w=[(0,1)]*2+[(2,3)]*7
    out={}
    for ret in (False,True):
        path=[visit(fields,w,ret,i) for i in range(2)]
        out['Return' if ret else 'Stay']=path
        check(path[0][1]==path[1][1]==2)
        check(answer([START,fields],w,ret)==([3,0] if ret else [0,0]))
    return out


def armed(j):
    def page(tags):
        return tuple(tuple(i if tags.get(i)==a else (i+1)%4 for i in range(4))
                     for a in range(6))
    return [page({1:j,2:j+1}),page({3:j+2})]


def screening():
    # Three special columns 0,1,2 and 3 as a representative of all others.
    x=(np.arange(4**8)[:,None]//4**np.arange(8))%4
    current=np.tile([0,1],(len(x),1))
    for page in armed(0):
        tags=np.full(4,-1)
        for a,f in enumerate(page):
            for i,v in enumerate(f):
                if i==v:
                    check(tags[i]==-1)
                    tags[i]=a
                else:
                    check(v==(i+1)%4)
        current=(current+1)%4
        advanced=np.ones_like(current,dtype=bool)
        for a in x.T:
            advanced=~(advanced&(a[:,None]==tags[current]))
            current=(current+advanced)%4
    match=(current==[2,3]).all(1)
    check(match.sum()==576 and (x[match,0]==3).all())
    return dict(patterns=len(x),same=int(match.sum()),excluded_second_primary=[0,1,2],
                trials=[armed(0),armed(3)],openings_included_moves=212)


def local():
    check(len(CY)==6)
    check(all(sum(i==j for i,j in zip(x,y))<2 for x,y in combinations(CY,2)))
    a=[(0,1)]*4+[(4,5)]*5
    b=[(2,3)]*4+[(4,5)]*5
    for blank in (*range(6),None):
        cols=[ID if i==blank else p for i,p in enumerate(CY)]
        check(answer([START,cols],a,False)==answer([START,cols],b,False))
    sep=[(2,2,2,2)]+[ID]*5
    u=[answer([START,sep],w,False) for w in (a,b)]
    check(u==[[2,2],[0,1]])
    return dict(cycles=CY,collision=[a,b],separator=sep,outputs=u)


def activation():
    # First pair probe. Both roots are launches, 2 and 3 absorbing.
    def inspect(a,b):
        bits=[]
        for key in (a,b):
            for j in (0,2):
                # The second root probes the next bit.
                p=[]
                for i in range(6):
                    vals=tuple(2+((i>>(j+r))&1) for r in range(2))
                    p.append((0,1,2,3) if key==b and i==a else vals+(2,3))
                for law in (False,True):
                    w=[(a,b)]+[(5,2)]*8
                    check(answer([START,p],w,law)==list(p[key][:2]))
                bits.extend(i-2 for i in p[key][:2])
        check([sum(t<<j for j,t in enumerate(bits[k:k+4])) for k in (0,4)]==[a,b])
    for a,b in permutations(range(6),2):
        inspect(a,b)
    return dict(ordered_pairs=30,trials=4)


def run():
    return dict(list_count=30**9,list_bits=log2(30**9),law=screening(),memory=witness(),
                substitutions=local(),first_pair=activation())


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
