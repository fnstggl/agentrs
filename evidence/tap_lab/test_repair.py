from invert import *
from source import rows
from pack import unpack
def verify():
    w=rows(51,18)
    x=np.array(w,dtype=np.uint32)
    mem=table(w)
    a=expand(x,mem[:4])
    for j in range(WIDTH):
        v=fill(mem[:4],x,j)
        check(np.array_equal(v,a[:,j]))
    for j in range(0,WIDTH,9):
        m=mem[(j*43)%M]
        y=(fill(m,x,j)>>14)&TAIL
        yes,no,bad=required(w,y)
        check(not (bad[0,j].any() or (yes[0,j]&~m).any() or (no[0,j]&m).any()))
    print('exact circuit values for all contexts; necessary masks verified on',len(range(0,WIDTH,9)))
    for r in map(json.loads,unpack('data').splitlines()):
        if r['name']!='misleading':continue
        a=r['arms']['primary']
        d=r['donors'][0][0]
        res=[]
        for mode in ('inverse','forward','random'):
            s=Repair((tuple(d[0]),d[1]),mode)
            for j in range(8,17):
                i=len(s.words)
                s.observe(a['words'][i:j],a['labels'][i:j])
                s.grow(4 if j==8 else 2)
                if j%4==0:s.reopen()
            for idx,l,flip in s.top(20):
                pred=predict(graph(idx),s.words)^(flip*TAIL)
                check(sum(int(x^y).bit_count() for x,y in zip(pred,s.labels))==l)
            res.append((s.top()[0],s.ledger))
        print(r['seed'],res)
if __name__=='__main__':
    verify()
