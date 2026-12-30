"""Exhibit exactly where support remains open on an already purchased tape."""
from audit import *
from totals import exact

def report(rec,mode):
    # Ground truth partition used only after export. Construct a distinct
    # program by toggling one projected address on every occurrence.
    truthmask=sum(1<<j for j in rec['cols'])
    tape=rec['prefix']+[e[1:] for e in rec['logs'][mode]['events']]
    used={x&truthmask for w,_ in tape for x in w if len(set(w))>1}
    omissions=sorted({x&truthmask for x in range(1024)}-used)
    tree=rec['trees'][mode]
    success=exact(rec,tree)
    # All changed tasks have an anchor of address zero. Specify both functions
    # as anonymous decision graphs solely for this diagnostic.
    def construct(cols,x,flip):
        if not cols:
            out=answers(rec,[[0,x]])[0][1]
            base=int(out==(0 if rec['system']=='prior' else 2))
            return base^int(x==flip)
        j,*rest=cols
        return [j,construct(rest,x,flip),construct(rest,x+(1<<j),flip)]
    alt=None
    if omissions:
        missing=omissions[0]
        assert missing!=0
        other=construct(rec['cols'],0,missing)
        assert answers(rec,[w for w,_ in tape],other)==[v for _,v in tape]
        q=[[0,missing]]
        assert answers(rec,q)!=answers(rec,q,other)
        alt=[missing,answers(rec,q)[0],answers(rec,q,other)[0]]
    return [rec['seed'],rec['system'],rec['kind'],mode,success,len(omissions),alt]

if __name__=='__main__':
    a=[report(r,m) for b in load_data('proofs') for r in b['rows'] if 'recipient' in r
       for m in ['live','cover','force','passive']]
    for m in ['live','cover','force','passive']:
        print(m,Counter((success,'gap' if n else 'full') for *_,mode,success,n,alt in a if mode==m))
    for row in a:
        print(json.dumps(row))
