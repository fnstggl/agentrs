"""Fresh cap. Fit only the initial meter offset and evaluate serialized D01."""
import array
import json
import sys
from time import process_time
from lab.graph import Program,check
from work.route import digest


def grade(raw,rows,goals,cache):
    vm=Program.load(raw)
    check(vm.dump()==raw)
    sig=digest(raw.encode())
    head=rows[0][1][0]
    check(all(y[0]==head for x,y in rows))
    if sig not in cache:
        cache[sig]=[vm.run(w) for w,y in goals]
    output=array.array('h')
    exact=full=points=err=0
    for pred,(x,y) in zip(cache[sig],goals,strict=True):
        actual=[p+head for p in pred]
        output.extend(actual)
        diff=[abs(p-q) for p,q in zip(actual,y,strict=True)]
        exact+=diff[-1]==0
        full+=max(diff)==0
        points+=diff.count(0)
        err+=sum(diff)
    if sys.byteorder=='big':
        output.byteswap()
    return dict(hash=sig,head=head,bytes=len(raw),nodes=len(vm.ops),cells=len(vm.initial),
                exact=exact,perfect=full,points=points,absolute=err,pred=digest(output.tobytes()))


def main():
    t=process_time()
    raw,cases,goals=json.load(sys.stdin)
    cache={}
    scored={b:{k:grade(raw[i],rows,goals,cache) for k,i in axes.items()}
            for b,(rows,axes) in cases.items()}
    print(json.dumps([scored,dict(programs=len(cache),fits=sum(map(len,scored.values())),
          frames=len(cache)*sum(len(x) for x,y in goals),cpu=process_time()-t)]))


if __name__=='__main__':
    main()
