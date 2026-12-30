"""Fresh process with only serialized graph bytes, readout inputs and test tapes."""
import hashlib
import json
import resource
import sys
from time import process_time
from lab.graph import Program,check


def hash_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def fit(raw,rows,goals,cache):
    vm=Program.load(raw)
    check(vm.dump()==raw)
    h=hash_bytes(raw.encode())
    rest=rows[0][1][0]
    check(all(y[0]==rest for x,y in rows))
    if h not in cache:
        cache[h]=[vm.run(x) for x,y in goals]
    out=cache[h]
    exact=perfect=frames=absolute=0
    data=bytearray()
    for v,(x,y) in zip(out,goals,strict=True):
        pred=[rest+t for t in v]
        delta=[abs(i-j) for i,j in zip(pred,y[1:],strict=True)]
        frames+=delta.count(0)
        exact+=delta[-1]==0
        absolute+=sum(delta)
        perfect+=max(delta)==0
        data.extend(z+32 for z in pred)
    return dict(hash=h,bytes=len(raw),head=rest,nodes=len(vm.ops),cells=len(vm.initial),
         exact=exact,perfect=perfect,frames=frames,absolute=absolute,output=hash_bytes(bytes(data)))


def main():
    tick=process_time()
    raw,paths,goals=json.load(sys.stdin)
    cache={}
    out={}
    for b,(rows,graphs) in paths.items():
        out[b]={k:fit(raw[j],rows,goals,cache) for k,j in graphs.items()}
    bill=dict(cpu=process_time()-tick,programs=len(cache),fits=sum(map(len,out.values())),
              steps=sum(len(x) for x,y in goals)*len(cache),peak=resource.getrusage(0).ru_maxrss)
    print(json.dumps([out,bill],sort_keys=True))


if __name__=='__main__':
    main()
