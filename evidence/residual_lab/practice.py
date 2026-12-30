from .teach import lesson
from .certificate import certificate
from .infer import Generator,Memory
from .factor import decompose
import json,lzma,base64,time
from pathlib import Path

def dump(name,a):
    raw=json.dumps(a,separators=(',',':')).encode()
    with Path('residual_lab/'+name+'.xz.b64').open('xb') as f:
        f.write(base64.encodebytes(lzma.compress(raw)))

def read(name):
    return json.loads(lzma.decompress(base64.b64decode(Path('residual_lab/'+name+'.xz.b64').read_bytes())))

def load(h):
    m=Memory()
    for r in read(str(h)):
        for code,b in r['learned']:m.counts[tuple(code)]+=1/len(r['learned'])
    return m

def main():
    seen={}
    for h in [0,*range(20,28)]:
        start=time.process_time()
        mem,recs=lesson(h,True)
        seconds=time.process_time()-start
        dump(str(h),recs)
        assert mem.counts==load(h).counts
        gen=Generator(mem)
        key=tuple(sorted(set(code for code,b in gen.items if code is not None)))
        if key not in seen:
            seen[key]=(h,certificate(mem))
        checked,proof=seen[key]
        stats=dict(history=h,cpu_with_check=seconds,labels=sum(r['paid'] for r in recs),
                   failed=[r['episode'] for r in recs if not r['learned']],families=len(mem.counts),
                   whole=int(gen.practiced.sum()),all=len(gen.items),verified_on=checked,proof=proof)
        print(json.dumps(stats),flush=True)
if __name__=='__main__':main()
