"""Validate frozen shard order, write a lossless canonical readout for grading."""
from pathlib import Path
import sys,json,hashlib
from .audit import require

def assemble(paths,out):
    cases=[(s,k) for s in range(2000,2016) for k in ('two','three','keep','relabel')]
    records=[]
    bill=[]
    for f in paths:
        raw=Path(f).read_bytes()
        require(raw.endswith(b'\n'))
        h,*rows=raw.splitlines(keepends=True)
        info=json.loads(h)
        require(info.get('offset',0)==len(records) and info['shared_candidates']==1536555)
        bill.append(dict(offset=len(records),count=len(rows),setup_ns=info['setup_ns'],
                         sha256=hashlib.sha256(raw).hexdigest()))
        records.extend(rows)
    require([(v['seed'],v['kind']) for v in map(json.loads,records)]==cases)
    h=json.dumps(dict(shared_candidates=1536555,shards=bill)).encode()+b'\n'
    payload=h+b''.join(records)
    with open(out,'xb') as fp:fp.write(payload)
    print(json.dumps(dict(sha256=hashlib.sha256(payload).hexdigest(),shards=bill),indent=1))

if __name__=='__main__':assemble(sys.argv[2:],sys.argv[1])
