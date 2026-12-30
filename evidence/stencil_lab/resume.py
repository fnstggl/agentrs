"""Resume in a fresh shard at the first missing case. Keep partial originals."""
from pathlib import Path
from itertools import product
import json,os,sys
from .draw import panel,weights,candidates,ledger
from .texture import KINDS
from .audit import verify,require

def prefix(files):
    keys=list(product(range(2000,2016),KINDS))
    i=0
    for source in files:
        with open(source,'rb') as f:
            header=f.readline()
            if not header.endswith(b'\n'):continue
            meta=json.loads(header)
            require(meta['shared_candidates']==1536555)
            require(meta.get('offset',0)==i)
            for record in f:
                if not record.endswith(b'\n'):
                    print('Uncommitted bytes preserved',source,len(record),file=sys.stderr)
                    break
                row=json.loads(record)
                require(i<len(keys) and keys[i]==(row['seed'],row['kind']))
                verify(row)
                i+=1
    return keys,i

if __name__=='__main__':
    keys,i=prefix(sys.argv[2:])
    print('Verified prefix',i,flush=True)
    if i==len(keys):sys.exit(0)
    net=weights()
    t=ledger()
    with open(sys.argv[1],'x') as f:
        print(json.dumps(dict(shared_candidates=len(candidates()),setup_ns=ledger()-t,
                              offset=i)),file=f,flush=True)
        for seed,kind in keys[i:]:
            row=panel(seed,kind,net)
            print(json.dumps(row,separators=(',',':')),file=f,flush=True)
            os.fsync(f.fileno())
            print(seed,kind,verify(json.loads(json.dumps(row))),flush=True)
