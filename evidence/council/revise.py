"""Same compiler and ranker, two ablated changes to proposal learning."""
import gzip
import json
import sys
import torch
from .records import read,archive,path,digest,canonical,require
from .network import counts,load
from .smooth import soft
from .proposals import native
from .deploy import run

METHODS = ('start','exceptions','smooth','live','shuffle','fresh')


def initialize():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    native()
    initial = json.loads(gzip.decompress(path('theta').read_bytes()))
    updated = json.loads(gzip.decompress(path('smoothed').read_bytes()))
    require(len(initial)==len(updated)==8,'practice histories')
    tables = []
    for h,(old,new) in enumerate(zip(initial,updated,strict=True)):
        require(h==old['h']==new['h'],'practice split')
        table = {}
        rows = [old['models'][0],*new['models']]
        variants = ['start','exceptions','smooth','both','scramble']
        for name,row,v in zip(METHODS[:-1],rows,variants,strict=True):
            require(row['variant']==v and row['h']==h,'procedure')
            require(row['sha']==digest(canonical(row['theta'])),'changed prior')
            feature = counts if name=='exceptions' else soft
            table[name] = load(row['theta']),row['sha'],feature
        tables.append(table)
    return tables


def main(buyer,mode,stop):
    if mode=='localize':
        from .localize import audit
        parts = [read(s) for s in ['tapes-'+buyer,'smoothfit-'+buyer,'goals','smoothgrade-'+buyer]]
        archive('smoothaudit-'+buyer,lambda g,k:audit(*(p[g,k] for p in parts)),stop)
    else:
        require(mode in ('fit','identity'),'mode')
        run(buyer,mode=='identity',stop,initializer=initialize,names=METHODS,
            prefix='smoothfit-',check='smoothrepeat-')


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'fit',
         int(sys.argv[3]) if len(sys.argv)>3 else 0)
