"""Regenerate the registered conventional samples once per paid prefix."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import argparse
import os
import numpy as np
from council.review import pilot_source as a

BUYERS=('rival','blind','climb','triples')
BASE=Path(a.__file__).resolve().parents[1]


@lru_cache(None)
def entry():
    api=ct.CDLL(os.environ['COUNCIL_SAMPLES_LIB']).saved_ballots
    api.argtypes=[ct.c_int]+[ct.c_void_p]*5
    api.restype=ct.c_int
    return api


def prefix(tape,n):
    x,y=tape['x'],tape['y']
    a.check(tape['sha']==a.digest([x,y]) and len(x)==len(y)==32,'input lock')
    a.check(n in (16,32) and x[:2]==a.OPEN,'deadline')
    a.word_format(x,9)
    a.check(all(len(w)==8 and all(type(k) is int and k in (0,1) for k in w)
                for w in y),'answers')
    return x[:n],y[:n]


def generate(x,y):
    n=len(x)
    total=sum(map(sum,y))
    A=np.ascontiguousarray(x,np.int32)
    B=np.ascontiguousarray(y,np.int32)
    out=np.empty((384,76),np.uint8)
    bill=np.empty(18,np.uint64)
    touched=np.empty((total+1,8*n-total+1),np.uint8)
    result=entry()(n,*(p.ctypes.data for p in (A,B,out,bill,touched)))
    a.check(result==0 and bill[1]==touched.sum(),'sample generator')
    return out,bill,touched


def saved(x,y,folder):
    if folder is None:
        return generate(x,y)
    path=Path(folder)/(a.digest([x,y])+'.npz')
    if path.is_file():
        with np.load(path,allow_pickle=False) as data:
            return data['out'],data['bill'],data['touched']
    out,bill,touched=generate(x,y)
    np.savez_compressed(path,out=out,bill=bill,touched=touched)
    return out,bill,touched


def main():
    args=argparse.ArgumentParser()
    args.add_argument('directory')
    request=args.parse_args()
    Path(request.directory).mkdir(exist_ok=True)
    for b in BUYERS:
        for r in a.read(BASE,'tapes-'+b).values():
            for n in (16,32):
                saved(*prefix(r,n),request.directory)
        print(b,'prefixes complete',flush=True)


if __name__=='__main__':
    main()
