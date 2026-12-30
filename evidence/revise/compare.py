"""Verify that the rerun recovered each public development decision."""
import json
import sys
from pathlib import Path
from .records import load, collect, HERE

def normalized(r):
    return {k:v for k,v in r.items() if k not in ("cpu","extra_cpu")}

def compare(path):
    a=load()
    b=collect(path)
    if json.loads((path/"screen.json").read_text())!=json.loads((HERE.parent/"scope_results.json").read_text()):
        raise ValueError('screen')
    for k,rows in b.items():
        for i,(s,t) in enumerate(zip(a[k],rows,strict=True)):
            if normalized(s)!=normalized(t):
                differences=[key for key in set(normalized(s))|set(normalized(t)) if s.get(key)!=t.get(key)]
                raise ValueError((k,i,differences))
        print(k,len(rows),"matched except timing fields")
if __name__=='__main__':
    compare(Path(sys.argv[1]))
