import sys,json
from .verify import fit
if __name__=='__main__':
    results={}
    for name,(seen,p) in json.load(sys.stdin).items():
        head,v=fit(p,seen)
        results[name]=[head,v.tolist()]
    print(json.dumps(results,separators=(',',':')))
