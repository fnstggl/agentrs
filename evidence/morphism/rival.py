"""Additional conventional challenger. No access to recipient secrets."""
from time import process_time
import json
import sys
import base64
import lzma
from lab.graph import check
from lab.patch_space import candidates,screen,solve,base_fit,contains
from lab.fieldgate import quality
from .public_filter import restrict
from .screen import ROOT,TMP,group,rows,fit
from work.route import canonical,commit_once,digest


def infer(base,paid):
    if base_fit(base,paid) is not None:
        return base['graph'],dict(method='base')
    bank=candidates(base)
    entries=len(bank)
    bank,steps=screen(base,bank,paid)
    filtered,bill=restrict(base,bank)
    gs,stats,_=solve(base,paid,filtered,entries)
    return gs['main'],dict(method='vote',steps=steps,bill=bill,**stats)


def compare(r):
    base,data,target=rows(r)
    caps={}
    for n in (16,32):
        t=process_time()
        g,info=infer(base,data[:n])
        cpu=process_time()-t
        result=quality(fit(g,data[:n]),target)
        caps[str(n)]=dict(info=info,cpu=cpu,g=g,q=result)
        if n==16:
            frozen=g
        else:
            caps['frozen']=quality(fit(frozen,data),target)
    return dict(key=r['key'],kind=r['kind'],source=digest(canonical(r)),caps=caps)


if __name__=='__main__':
    output=[]
    save=sys.argv[1]=='archive'
    for h in range(8) if save else map(int,sys.argv[1:]):
        for r in group(h):
            file=TMP/f"rival-{r['key']}-{r['kind']}.json"
            if not save and not file.exists():
                commit_once(file,canonical(compare(r)))
            row=json.loads(file.read_bytes())
            check(row['source']==digest(canonical(r)))
            output.append(canonical(row)+b'\n')
        print(h,len(output),flush=True)
    if save:
        commit_once(ROOT/'rival.xz.b64',base64.b64encode(lzma.compress(b''.join(output)))+b'\n')
