"""Post-hoc challenge. Uses the saved graph with no knowledge of its true arithmetic."""
from lab.delayed_challenge import unobserved
from lab.delayed_residual import emit
from lab.graph import Program,check
from .check import samples,answer
from .proof import compare
import json
from pathlib import Path

def audit(r):
    m=r['m']
    weights=r['weights']
    data=list(samples(832,weights,16,24))
    report={'weights':weights}
    request=unobserved(m,data)
    if request:
        w,p,i,other=request
        y=answer(w,weights)
        check(y in p)
        idx=p.index(y)
        report.update(probe=w,forecasts=p,reply=y,cell=i,selected=idx)
        m=[m,other][idx]
    report.update(after=compare(emit(m),weights))
    return report

if __name__=='__main__':
    for s in Path('residuals/certificates.jsonl').read_text().splitlines():
        print(json.dumps(audit(json.loads(s))))
