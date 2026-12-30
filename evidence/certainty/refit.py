"""Repeat all equivalence checks with a prespecified default in the linear basis."""
from certainty import audit
from lab.span_center import centered
import json

if __name__=='__main__':
    audit.freeze=centered
    out=audit.audit()
    assert out['stats']['exact16']==out['stats']['cells']
    print(json.dumps(out,indent=2,sort_keys=True))
