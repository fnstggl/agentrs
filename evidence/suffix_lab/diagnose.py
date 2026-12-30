"""Post-hoc explanation of one preserved failure. No new device draws."""
import json,sys
from .frontier import seek,query,retain
from .recheck import certificate
from .final import target
from .child import fresh
from lab.merge_transducer import compile_table

def diagnose(r):
    assert (r['kind'],r['seed'])==('shift',5103)
    data=[(tuple(w),tuple(y)) for w,y in r['paid'][:16]]
    s=seek(data)
    proposal=query(s,[w for w,y in data])
    reduced=[{**c,'graph':len(c['graph']) if c['graph'] else None} for c in s['live']]
    result=dict(search=dict(s,live=reduced),proposal=proposal)
    if proposal['status']=='query':
        ask=proposal['word']
        # Optional 17th purchase. Never count as a lock at 16.
        reply=target(r['seed'],r['kind'])(ask)
        updated=retain(s,proposal,ask,reply)
        result.update(extra=reply,paid=17,remaining=len(updated['live']))
        if query(updated,[])['status']=='single':
            g=updated['live'][0]['graph']
            obj=compile_table(g)
            head=fresh(obj,data+[(ask,reply)],[])['head']
            result.update(artifact=obj,head=head,proof=certificate(5103,'shift',g,head))
    return result
if __name__=='__main__':
    with open(sys.argv[1]) as f:
        r=next(r for r in map(json.loads,f) if r['seed']==5103 and r['kind']=='shift')
    print(json.dumps(diagnose(r),indent=1))
