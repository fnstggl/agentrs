"""Localize forecast misses before and after the first discriminating command."""
from collections import Counter
import json,sys

def audit(rows):
    result={}
    for r in rows:
        z=r['arms']['challenge']
        c=result.setdefault(r['kind'],Counter())
        for j,e in enumerate(z['events']):
            p=e['before']['pred']
            w,y=z['data'][8+j]
            assert e['before']['word']==w
            c['choices']+=1
            first=next((i for i,v in enumerate(zip(*p)) if len(set(v))>1),None)
            if first is None:
                c['unanimous']+=1
                continue
            c['split']+=1
            c['split_index_sum']+=first
            if not any(q[:first]==y[:first] for q in p):c['failed_before']+=1
            elif not any(q[:first+1]==y[:first+1] for q in p):c['failed_at']+=1
            elif y not in p:c['failed_later']+=1
            else:c['full_hit']+=1
    return result
if __name__=='__main__':
    print(json.dumps(audit(map(json.loads,sys.stdin)),indent=1))
