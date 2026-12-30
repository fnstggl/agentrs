import json
from verify import load,unpack
def summary(rows):
    assert len(rows)==64
    arms=load()
    print('name steps original_ticks pruned_ticks early_exits duplicates baseline_s pruned_s')
    for name in rows[0]:
        parts=[i for r in rows for i in r[name]]
        a=sum(r['arms'][name]['bill'] for r in arms)
        b=sum(m[14] for m,c,d in parts)
        print(name,len(parts),a,b,sum(m[13] for m,c,d in parts),sum(m[12] for m,c,d in parts),
              round(sum(d for m,c,d in parts),4),round(sum(c for m,c,d in parts),4))
if __name__=='__main__':
    summary(list(map(json.loads,unpack('record').splitlines())))
