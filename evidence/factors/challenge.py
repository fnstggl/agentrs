"""Can a binding be rejected independently of its fitted output bits?"""
import json, sys
from structure import cells, tables

def reason(r):
    old,new = r['raw']['eight'],r['raw']['live']
    history = {}
    for turn,(w,y) in enumerate(r['data'][:16]):
        for j,(cell,b) in enumerate(zip(cells(old,w),y,strict=True)):
            if cell in history and history[cell][0]!=b:
                assert turn>=8
                e=r['live']['log'][turn-8]
                assert e['w']==w and e['y']==y
                return {'turn':turn+1,'move':j+1,'state':cell,
                        'contradiction':[history[cell][1],w[:j+1]],
                        'across':history[cell][2]<turn,
                        'dissent':set(a[j] for a in e['prior'])=={'0','1'},
                        'exact_reply_offered':y in e['prior']}
            history[cell]=(b,w[:j+1],turn)
    return None

if __name__=='__main__':
    for line in open(sys.argv[1]):
        r=json.loads(line)
        if 'training' in r:
            continue
        c=reason(r)
        assert bool(c)==(tables(r['raw']['eight'])!=tables(r['raw']['live']))
        print(json.dumps([r['id'],r['kind'],c]))
