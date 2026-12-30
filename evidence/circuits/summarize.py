import numpy as np
import json
def read(name):
    with open('circuits/'+name) as f:return list(map(json.loads,f))
def summary():
    pilot=read('pilot.jsonl')
    early=read('early.jsonl')
    check=read('audit.jsonl')
    assert [(z['seed'],z['side']) for z in pilot]==[(h,s) for h in range(133,141) for s in range(2)]
    assert [(z['h'],z['side']) for z in check]==[(z['h'],z['side']) for z in early]==[(z['seed'],z['side']) for z in pilot]
    for a,b in zip(pilot[::2],pilot[1::2]):
        assert a['reports'][:8]==b['reports'][:8]
    screen=read('screen.log')
    for m in (16,32):
        n=str(m)
        print(n,'screen exact',sum(z['exact'] for z in screen if z['n']==m),'of 8')
        assert all(z[n]['live']==z[n]['restored'] for z in pilot)
        for name in ['live','restart','cut']:
            data=[z[n][name] for z in pilot]
            print(n,name,'within %.6f'%np.mean([z['within'] for z in data]),'max error below 1e-6',sum(z['worst']<1e-6 for z in data))
    print('early max all settings',np.array([z['maxerr'] for z in early]).max(0))
    print('early clear',sum(z['left']==1 for z in early))
    print('pilot ties',sum(z['remaining']>1 for z in check))
if __name__=='__main__':summary()
