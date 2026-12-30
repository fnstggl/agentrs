from lab.contour_rescue import *
from lab.contour_memory import recover,retain
from lab.contour import catalog
for path in sorted(Path('contours/main').glob('*.json')):
    r=json.loads(path.read_text())
    if not r['failed']:continue
    cal,job=history(r['seed'])
    A=np.array([[[cal(k,i,j) for j in range(11)] for i in range(11)] for k in range(3)])
    h=consolidate(freeze(r['practice'][0]['tree']),A)
    A=retain(A,h)
    q=r['practice'][1]
    X=rows(job(1,'second')[0],[v[0] for v in q['events']])
    for n in [8,16,32]:
        table,details,work=recover(A,X[:n],q['Y'][:n])
        M=retain(A,table)
        print(r['seed'],n,details,work,len(M),flush=True)
        if len(M)>len(A):
            w,z=np.indices((11,11))
            check(np.array_equal(table,np.where(h==w,z,w)))
            print('verified table. Terms after feeding memory back into catalog',len(catalog(M[-2:])[0]))
