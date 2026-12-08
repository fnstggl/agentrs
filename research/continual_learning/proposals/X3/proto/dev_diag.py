import sys, time, numpy as np, torch; torch.set_num_threads(1)
sys.path.insert(0, '.')
from mechworld import MechWorld, OUExplorer, make_stream
from fml import MechLibrary
w = MechWorld(100); st = make_stream(100, 12)
rng = np.random.default_rng(30100); pol = OUExplorer(np.random.default_rng(40100))
kw = dict(eval(sys.argv[1])) if len(sys.argv) > 1 else {}
m = MechLibrary(**kw)
s = rng.uniform(-1,1,6); n=0
for seg in range(12):
    for t in range(100):
        if n % 40 == 0: s = rng.uniform(-1,1,6)
        a = pol(); s2 = w.step(s[None], a[None], st[seg], rng)[0]
        m.observe(s, a, s2, truth=np.array(st[seg]), tid=n); s = s2; n+=1
print('true versions seen', [len(set(c[j] for c in st)) for j in range(6)], 'modules', m.modules_per_group(), 'purity', round(m.purity(),4))
for gi in range(6):
    print(gi, [(k, int(v['n']), dict(v['counts']), v['born']) for k, v in m.versions[gi].items()])
ev = [e for e in m.events if e[2] in ('spawn',)]
print('spawn times', [(e[0], e[1]) for e in ev][:60])
print('merges', [e for e in m.events if e[2]=='merge'])
# pairwise merge BF among same-label versions
for gi in range(6):
    ks = list(m.versions[gi]); 
    for i in range(len(ks)):
        for j in range(i+1, len(ks)):
            a, b = m.versions[gi][ks[i]], m.versions[gi][ks[j]]
            la = max(a['counts'], key=a['counts'].get); lb = max(b['counts'], key=b['counts'].get)
            if la == lb:
                nP = m.nP
                lml, *_ = m._lml(a['G']+b['G'], a['H']+b['H'], np.broadcast_to(a['yy']+b['yy'], (nP,1)), np.full(nP, a['n']+b['n']))
                bf = float((m._bma(lml) - m._post(gi, ks[i])['lse'] - m._post(gi, ks[j])['lse']).sum())
                print('same-label pair', gi, ks[i], ks[j], la, 'n', int(a['n']), int(b['n']), 'logBF_merge %.1f' % bf)
