from panel import run, MODES
for m in MODES:
    r=run(m,0,lambda w: ''.join(str(int(c)%2) for c in w))
    assert r['lock']['size']==1
    assert r['host']['prefixes']==384
    print(m,'ok')
