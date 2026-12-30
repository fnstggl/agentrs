from lab.record_search import exercise
for s in range(330,334):
    for k in ('keep','relabel','fallback','override','overlap'):
        print(s,k,*exercise(s,k),flush=True)
