from lab.pressure import spectrum
for s in range(210,220):
    for k in ['train','basic','swap','shared','keep','reverse']:
        print(s,k,*spectrum(s,k),flush=True)
