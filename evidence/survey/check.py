"""Reconstruct paired first-revision tables from paid data, fit archives and deployments."""
import gzip
from .compare import calculate
from .records import path,canonical,require,read


def check():
    r=calculate(['plain','rival','phase','learn','relation'])
    require(canonical(r)==gzip.decompress(path('relations').read_bytes()),'comparison')
    for b in ('scatter','strips','mesh','adapt','rival'):
        fit,again=read('plain-'+b),read('again-plain-'+b)
        for i,v in fit.items():
            require(again[i]['released']=={k:d['sha'] for k,d in v['arms'].items()},'release')
    from .reason import stable
    fit,again=read('learn-rival'),read('learn-again-rival')
    for i,v in fit.items():
        require(again[i]['seal']==stable(v) and not again[i]['actions'],'replay')
    print(r['grades'],len(r['contrasts']),r['radius'])


if __name__=='__main__':
    check()
