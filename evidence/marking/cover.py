"""A supplied design for class identification, without feedback."""
from .records import archive,measure,require
from .host import port,buy,schedule


def design(g):
    residues={i*i%11 for i in range(1,11)}
    masks=[1+sum(2<<j for j in range(11) if (j-i)%11 in residues) for i in range(11)]
    require(all(x.bit_count()==6 for x in masks),'balance')
    x=schedule(g,'uniform')
    for n,a in enumerate(masks):
        x[2+n]=[a,4095]*2+[4095-a,4095]*2
    return x


def unit(g,k):
    a=port(g,k)
    v,c=measure(lambda:buy(design(g),a))
    return dict(g=g,k=k,**v,cost=c)


if __name__=='__main__':
    archive('tapes-cover',unit)
