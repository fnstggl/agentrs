from practice import tree
from search import *
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd().parent))
from lab.graph import Program
from PIL import Image,ImageChops
import PIL

def tests():
    # Compare all primitive pairs to the library, including saturation and rounding.
    a=np.repeat(np.arange(256,dtype=np.int16),256)
    b=np.tile(np.arange(256,dtype=np.int16),256)
    left,right=[Image.fromarray(x.astype(np.uint8).reshape(256,256)) for x in [a,b]]
    ops=[ImageChops.darker,ImageChops.lighter,ImageChops.difference,ImageChops.add,ImageChops.subtract,
         lambda x,y:ImageChops.add(x,y,scale=2.)]
    for k,f in enumerate(ops):assert np.array_equal(calc(k,a,b),np.array(f(left,right)).ravel())
    r=np.random.default_rng(8445)
    x=r.integers(0,256,(64,8),dtype=np.int16)
    x[0]=0
    n=0
    for d in range(9):
        for _ in range(12):
            p=tree(r,d)
            y=run(p,x)
            z=Program.load(emit(p))
            assert emit(p)==emit(p,'restore')
            assert np.array_equal([z.run(w)[-1] for w in x.tolist()],y)
            n+=len(x)
    def check(k,terms,V):
        for j in range(0,len(terms),17):assert np.array_equal(run(terms[j],X),V[j])
    m=Model.load()
    s=Agenda(m)
    for t in [8,12,16,32]:
        X=x[:t]
        p=s.grow(list(zip(X,y[:t])),width=8,observe=check)
        assert (run(p,X)==y[:t]).sum()==s.preferred[0][0]
    print('Pillow',PIL.__version__,len(ops)*len(a),'primitive results;',n,'D01 traces')
    print('growth',dict(s.work))
if __name__=='__main__':tests()
