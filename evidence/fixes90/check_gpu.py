"""Regression tests for the candidate intervention, without CUDA or worker execution."""
import ast,sys,tempfile,subprocess
from pathlib import Path
from types import SimpleNamespace as NS
import hashlib
import numpy as np

def main(source):
    raw=Path(source).read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='81ae6c8d411e16412f00b71b4615bcefc9dc113f6a2be743a4109c5fecc59135'
    with tempfile.TemporaryDirectory() as folder:
        path=Path(folder)/'twins.py'
        path.write_bytes(raw)
        subprocess.run(['patch','--fuzz=0','--batch','--silent',str(path)],
                       input=Path(__file__).with_name('gpu.patch').read_bytes(),check=True)
        code=path.read_bytes()
    compile(code,'patched','exec')
    tree=ast.parse(code)
    definitions=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in
                 ('terminal_population','same_answer')]
    env={'torch':NS(cat=np.concatenate,equal=np.array_equal),'LOTS':(8,8,8)}
    exec(compile(ast.Module(definitions,type_ignores=[]),'helpers','exec'),env)
    update,equal=env['terminal_population'],env['same_answer']
    for mode in ('repeat','crossed','stale',None):
        j=np.array([np.arange(24),np.arange(23,-1,-1)])
        y=j*3+1
        p=NS(j=j,y=y,now=None)
        p.believe=lambda:setattr(p,'now',(p.j.copy(),p.y.copy()))
        p.weigh=lambda:setattr(p,'now','cached')
        twin=y[::-1,-8:]
        update(p,mode,twin)
        assert p.j is j and p.y is y
        if mode=='stale':
            assert p.now=='cached'
            continue
        ids,replies=p.now
        assert np.array_equal(ids[:,:16],j[:,:16]) and np.array_equal(replies[:,:16],y[:,:16])
        if mode=='repeat':
            assert np.array_equal(ids[:,-8:],j[:,8:16]) and np.array_equal(replies[:,-8:],y[:,8:16])
        else:
            assert np.array_equal(ids,j) and np.array_equal(replies[:,-8:],twin if mode else y[:,-8:])
    p=NS(j=j,y=y,now=None)
    def fail():
        raise RuntimeError
    p.believe=fail
    try:
        update(p,'repeat')
    except RuntimeError:
        assert p.j is j and p.y is y
    else:
        raise AssertionError
    a=np.zeros((2,8454))
    o={'graph:A':a,'graph:B':a.copy(),'arm:A':[1],'arm:B@32':[1]}
    assert equal(o,'A','B@32')
    o['graph:B'][0,-1]=1
    assert not equal(o,'A','B@32')
    assert equal(o,'A','B@32',False)
    print('Compilation, final population inputs, restoration on exception, full graph alias and mismatch checks passed.')

if __name__=='__main__':
    main(sys.argv[1])
