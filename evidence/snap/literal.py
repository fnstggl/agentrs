"""Sensitivity of the free search to stopping when only credit changed."""
from ctypes import CDLL,c_void_p,c_int
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch
from . import project
from .compile import emit
from .records import DESIGNS,FIRST,ROOT,canonical,digest,read,measure,require,commit_once


def alternate(folder):
    original=(ROOT/'sculpt.cpp').read_text()
    a='if(free){'
    b='if(value<=before+1.e-10)break;'
    require(original.count(a)==original.count(b)==1,'version')
    s=original.replace(a,'bool moved=value>before+1.e-10; if(free){').replace(b,'if(!moved)break;')
    dest=Path(folder)
    (dest/'literal.cpp').write_text(s)
    subprocess.run(['g++','-O3','-std=c++17','-march=native','-fPIC','-shared','-I',str(ROOT),
                    str(dest/'literal.cpp'),'-o',str(dest/'literal.so')],check=True)
    lib=CDLL(str(dest/'literal.so'))
    lib.sculpt.argtypes=[c_int]*4+[c_void_p]*10
    lib.sculpt.restype=None
    return lib,digest(s.encode())


def changes(v):
    rows=v['work']['trace'].get('rows',[])
    return [i for i in range(4)if [z[2]for z in rows if z[:2]==[i,0]]==[-1]]


def check():
    affected=[]
    audits=0
    with TemporaryDirectory() as temp:
        lib,sha=alternate(temp)
        for b in DESIGNS:
            t,r=read('buy-'+b),read('project-'+b)
            for key,z in r.items():
                for n,m in ((16,'free'),(32,'free-cold')):
                    v=z['arms'][m]
                    audits+=1
                    ix=changes(v)
                    if not ix:
                        continue
                    x,y=t[key]['x'][:n],t[key]['y'][:n]
                    p=project.prepare(x,y)
                    with patch.object(project,'native',lambda:lib):
                        (s,w),c=measure(project.synthesize,key[0]-FIRST,x,y,p,'free')
                    u=emit(s)
                    require(v['raw']==u['raw'] and
                            w['trace']['rows']==v['work']['trace']['rows'] and
                            w['trace']['payoff']==v['work']['trace']['payoff'],'stopping result')
                    a,r0=[w0['trace']for w0 in (v['work'],w)]
                    affected.append(dict(b=b,key=key,n=n,indices=ix,sha=u['sha'],fee=c,
                             extra_sites=a['attempts']-r0['attempts'],
                             extra_profiles=a['profiles']-r0['profiles'],
                             extra_colors=a['colors']-r0['colors']))
    return dict(source=sha,checked=audits,affected=affected)


if __name__=='__main__':
    r,c=measure(check)
    print(r,c)
    commit_once(ROOT/'literal.json',canonical(dict(r,cost=c))+b'\n')
