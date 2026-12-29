"""Guard source partitions before training. Host supplies canonical mechanism bytes.
This is a collision detector, never a certificate of semantic independence.
"""
import ast
from dataclasses import dataclass
from hashlib import sha256
from .schema import require,uint


def fingerprint(source):
    tree=ast.parse(source)
    names={}
    for n in ast.walk(tree):
        for key in ('name','id','arg','attr','asname'):
            if isinstance(getattr(n,key,None),str):
                setattr(n,key,names.setdefault(getattr(n,key),str(len(names))))
    return sha256(ast.dump(tree).encode()).hexdigest()


@dataclass(frozen=True)
class Manifest:
    source:str
    split:str
    generator:str
    truth:str
    appearance:str
    seed:int

    @classmethod
    def make(cls,source,split,implementation,truth,appearance,seed):
        require(source and implementation and truth and appearance and uint(seed))
        return cls(source,split,fingerprint(implementation),sha256(truth).hexdigest(),
                   sha256(appearance).hexdigest(),seed)

    @staticmethod
    def check(records,development=True):
        seen={}
        for r in records:
            require(r.split in (('train','dev') if development else ('train','dev','confirm')))
            require(r.source and uint(r.seed))
            for k in ('source','generator','truth','appearance','seed'):
                key=k,getattr(r,k)
                require(key[1] is not None and seen.setdefault(key,r.split)==r.split)
        return True
