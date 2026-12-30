"""Incremental conjunction of disjunctive observations.

Each observation supplies allowed rows of arbitrary categorical assignments.
A proposed graph can alias variable identities. A row with incompatible
values after aliasing must be rejected as a whole. Keep every other row.
"""
from collections import Counter

class Exhausted(RuntimeError):
    pass

class Relations:
    def __init__(self):
        self.factors=[]
        self.cache={}
        self.revision=0
    def append(self,variables,options):
        variables=tuple(variables)
        rows=tuple(dict.fromkeys(tuple(row) for row in options))
        if not rows or any(len(v)!=len(variables) for v in rows):
            raise ValueError('no valid observation')
        self.factors.append((variables,rows))
        self.revision+=1
    def projected(self,projection,counts,limit):
        # Value-semantic keys. Sharing depends on the actual variable mapping,
        # never the caller's name for an edit.
        out=[]
        for index,(variables,rows) in enumerate(self.factors):
            keys=tuple(map(projection,variables))
            cachekey=(index,keys)
            if cachekey not in self.cache:
                alternatives={}
                for values in rows:
                    counts['row_checks']+=1
                    if counts['row_checks']>limit:
                        raise Exhausted('projection work limit')
                    assign={}
                    if all(assign.setdefault(k,v)==v for k,v in zip(keys,values)):
                        alternatives[tuple(assign.items())]=None
                if len(self.cache)>=4096:
                    self.cache.pop(next(iter(self.cache)))
                self.cache[cachekey]=tuple(alternatives)
            else:
                counts['reuse']+=1
            if not self.cache[cachekey]:
                return None
            out.append(self.cache[cachekey])
        return sorted(out,key=len)
    def search(self,projection,counts,limit=100000):
        revision=self.revision
        factors=self.projected(projection,counts,limit)
        if factors is None:
            return
        def join(i,s):
            if self.revision!=revision:
                raise RuntimeError('new evidence during search')
            if i==len(factors):
                yield s
                return
            for row in factors[i]:
                counts['join_attempts']+=1
                if counts['join_attempts']>limit:
                    raise Exhausted('join work limit')
                if all(s.get(k,v)==v for k,v in row):
                    yield from join(i+1,s|dict(row))
                else:
                    counts['rejected_rows']+=1
        yield from join(0,{})
