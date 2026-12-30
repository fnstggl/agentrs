"""Adversarial mutations to one return row. No data-file writes."""
from copy import deepcopy
import unittest

if __package__:
    from . import optimal_check as c
else:
    import optimal_check as c


class Audit(unittest.TestCase):
    def test_corrupt(self):
        key=24,"return"
        item,source,extra=[c.read(name)[0][key] for name in ("optimal","rows","extended")]
        for path,change,error in [
            (("latent",),1,"stage"),
            (("nodes",),1,"stage"),
            (("outputs","16",0),"bad","graph or prediction"),
            (("outputs","16",1),[1,0],"graph or prediction"),
            (("outputs","16",2),1,"graph or prediction"),
            (("outputs","16",3),1,"graph or prediction"),
            (("score","16"),1,"score"),
            (("expected","optimal"),.001,"objective"),
            (("expected","strong32"),-.001,"objective"),
        ]:
            modified=deepcopy(item)
            arms=modified["arms"]
            modified["arms"]={p:arms[p] for p in ("shared","blind","local")}
            cell=arms["shared"]["32"]
            for k in path[:-1]:
                cell=cell[k]
            k=path[-1]
            cell[k]=change if isinstance(change,(list,str)) else cell[k]+change
            with self.subTest(path=path),self.assertRaisesRegex(ValueError,error):
                list(c.verify_case(key[0],modified,source,extra))


if __name__=="__main__":
    unittest.main()
