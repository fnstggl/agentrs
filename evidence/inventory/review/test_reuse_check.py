"""Corrupt one cell in memory at a time."""
from copy import deepcopy
import unittest

if __package__:
    from . import reuse_check as t, safety_check as u
else:
    import reuse_check as t, safety_check as u


class Reuse(unittest.TestCase):
    def test_corrupt(self):
        key = 20,"return"
        data=t.records("reuse")[0][key]["related"]
        extended=t.records("extended")[0][key]["reuse"]
        safety=t.records("safety")[0][key]
        spec,flip=t.recipient(*key,True)
        prefix=t.paid(spec,flip)
        for path,value,msg in [
            (("data",0,1,0),0,"paid path"),
            (("fragments","intact",0,1),23,"donor"),
            (("trees","restore",2),0,"binding"),
            (("work","empty"),1024,"binding"),
            (("gold",),0,"held labels"),
            (("outputs","intact",0),"stale","delivery"),
            (("score","wrong"),1000,"delivery"),
            (("alternatives","first",0,1),1,"alternative donor"),
            (("outputs","edited_topology",1),[0,0],"deployment"),
        ]:
            post=msg in ("alternative donor","deployment")
            row=deepcopy(safety if post else data)
            cell=row
            for k in path[:-1]:
                cell=cell[k]
            cell[path[-1]]=value
            with self.subTest(path=path),self.assertRaisesRegex(ValueError,msg):
                if post:
                    u.check_safety(row,data,extended)
                else:
                    t.verify_arm(row,prefix,data["fragments"],spec,flip,t.tasks(20),t.Counter())


if __name__=="__main__":
    unittest.main()
