import json,sys,subprocess,unittest
from lab.graph import Program

def latch():
    return dict(initial=[0],nodes=[['read',0],['input'],['compare',0,1],
        ['constant',1],['select',2,3,1],['write',0,1]],out=4)


class Engine(unittest.TestCase):
    def test_clean(self):
        a=Program(latch())
        self.assertEqual(a.run([0,1,0,0]),[1,1,0,1])
        request=json.dumps([a.dump(),[0,1,0,0]])
        p=subprocess.check_output([sys.executable,'-I','-S','lab/graph.py'],input=request,text=True)
        self.assertEqual(json.loads(p),[1,1,0,1])
        # No state leaks between runs. Include bounded composition.
        b=Program(dict(initial=[],nodes=[['input'],['repeat',0,2,1,3],
            ['gather',0,[1,0]],['combine',1,2],['affine',3,1,-2]],out=4))
        self.assertEqual(b.run([0,1]),[6,13])

    def test_rejection(self):
        for op in (['combine',1,1],['read',1],['compare',0,2],
                   ['select',0,0,1],['gather',0,[]],['repeat',0,2,1,500],
                   ['constant',True],['file','x'],['call',0],['write',0,0]):
            obj=latch()
            obj['nodes'][1]=op
            with self.assertRaises(ValueError):
                Program(obj)
        with self.assertRaises(ValueError):
            Program(dict(latch(),metadata='secret'))
        with self.assertRaises(ValueError):
            Program(dict(initial=[],nodes=[['input'],['gather',0,[1]]],out=1)).run([-1])
