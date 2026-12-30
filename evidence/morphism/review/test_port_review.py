"""Break checks for the transfer wire and matching behavior."""
from copy import deepcopy
import unittest
if __package__:
    from . import port_review as a
else:
    import port_review as a


class Wire(unittest.TestCase):
    def test_variable_binding(self):
        first = [['state',1,1,0,2,3,4,5,'end'],['edge',6,0,2,'end'],['edge',3,2,6,'end']]
        other = [['state',0,2,1,3,4,5,6,'end'],['edge',7,3,1,'end'],['edge',4,0,7,'end']]
        code = a.wire(6,first)
        self.assertEqual(code,bytes([2,0,9,1,9,1,1,2,9]))
        self.assertEqual(a.wire(7,other),code)
        self.assertTrue(a.unifies(7,code,other))
        alias = deepcopy(other)
        alias[2][1] = 1
        self.assertFalse(a.unifies(7,code,alias))
        self.assertEqual(a.wire(7,alias)[::3],code[::3])
        self.assertFalse(a.unifies(7,a.wrong(code),other))
        self.assertFalse(a.unifies(7,code,other[:2]))

    def test_empty(self):
        empty = a.wire(8,[])
        self.assertEqual(empty,bytes(9))
        self.assertEqual(a.wrong(empty),empty)
        self.assertTrue(a.unifies(6,empty,[]))
        self.assertFalse(a.unifies(6,None,[]))
        self.assertFalse(a.unifies(6,bytes([1,9,0])+bytes(6),[['edge',6,1,0,'end']]))
        with self.assertRaisesRegex(ValueError,'length'):
            a.unifies(6,b'',[])

    def test_misleading(self):
        codes = {(0,'compound'):b'\1'+bytes(8),(0,'nested'):b'\2'+bytes(8),
                 (0,'keep'):bytes(9),(1,'keep'):bytes(9)}
        gifts = a.letters(0,'keep',codes)
        self.assertEqual(gifts['misleading'],codes[0,'nested'])
        self.assertEqual(gifts['intact'],gifts['wrong'])
        self.assertEqual(gifts['intact'],gifts['restored'])
        self.assertIsNone(gifts['deleted'])

    def test_donor(self):
        source = a.read('panel-0')[0]
        donor = a.read('probe-0-active')[0]
        code,stats = a.provenance(donor,source)
        self.assertEqual(len(code),9)
        self.assertGreater(stats['donor_shared'],0)
        for field,value,error in [
            ('buyer','zero','donor'),
            ('paid','x','donor data'),
            ('bills.live.choice.script',[],'donor export'),
            ('bills.live.steps',0,'donor export charge')]:
            changed = deepcopy(donor)
            obj = changed
            *steps,k = field.split('.')
            for step in steps:
                obj = obj[step]
            obj[k] = value
            with self.subTest(name=field),self.assertRaisesRegex(ValueError,error):
                a.provenance(changed,source)

    def test_recipient(self):
        row = a.read('transfer')[0]
        base,paid = row['base'],row['paid']
        model = a.checkpoint(0)
        items,free,bill = a.local(base,paid,model)
        self.assertEqual(bill['start'],row['bill']['start'])
        gifts = {k:None if route['code'] is None else bytes.fromhex(route['code'])
                 for k,route in row['routes'].items()}
        graphs,trial = a.routes(row,items,free,gifts,base,paid)
        self.assertEqual(graphs['restored'],row['graphs']['intact'])
        self.assertEqual(len(trial[1]['code']),6)
        changed = deepcopy(row)
        changed['routes']['restored']['vote']['best'] += 1
        with self.assertRaisesRegex(ValueError,'binding restored'):
            a.routes(changed,items,free,gifts,base,paid)
        changed = deepcopy(row)
        changed['routes']['misleading']['matched'] += 1
        with self.assertRaisesRegex(ValueError,'binding misleading'):
            a.routes(changed,items,free,gifts,base,paid)


if __name__=='__main__':
    unittest.main()
