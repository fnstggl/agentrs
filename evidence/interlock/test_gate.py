import unittest
from .gate import *


class Gate(unittest.TestCase):
    def test_identity_not_competitor(self):
        self.assertNotIn('identity', COMPETITORS)
        self.assertIn('pooled', COMPETITORS)
        self.assertEqual(evaluate(*fixture()), 'independent review required')

    def test_mutations(self):
        for mutation in ('tie16','tie32','replay','drop','extra','duplicate','legacy',
                         'rename','retention','leak','weight','missing','stale','replicate'):
            with self.subTest(mutation=mutation):
                m,r = fixture()
                if mutation.startswith('tie'):
                    for panel in r:
                        panel['blocks'][0]['latch'][mutation[-2:]]['pooled'] = 1.
                elif mutation=='replay':
                    r[0]['blocks'][0]['latch']['16']['identity']=0.
                elif mutation=='drop':
                    del m['arms']['pooled']
                elif mutation=='extra':
                    r[0]['blocks'][0]['work']['live']=101
                elif mutation=='duplicate':
                    r[0]['blocks'].append(r[0]['blocks'][0])
                elif mutation=='legacy':
                    m['protocol']='G2'
                elif mutation=='rename':
                    m['arms']['pooled']='identity'
                elif mutation=='retention':
                    m['claim']='retention'
                elif mutation=='leak':
                    r[0]['blocks'][0]['reuse']['latch']['donor_rows']=1
                elif mutation=='weight':
                    m['margin']=0.
                elif mutation=='missing':
                    del r[0]['blocks'][0]['latch']['32']['rebuild']
                elif mutation=='stale':
                    r[0]['manifest']=''
                elif mutation=='replicate':
                    r[1]=r[0]
                with self.assertRaises(ValueError):
                    evaluate(m,r)
