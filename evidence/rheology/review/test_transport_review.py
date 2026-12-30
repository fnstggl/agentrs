"""Deliberately corrupt one transport or deployment cell, leaving the archives untouched."""
from copy import deepcopy
import unittest

if __package__:
    from . import transport_review as t
else:
    import transport_review as t


class RecipientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows,sources,_=t.sources()
        cls.row=rows[0]
        cls.live=sources['study-live'][20,'snap']
        cls.conditional=sources['compress'][20,'snap']

    def test_donor_drift(self):
        donor=deepcopy(self.live)
        donor['specs']['live'][0][1]+=.5
        with self.assertRaisesRegex(ValueError,'donor freeze'):
            t.verify_case(self.row,donor,self.conditional)

    def test_transport(self):
        for path,value,issue in [
            (('labels',1),-1,'renamed sensor'),
            (('channel',2,0,5),-1,'renamed sensor'),
            (('trace',1,'i'),-1,'recipient acquisition'),
            (('paid',3,1),9999,'recipient acquisition'),
            (('charge',),-1,'measurements'),
            (('acquisition',),1,'acquisition work'),
            (('bill','live_intact','wire'),'[1000]','packet encoding'),
            (('bill','live_restore','bytes'),1,'packet encoding'),
            (('bill','conditional_wrong','words'),1,'binding work'),
            (('bill','conditional_guard','errors',1,0),-1,'guard'),
            (('specs','live_intact',1,1),0,'recipient fit'),
            (('results','outputs','conditional_restore',3,0),-1,'deployment'),
            (('results','score','live_delete'),-1,'endpoint'),
            (('results','aliases','live_restore'),'none','aliases'),
        ]:
            bad=deepcopy(self.row)
            item=bad
            for key in path[:-1]:
                item=item[key]
            item[path[-1]]=value
            with self.subTest(path=path),self.assertRaisesRegex(ValueError,issue):
                t.verify_case(bad,self.live,self.conditional)


if __name__=='__main__':
    unittest.main()
