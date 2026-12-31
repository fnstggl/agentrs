"""Falsifiers on invented data, using no pilot replies."""
import unittest
if __package__:
    from . import late_read as reader
else:
    import late_read as reader


class Branches(unittest.TestCase):
    def setUp(self):
        self.x = reader.sensor.OPENING+[[i]+12*[0] for i in range(30)]

    def test_access(self):
        late = reader.fork(self.x,'late')
        cross = reader.fork(self.x,'cross')
        twin = reader.fork(self.x,'repeated')
        self.assertEqual(late[:24],twin[:24])
        self.assertEqual(cross[:24],twin[:24])
        self.assertEqual(late[24:],self.x[16:24])
        self.x[24:] = [None]*8
        self.assertEqual(late,reader.fork(self.x,'late'))
        self.x[16:24] = [None]*8
        self.assertEqual(cross,reader.fork(self.x,'cross'))

    def test_unseen_direction(self):
        known = reader.fork(self.x,'cross')
        for i,word in enumerate(known):
            reader.sensor.word(word,12,i)
        response = reader.sensor.predict(dict(kind='key',direction=2),known)
        constant = dict(kind='flat')
        program = dict(spec=constant,raw=reader.w.encode(constant).decode())
        self.assertIsNone(reader.evidence(known[:24],-response[:24],program))
        self.assertEqual(reader.evidence(known,-response,program),25)

    def test_revision(self):
        model = dict(kind='flat')
        record = dict(log=dict(choice='unchanged',first=None),spec=model)
        reader.decision(record,record,True,None,(None,None))
        with self.assertRaisesRegex(ValueError,'revision'):
            reader.decision(record,record,True,25,(dict(kind='key',direction=2),None))


if __name__=='__main__':
    unittest.main()
