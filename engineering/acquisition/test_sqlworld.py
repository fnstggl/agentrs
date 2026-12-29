from contextlib import closing
import sqlite3
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import sqlworld
else:
    import sqlworld


class SQLTest(unittest.TestCase):
    def test_shape_and_seed(self):
        x, y = sqlworld.make(1381, 32)
        self.assertEqual((x.shape, y.shape), ((32, 32, 8), (32, 32)))
        self.assertEqual((x.dtype, y.dtype), (np.float32, np.int64))
        self.assertTrue((np.abs(x) == 1).all())
        self.assertTrue(((y >= 0) & (y < 4)).all())
        self.assertTrue(all(np.unique(a, axis=0).shape[0] == 32 for a in x))
        self.assertTrue(all(len(np.unique(b)) > 1 for b in y))
        x2, y2 = sqlworld.make(1381, 2)
        np.testing.assert_array_equal(x2, x[:2])
        np.testing.assert_array_equal(y2, y[:2])

    def test_real_plans(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE TABLE events(c0 INTEGER, c1 INTEGER, payload INTEGER)")
            db.execute("CREATE INDEX i ON events(c0)")
            for search in (0, 1):
                for sort in (0, 1):
                    where = " WHERE c0=1" if search else ""
                    query = "SELECT payload FROM events" + where + f" ORDER BY c{sort}"
                    self.assertEqual(sqlworld._outcome(db, query), search + 2 * sort)

    def test_no_plan_dependent_sampling(self):
        x, _ = sqlworld.make(32, 3)
        queries = []
        def fixed_plan(db, query):
            self.assertEqual(list(db.execute("PRAGMA database_list"))[0][2], "")
            queries.append(query)
            return 2
        with patch.object(sqlworld, "_outcome", fixed_plan):
            same, flat = sqlworld.make(32, 3)
        np.testing.assert_array_equal(x, same)
        self.assertEqual(len(queries), 96)
        for i in range(3):
            self.assertEqual(len(set(queries[i*32:(i+1)*32])), 32)
            self.assertEqual(len(np.unique(flat[i])), 1)


if __name__ == "__main__":
    unittest.main()
