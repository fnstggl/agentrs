"""A black-box planning problem using a real SQLite query optimizer.

One source, many independently drawn in-memory databases. This measures
transfer into one software system, not across different engines or versions.
The data and queries are synthetic. The responses come from SQLite itself.
They describe its chosen plans, not actual query latency or result quality.

An action is a query. Six switches include or omit equality predicates. Two
select one of four sort keys. A task-specific signed permutation disguises the
switch positions. A hidden indexing scheme can make some predicates useful
only together. The number of rows, column cardinalities, sort keys, index
widths, column order and existence of a second partial index vary by task.
Output codes independently scramble the two observed plan properties:
whether SQLite chose SEARCH and whether it used a temporary sort.

Only make() belongs on the host. Give the learner descriptors and replies
to purchased actions only. Use fresh seeds after freezing the learner. Record
sqlite3.sqlite_version with results. SQLite's plan text and choices may vary.
The only database is an ephemeral :memory: database. No external input.
"""
from contextlib import closing
import sqlite3

import numpy as np


def _outcome(db, query):
    details = [row[3].upper() for row in db.execute("EXPLAIN QUERY PLAN " + query)]
    search = any(s.startswith("SEARCH ") for s in details)
    scan = any(s.startswith("SCAN ") for s in details)
    if search == scan:
        raise RuntimeError(f"unrecognized single-table plan in SQLite {sqlite3.sqlite_version}")
    sort = any("TEMP B-TREE" in s and "ORDER BY" in s for s in details)
    return int(search) + 2 * int(sort)


def _query(bits, sort_keys):
    clause = " AND ".join(f"c{i}=1" for i in range(6) if bits[i])
    order = sort_keys[int(bits[6]) + 2 * int(bits[7])]
    return "SELECT payload FROM events" + (" WHERE " + clause if clause else "") + f" ORDER BY c{order}"


def _populate(db, rng):
    db.execute("PRAGMA temp_store=MEMORY")
    db.execute("PRAGMA journal_mode=MEMORY")
    db.execute("CREATE TABLE events (" + ", ".join(f"c{i} INTEGER" for i in range(6)) + ", payload INTEGER)")
    size = int(rng.choice([96, 192, 384]))
    cardinality = rng.choice([2, 4, 8, 16], size=6)
    rows = rng.integers(0, cardinality, size=(size, 6))
    db.executemany("INSERT INTO events VALUES(?,?,?,?,?,?,?)",
                   np.column_stack([rows, np.arange(size)]).tolist())
    for j in range(1 + int(rng.integers(2))):
        cols = rng.permutation(6)
        width = int(rng.integers(1, 5))
        index = ", ".join(f"c{c}" for c in cols[:width])
        partial = f" WHERE c{cols[-1]}=1" if j else ""
        db.execute(f"CREATE INDEX i{j} ON events ({index}){partial}")
    db.execute("ANALYZE")


def make(seed: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return host X[n,32,8] float32 and Y[n,32] int64 in {0,1,2,3}."""
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer")
    X = np.empty((n, 32, 8), dtype=np.float32)
    Y = np.empty((n, 32), dtype=np.int64)
    for i, stream in enumerate(np.random.SeedSequence(seed).spawn(n)):
        design, schema, naming = map(np.random.default_rng, stream.spawn(3))
        # Draw the complete action panel before consulting the optimizer.
        ids = design.choice(256, 32, replace=False)
        bits = (ids[:, None] >> np.arange(8)) & 1
        X[i] = (2 * bits[:, design.permutation(8)] - 1) * design.choice([-1, 1], 8)
        sort_keys = schema.permutation(6)[:4]
        codes = naming.permutation(4)
        with closing(sqlite3.connect(":memory:", cached_statements=0)) as db:
            _populate(db, schema)
            Y[i] = [codes[_outcome(db, _query(b, sort_keys))] for b in bits]
    return X, Y
