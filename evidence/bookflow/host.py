"""Evaluator-only, single-tape event oracle using private in-memory SQLite."""
import sqlite3
from threading import local


# Number of key selectors, then flag selectors. Flag zero is the current bit.
_ROLES = {'keep': (0, 0), 'invert': (0, 0), 'wire': (0, 1),
          'status': (4, 3), 'balance': (5, 4)}

_SCHEMA = """
CREATE TABLE events (
    seq INTEGER PRIMARY KEY,
    link_from INTEGER NOT NULL,
    link_to INTEGER NOT NULL,
    account INTEGER NOT NULL,
    reset_key INTEGER,
    enables_link INTEGER NOT NULL,
    marked INTEGER NOT NULL,
    plus INTEGER NOT NULL,
    minus INTEGER
)
"""
_INSERT = """
INSERT INTO events (link_from, link_to, account, reset_key, enables_link, marked, plus, minus)
VALUES (?, ?, ?, ?, ?, ?, ?, ?)
"""
_LINK = """
SELECT link_to FROM events
WHERE enables_link = 1 AND link_from = ?
ORDER BY seq DESC LIMIT 1
"""
_STATUS = """
SELECT plus FROM events
WHERE marked = 1 AND account = ?
ORDER BY seq DESC LIMIT 1
"""
_BALANCE = """
SELECT CASE WHEN SUM(plus - minus) > 0 THEN 1 ELSE 0 END
FROM events
WHERE account = ?1 AND seq >= COALESCE(
    (SELECT MAX(seq) FROM events WHERE marked = 1 AND reset_key = ?1), 0
)
"""
_local = local()


def _database():
    if not hasattr(_local, 'db'):
        db = sqlite3.connect(':memory:', isolation_level=None, cached_statements=8)
        db.execute(_SCHEMA)
        _local.db = db
    return _local.db


def _validate(spec, tape):
    if (type(spec) not in (tuple, list) or not spec or
            type(spec[0]) is not str or spec[0] not in _ROLES):
        raise ValueError('invalid rule')
    nk, nf = _ROLES[spec[0]]
    if len(spec) != 1 + nk + nf:
        raise ValueError('wrong number of selectors')
    keys, flags = spec[1:1 + nk], spec[1 + nk:]
    if (any(type(v) is not int or not 0 <= v < 8 for v in keys) or
            any(type(v) is not int or not 1 <= v < 8 for v in flags) or
            len(set(keys)) != nk or len(set(flags)) != nf):
        raise ValueError('invalid or repeated selector')
    if type(tape) is not list or not 1 <= len(tape) <= 24:
        raise ValueError('expected a list of 1 to 24 rows')
    for row in tape:
        if type(row) is not list or len(row) != 16:
            raise ValueError('expected a row of 16 integers')
        if any(type(v) is not int or v < 0 or v > (3 if j < 8 else 1)
               for j, v in enumerate(row)):
            raise ValueError('invalid key or flag')
    return keys, flags


def answer(spec, tape):
    """Return a list of bits. Invalid rules or rows raise ValueError."""
    keys, flags = _validate(spec, tape)
    tag = spec[0]
    if tag == 'wire':
        return [row[8 + flags[0]] for row in tape]
    if tag in ('keep', 'invert'):
        return [row[8] ^ int(tag == 'invert') for row in tape]

    q, p, a, b = keys[:4]
    f, g, w = [8 + j for j in flags[:3]]
    balance = tag == 'balance'
    db = _database()
    cursor = db.cursor()
    output = []
    cursor.execute('BEGIN')
    try:
        for row in tape:
            # Both reads see only the completed prefix, including for self-links.
            link = cursor.execute(_LINK, (row[q],)).fetchone()
            key = row[q] if link is None else link[0]
            found = cursor.execute(_BALANCE if balance else _STATUS, (key,)).fetchone()
            output.append(row[8] ^ (0 if found is None else found[0]))
            cursor.execute(_INSERT, (row[p], row[a], row[b],
                                     row[keys[4]] if balance else None,
                                     row[f], row[g], row[w],
                                     row[8 + flags[3]] if balance else None))
    finally:
        # Roll back all rows on success or exception. Only the schema is reused.
        db.rollback()
        cursor.close()
    return output
