"""Scientific evaluation and acceptance (workstream N; INTERFACE_CONTRACTS section 7, MASTER_SPEC Parts 18-19, 23).

* ``evalx.stats``: paired bootstrap CI, one-sided bootstrap p, Holm correction, Wilson intervals (ported from C5).
* ``evalx.registry``: validate experiment-registry entries; append results without touching registered criteria.
* ``evalx.accept``: ``python -m crucible6.evalx.accept <ID>`` runs a preregistered engineering-acceptance procedure
  (``proc_e1``, ``proc_e2``, ``proc_e6``, ``proc_e10``, ``proc_e12``; definitions in crucible6/evidence/PROCEDURES.md)
  and writes checksummed raw outputs plus a committed evidence record.
* Support: ``invariants`` (E2 transition checker + fault injection), ``structure`` (E6 law-structure fingerprints),
  ``policies`` (deterministic test controllers), ``worlds`` (configs, seed ranges, parallel generation),
  ``provenance`` (commit, hardware, versions, checksums).

Importing ``crucible6.evalx`` imports nothing heavy (no JAX); submodules are imported on use.
"""
