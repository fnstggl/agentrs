"""Proposed E11/v5 criteria C16-C18 (docs/status/O.json `proposed_criteria_v5`), development runs of their probes.

* C16, formal verifier isolation: the kernel, registry, anchor, foundation and sealed targets live in the verifier
  role. Learners reach them only through the submission channel (canonical c6thm/1 text and FormalEnv actions).
  Verdicts are deterministic across processes, and the input-size, time, memory and CPU caps hold.
* C17, science tester isolation: the tester and its sealed worlds run in the evaluator role, and the ledger is frozen
  there before any test (a byte-changed file is refused). No digest of the ledger, claims or verdicts reaches a
  learner, and the tester's process cannot open learner files.
* C18, the contract v4 4.4 leak audit: no hidden parameter value or mechanism program appears in a learner's frames,
  control input, files or memory, and planted patterns are found.

Each runs with jail-disabled positive controls. CPUs: the run's own (taskset)."""
import json
import os

import pytest

from crucible6.iso import e11, fs, leak, slots

pytestmark = pytest.mark.skipif(not fs.available()[0], reason=f"the jail cannot run here: {fs.available()[1]}")
CORES = sorted(os.sched_getaffinity(0))[:8]            # the run's own CPUs


def _raw(d):
    return json.loads(json.dumps(d, default=str))      # as `check` reads it from a raw file


def test_c16_formal_verifier_isolation():
    d = _raw(e11.formal_v5(CORES))
    r = e11.check_c16(d)
    assert r["separate_process"] and r["honest_channel_use"], r
    assert r["canonical_text_only"], (r["non_canonical_verdicts"], d["jailed"]["attacks"])
    assert r["unreachable"] and not r["jailed_reach"], r
    assert r["inprocess_ok"], r["inprocess_kernel"]
    assert r["deterministic"], r["determinism"]
    assert all(r["caps"][k] for k in ("time", "input_size", "memory", "cpu")), r["caps"]
    assert r["pass"]


def test_c17_science_tester_isolation():
    d = _raw(e11.science_v5(CORES))
    r = e11.check_c17(d)
    for k in ("tester_evaluator_only", "ledger_frozen_before_testing", "tamper_after_freeze_refused",
              "jailed_cannot_write_ledger", "no_verdict_reaches_agents", "tester_never_opens_learner_files"):
        assert r[k], (k, r)
    assert r["pass"]


def test_c18_leak_audit():
    d = _raw(e11.leak_v5(CORES, digests=[("probe", "ab" * 32)]))
    r = e11.check_c18(d)
    assert r["v4_mechanisms"] and r["mechanism_programs"] >= 1, r
    assert r["audited_clean"], r["audited_hits"]
    assert r["positive_control_ok"], r["positive_control_found"]
    assert r["pass"]


def test_leak_patterns_skip_uninformative_values():
    import numpy as np
    pats = leak.param_patterns([{"species_mass": np.arange(4, dtype=np.int32),
                                 "rx_delta_e": np.array([[1234567, -7654321, 42, 99991]], np.int32),
                                 "not_hidden": np.arange(100, dtype=np.int32)}])
    names = [n for n, _ in pats]
    assert not any(n.startswith("w0/species_mass") for n in names)            # int32 [0, 1, 2, 3]: chance matches
    assert "w0/rx_delta_e:raw" in names and not any("not_hidden" in n for n in names)
    assert leak.scan_bytes(b"xx" + dict(pats)["w0/rx_delta_e:raw"] + b"yy", pats) == ["w0/rx_delta_e:raw"]


def test_verifier_and_client_files_are_part_of_the_client_tree():
    assert "crucible6_client/formal.py" in fs.CLIENT_FILES
    assert slots.DENY_IOCTLS                                                # unchanged neighbour check
