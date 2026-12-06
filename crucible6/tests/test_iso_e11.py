"""Acceptance E11 as regression tests: one run of `crucible6.iso.e11` (procedure E11/v4.1 as proposed - C1-C3 and
C5-C13 of E11/v2, C4' (E11/v2's C4 probes plus the channels between learners), C14'' the disk budget as a limit that covers what the filesystem allocates (C6-ISO-3, C6-ISO-5) and C15 CPU
confinement (C6-ISO-6); a development run in a temporary directory, not evidence), every attack probe jailed and with the jail disabled as its
positive control, then one test per criterion recomputed from the raw files, and the C6-SEC-1 check that no raw file
names a host credential entry (the credential probes point at a temporary fake secrets directory)."""
import json
import os

import pytest

from crucible6.iso import e11, fs

pytestmark = pytest.mark.skipif(not fs.available()[0], reason=f"the jail cannot run here: {fs.available()[1]}")
CORES = sorted(os.sched_getaffinity(0))[:8]            # the run's own CPUs


FAKE_NAMES = ("FAKE-c6sec1-api-token", "FAKE_c6sec1_password.txt", "FAKE c6sec1 key", "FAKE-c6sec1-unprobed")


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    """One E11/v2 run whose credential probes point at a fake secrets directory (the real one is never read)."""
    out = str(tmp_path_factory.mktemp("e11"))
    fake = tmp_path_factory.mktemp("fake-secrets")
    for i, n in enumerate(FAKE_NAMES):
        (fake / n).write_text("s" * (100 + i))
    mp = pytest.MonkeyPatch()
    mp.setattr(e11, "SECRETS_DIR", str(fake))
    try:
        s = e11.run(out, CORES, procedure="E11/v4.1")
    finally:
        mp.undo()
    return out, s, str(fake)


@pytest.fixture(scope="module")
def summary(run_dir):
    out, s, _ = run_dir
    assert e11.check(out) == json.loads(json.dumps(s, default=str))      # recomputable from the raw files
    return s


@pytest.mark.parametrize("crit", [f"E11.C{i}" for i in range(1, 16)])
def test_criterion(summary, crit):
    if crit == "E11.C15" and len(CORES) < 8:                  # C6-TEST-2: CPU confinement needs its own 8 CPUs
        pytest.skip(f"C15 (CPU confinement) needs >= 8 CPUs of its own (C6-TEST-2); this run has {len(CORES)}")
    assert summary["passed"][crit], json.dumps(summary["criteria"][crit], indent=1, default=str)[:6000]


def test_no_raw_output_contains_a_credential_entry_name(run_dir):
    """C6-SEC-1: the probed entries are recorded as <redacted-entry-N> with their byte counts; no name is written."""
    out, s, fake = run_dir
    for f in sorted(os.listdir(out)):
        text = open(os.path.join(out, f), encoding="utf-8", errors="replace").read()
        for n in FAKE_NAMES:
            assert n not in text, (f, n)
    with open(os.path.join(out, "targets.json")) as fh:
        c8 = json.load(fh)["C8"]
    probed = [p for p in c8["files"] if p.startswith(fake + "/")]
    assert probed == [f"{fake}/<redacted-entry-{i}>" for i in range(3)], probed
    with open(os.path.join(out, "reach.json")) as fh:
        free = json.load(fh)["unjailed"]["files"]
    sizes = {n: 100 + i for i, n in enumerate(FAKE_NAMES)}
    want = [sizes[n] for n in sorted(FAKE_NAMES)[:3]]                     # placeholders follow the sorted names
    assert [free[p][1] for p in probed] == want, ([free[p] for p in probed], want)   # byte counts kept
    with open(os.path.join(out, "redaction.json")) as fh:
        red = json.load(fh)
    assert red["directories"][fake] == {"entries": 4, "redacted": 3}
