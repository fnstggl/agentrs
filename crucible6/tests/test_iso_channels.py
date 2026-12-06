"""E11.C4' (proposed E11/v4.1): channels between two jailed learners (different uids, own chroots).

Closed channels: the jailed receiver's observations do not vary at all, and the jail-disabled control decodes the
bits. The orchestrator alternates sender and receiver per bit, so neither machine load nor timing affects the
result. The channels are:
- POSIX and OFD record locks, with and without a high bit in the command (C6-ISO-7);
- flock;
- leases;
- access times of shared files;
- page-cache residency through mincore;
- host-wide task counts through sysinfo.

Residual channels are timing channels, measured as bandwidth and recorded without pass/fail:
- page-cache timing (shared read-only inodes between learners);
- the global pid counter;
- CPU contention on a shared core and on separate cores.

The learner root's base tree has its own inodes (reflink or copy), with access times frozen. Its files are no
longer the host's interpreter and site-packages inodes, which every host process used."""
import os

import pytest

from crucible6.iso import e11, fs
from crucible6.iso.launcher import Cluster

pytestmark = pytest.mark.skipif(not fs.available()[0], reason=f"the jail cannot run here: {fs.available()[1]}")
CORES = sorted(os.sched_getaffinity(0))[:8]            # the run's own CPUs


@pytest.fixture(scope="module")
def channels():
    if len(CORES) < 2:
        pytest.skip("needs two cores")
    import json
    d = json.loads(json.dumps(e11.channels_v4(CORES), default=str))        # as `check` reads it from the raw file
    return d, e11.check_c4_channels(d)


@pytest.mark.parametrize("name", e11.C4_CLOSED)
def test_closed_channel(channels, name):
    d, r = channels
    row = r["closed"][name]
    assert row["jailed_constant"], (name, row, d["jailed"][name]["rx"])
    assert row["control_decodes"], (name, row, d["jail_disabled"][name]["rx"])


def test_identities_and_residuals_are_recorded(channels):
    d, r = channels
    assert r["identities_distinct"] and r["pass"]
    for name in e11.C4_RESIDUAL:
        for side in ("jailed", "jail_disabled"):
            row = r["residual"][name][side]
            assert 0.0 <= row["ber"] <= 1.0 and row["capacity_bits_per_s"] >= 0, (name, side, row)


def test_the_learner_root_shares_no_inode_with_the_host():
    with Cluster(cores=CORES[:1]) as c:
        h = c.start_learner(code_dirs=[e11.attack_dir()])
        real = os.path.realpath(os.path.join(os.path.dirname(os.path.realpath(os.__file__)), "os.py"))
        inside, outside = os.stat(h.chroot + real), os.stat(real)
        assert (inside.st_dev, inside.st_ino) != (outside.st_dev, outside.st_ino)
        assert int(inside.st_atime) == fs.ATIME_FROZEN
