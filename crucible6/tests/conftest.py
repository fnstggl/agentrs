"""Suite-wide test hooks (lead, C6-TEST-2).

C6-TEST-2: a long-lived pytest-xdist worker accumulates XLA CPU executables. Each distinct compilation maps about six
memory regions (measured: 600 distinct jitted functions took a process from 271 to 3,919 maps). The host's
vm.max_map_count is 65,530 and cannot be changed inside this container. A worker that reaches it aborts inside
`backend_compile_and_load` ("Fatal Python error: Aborted"; LLVM "unable to allocate section memory").

`jax.clear_caches()` releases those mappings even while the jitted functions stay referenced (measured: 3,919 -> 337),
and the functions keep working (they recompile on the next call). This hook runs after each TEST and clears the caches
only when the worker's map count is high, so typical tests pay no recompilation.

It was per MODULE until D6-113: test_phase2_pilot.py alone adds about 47,500 maps (its largest test about 8,600), so a
worker entering it below the threshold could still reach the limit inside the module (suite at de8aa5583, worker gw1).
Per test, a worker stays below about threshold + 8,600. No test relies on compiled code carried over from another test.
"""
import os
import sys

import pytest

_MAPS_CLEAR_THRESHOLD = int(os.environ.get("C6_TEST_MAPS_CLEAR_THRESHOLD", "30000"))


def _map_count() -> int:
    try:
        with open(f"/proc/{os.getpid()}/maps") as fh:
            return sum(1 for _ in fh)
    except OSError:
        return 0


@pytest.fixture(autouse=True)
def _bound_xla_memory_maps():
    yield
    jax = sys.modules.get("jax")          # never import jax for modules that did not
    if jax is not None and _map_count() > _MAPS_CLEAR_THRESHOLD:
        jax.clear_caches()
