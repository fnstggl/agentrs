import os

import pytest
import torch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
if torch.cuda.is_available():
    from swm2.v3gpu import records
    records.cap(4)


@pytest.fixture(autouse=True)
def exact():
    """Sums over repeated places are otherwise added in any order on the card."""
    from swm2.v3gpu import episode
    torch.use_deterministic_algorithms(True, warn_only=True)
    episode.LOW = False
    yield
    episode.LOW = True
    torch.use_deterministic_algorithms(False)
