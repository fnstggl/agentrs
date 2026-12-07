"""Agent-produced science: the claim format c6claim/1 and the independent tester (INTERFACE_CONTRACTS_v4 section 6;
rulings N4-N6, N14). Evaluator role only: verdicts are never returned to agents.

* ``claim``   - c6claim/1 words / symbols, CRC, typed validation with READ0, canonical duplicate key, evaluation.
* ``ledger``  - collection and commitment (hashes frozen before any test; DUPLICATE credit to the earliest).
* ``sources`` - unseen test cases: natural and shifted world banks, the constructed sampler (with ledger booking),
                the unseen-state filter, agent exclusion, the UNFALSIFIABLE range probe.
* ``scoring`` - log-score skill over the precondition-free base rate, calibration, reliability / ECE / Brier, BH.
* ``tester``  - verdict classes and the per-learner report; modes "e9" (constructed counts) and "learning" (N5).
* ``t5c``     - the natural-mode test (N19.5): episodes clustered by layout, CR2-type SE, INCONCLUSIVE rules.
"""
from .claim import Claim, Malformed, decode_symbols, decode_words, encode_words, make_claim, read0, words_to_symbols
from .ledger import ClaimLedger, LedgerError
from .scoring import Thresholds
from .sources import Sampler, WorldBank, remove_agents, trajectory_hashes
from .tester import VERDICTS, IsolationError, Tester

__all__ = ["Claim", "Malformed", "decode_symbols", "decode_words", "encode_words", "make_claim", "read0",
           "words_to_symbols", "ClaimLedger", "LedgerError", "Thresholds", "Sampler", "WorldBank", "remove_agents",
           "trajectory_hashes", "VERDICTS", "IsolationError", "Tester"]
