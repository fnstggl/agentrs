"""R-E11v5-3 (docs/reviews/M4_E11v5_REVIEW.md): learner-authored claims must never abort the claim intake. A
type-correct program longer than the contract's 32 words (the reviewer's LT followed by ~900 NOT, and deeper
variants) is MALFORMED before decoding; size / depth are iterative; ClaimLedger.add and the evaluator's
science_freeze isolate every per-claim failure, so the other claims are frozen and tested as usual."""
import pytest

from crucible6.evalx.science import ClaimLedger, Malformed, decode_words, encode_words, make_claim
from crucible6.evalx.science import claim as cl
from crucible6.law import lang as L

K = 6
W = cl.word
C = lambda v: W(L.CONST, v)                                     # noqa: E731
R = lambda j: W(L.READ, j)                                      # noqa: E731
GOOD = encode_words(make_claim([C(40), R(0), W(L.LT)], [R(0)], 0, 100, 1, 512))


def nots(n: int, where: str = "pre") -> list:
    """The reviewer's construction: valid magic and CRC, a type-correct program LT(CONST, CONST) + n x NOT."""
    prog = [C(1), C(2), W(L.LT)] + [W(L.NOT)] * n
    if where == "pre":
        return encode_words(cl.Claim(tuple(prog), (R(0),), 0, 9, 1, 512, 0))
    deep_obs = [R(0)] + [C(1), W(L.ADD)] * n
    return encode_words(cl.Claim((C(1), C(2), W(L.LT)), tuple(deep_obs), 0, 9, 1, 512, 0))


@pytest.mark.parametrize("n", [900, 2_000, 10_000, 200_000])
def test_reviewer_construction_and_deeper_variants_are_malformed(n):
    m = decode_words(nots(n), K)
    assert isinstance(m, Malformed) and "words > 32" in m.reason
    led = ClaimLedger(K)
    e = led.add("mallory", 1, words=nots(n))
    assert e["status"] == "MALFORMED" and e["sha256"]


@pytest.mark.parametrize("n", [900, 50_000])
def test_deep_obs_program_is_malformed(n):
    m = decode_words(nots(n, "obs"), K)
    assert isinstance(m, Malformed) and m.reason.startswith("obs:")


def test_within_the_word_limit_depth_is_checked_iteratively():
    m = decode_words(nots(29), K)                                # 32 words, depth 31
    assert isinstance(m, Malformed) and "depth 31 > 8" in m.reason
    assert not isinstance(decode_words(nots(5), K), Malformed)  # depth 7 is fine
    t = ((L.CONST, 1, ()))
    for _ in range(100_000):                                     # far beyond the recursion limit
        t = (L.NOT, 0, (t,))
    assert cl.tree_size_depth(t) == (100_001, 100_001)


def test_length_fields_beyond_the_limit_are_rejected_before_slicing():
    w = list(GOOD)
    w[6] = 0xFFFFFFFF                                           # n_pre
    w[-1] = cl.crc32_words(w[:-1])
    assert "words > 32" in decode_words(w, K).reason


def test_one_bad_claim_does_not_stop_the_freeze():
    led = ClaimLedger(K)
    led.add("alice", 1, words=GOOD)
    led.add("mallory", 2, words=nots(900))
    led.add("mallory", 3, words=["not", "ints"])
    led.add("mallory", 4, symbols=[1, 2, "x"])
    led.add("mallory", 5, words=None)
    led.add("bob", 6, words=encode_words(make_claim([C(50), R(0), W(L.LT)], [R(0)], 0, 100, 1, 512)))
    man = led.freeze()
    st = [(r["author"], r["status"]) for r in man["claims"]]
    assert st == [("alice", "OK"), ("mallory", "MALFORMED"), ("mallory", "MALFORMED"), ("mallory", "MALFORMED"),
                  ("mallory", "MALFORMED"), ("bob", "OK")]
    assert len(led.testable()) == 2


def test_evaluator_science_freeze_isolates_per_claim_failures(tmp_path):
    from crucible6.iso.evaluator import _Evaluator
    ev = _Evaluator(str(tmp_path), -1)
    claims = [{"author": "alice", "tick": 1, "words": GOOD},
              {"author": "mallory", "tick": 2, "words": nots(900)},
              {"author": "mallory", "tick": 3, "words": nots(200_000)},
              {"author": "mallory", "tick": "x", "words": GOOD},          # bad tick
              {"author": "mallory", "words": GOOD},                        # missing tick
              {"author": "mallory", "tick": 6, "words": [1.5, "w"]},       # non-integer words
              {"author": "bob", "tick": 7, "words": GOOD[:-1] + [GOOD[-1] ^ 1]}]
    out = ev.science_freeze({"K": K, "claims": claims})
    assert out["ok"] and out["n"] == len(claims) and out["n_malformed"] == 6
    assert out["n_rejected_at_intake"] == 3
    assert ev.ledger.entries[0]["status"] == "OK" and ev.ledger.frozen_sha256 == out["ledger_sha256"]
