"""crucible6.formal.registry: append-only, ordered, hash-chained, replay-verified (contract v4 5.4)."""
from __future__ import annotations

import json

import pytest

from crucible6.formal import kernel
from crucible6.formal.registry import Registry, RegistryError
from formal_helpers import corpus, f0fd, thm


def test_only_accepted_theorems_enter_and_chain():
    fd = f0fd()
    reg = Registry(fd, "test")
    g0 = reg.head
    v, idx = reg.submit(thm(fd, "|- x = x", "vx ax-eqr"), submitter="a", tick=3)
    assert v.accepted and idx == 0 and reg.entries[0].prev == g0 and reg.head == reg.entries[0].digest
    v, idx = reg.submit(thm(fd, "|- x = y", "vx vy ax-eqr"))
    assert not v.accepted and idx is None and len(reg) == 1
    v, idx = reg.submit(thm(fd, "|- ( f y ) = ( f y )", "vy tf thm.0"), submitter="b")
    assert v.accepted and idx == 1 and reg.entries[1].prev == reg.entries[0].digest
    assert reg.entries[1].deps == ("tf", "ax-eqr")
    v, idx = reg.submit(thm(fd, "|- y = y", "vy thm.0"), submitter="b")      # alpha-variant of entry 0
    assert v.accepted and idx == 0 and len(reg) == 2
    # duplicates are verified but not appended; credit stays with the earliest entry
    v, idx = reg.submit(thm(fd, "|- x = x", "vx thm.0"), submitter="c")
    assert v.accepted and idx == 0 and len(reg) == 2


def test_no_mutation_api():
    reg = Registry(f0fd())
    public = {n for n in dir(reg) if not n.startswith("_")}
    assert public == {"entries", "head", "prefix", "blob", "find", "submit", "submit_text", "reverify", "dumps",
                      "loads", "foundation", "scope", "genesis", "anchor", "appended"}
    assert isinstance(reg.entries, tuple)
    with pytest.raises(Exception):
        reg.entries[0:0] = ()            # tuples are immutable views


def test_roundtrip_and_tamper_detection():
    fd = f0fd()
    _items, reg = corpus()
    data = reg.dumps()
    again = Registry.loads(data, fd)
    assert again.head == reg.head and len(again) == len(reg)
    for i in range(len(again)):
        assert again.reverify(i).accepted
        assert again.blob(again.entries[i].proof_hash) == reg.blob(reg.entries[i].proof_hash)
    d = json.loads(data)
    d["entries"][3]["tick"] = 99                                   # metadata tamper
    with pytest.raises(RegistryError):
        Registry.loads(json.dumps(d).encode(), fd)
    d = json.loads(data)
    d["entries"][1], d["entries"][2] = d["entries"][2], d["entries"][1]   # reorder
    with pytest.raises(RegistryError):
        Registry.loads(json.dumps(d).encode(), fd)
    d = json.loads(data)
    assert "ax-mp" in d["entries"][0]["text"]
    d["entries"][0]["text"] = d["entries"][0]["text"].replace("ax-mp", "ax-1", 1)   # proof tamper
    with pytest.raises(RegistryError):
        Registry.loads(json.dumps(d).encode(), fd)
    d = json.loads(data)
    del d["entries"][0]                                             # history rewrite
    with pytest.raises(RegistryError):
        Registry.loads(json.dumps(d).encode(), fd)


def test_reverify_detects_inconsistent_entry():
    fd = f0fd()
    _items, reg = corpus()
    e = reg.entries[5]
    import dataclasses
    bad = dataclasses.replace(e, deps=e.deps + ("ax-3",))
    assert kernel.reverify(fd, reg.prefix(5), bad).detail == "deps_mismatch"
    bad = dataclasses.replace(e, proof=e.proof[:-1])
    assert kernel.reverify(fd, reg.prefix(5), bad).detail == "proof_hash"
    assert kernel.reverify(fd, reg.prefix(4), e).detail == "prefix_length"
    assert kernel.reverify(fd, reg.prefix(5), e).accepted


def test_prefix_view_limits_citations():
    fd = f0fd()
    _items, reg = corpus()
    t = kernel.Theorem(fd.hash, reg.entries[3].stmt, reg.entries[3].ehyps, (), reg.entries[3].proof)
    assert kernel.verify(fd, reg.prefix(3), t).accepted         # cites thm.2 only
    assert kernel.verify(fd, reg.prefix(2), t).reason == "forward_or_self_reference"


def test_submit_text_and_submitter_validation():
    fd = f0fd()
    reg = Registry(fd)
    v, idx = reg.submit_text(f"c6thm/1 {fd.hash}\n$p |- x = x $= vx ax-eqr $.\n")
    assert v.accepted and idx == 0
    v, idx = reg.submit_text(f"c6thm/1 {fd.hash}\nax $a |- x = y $.\n$p |- x = y $= ax $.\n")
    assert (v.reason, v.detail, idx) == ("malformed", "declaration_token", None)
    with pytest.raises(RegistryError):
        reg.submit(thm(fd, "|- x = x", "vx ax-eqr"), submitter="a\nb")


def test_alpha_equivalent_duplicates_not_appended():
    fd = f0fd()
    reg = Registry(fd)
    _items, creg = corpus()
    idt = creg.entries[0]                                   # |- ( ph -> ph )
    v, i0 = reg.submit(kernel.Theorem(fd.hash, idt.stmt, (), (), idt.proof))
    ren = {"ph": "ps", "wph": "wps"}
    alt = kernel.Theorem(fd.hash, tuple(ren.get(x, x) for x in idt.stmt), (), (), tuple(ren.get(x, x) for x in idt.proof))
    n = len(reg)
    v, i1 = reg.submit(alt)
    assert v.accepted and i1 == i0 and not reg.appended(n) and reg.find(alt.stmt) == i0


def test_anchor_makes_metadata_tamper_evident():
    fd = f0fd()
    a, b = Registry(fd, "scope-a"), Registry(fd, "scope-a")
    t = thm(fd, "|- x = x", "vx ax-eqr")
    a.submit(t, submitter="alice", tick=1)
    b.submit(t, submitter="mallory", tick=1)               # a re-attributed file with consistent digests
    assert Registry.loads(b.dumps(), fd).head == b.head    # internally consistent: not detectable alone
    with pytest.raises(RegistryError):
        Registry.loads(b.dumps(), fd, expected=a.anchor())
    c = Registry(fd, "scope-other")
    c.submit(t, submitter="alice", tick=1)
    with pytest.raises(RegistryError):
        Registry.loads(c.dumps(), fd, expected=a.anchor())
    assert Registry.loads(a.dumps(), fd, expected=a.anchor()).head == a.head


@pytest.mark.parametrize("data", [b"", b"[]", b"{}", b"\xff\xfe", b'{"schema": "c6reg/1"}', None])
def test_loads_raises_only_registry_error(data):
    fd = f0fd()
    good = json.loads(Registry(fd).dumps())
    variants = [data] if data is not None else [
        json.dumps(dict(good, entries=[{"text": 5}])).encode(),
        json.dumps(dict(good, scope="\u00e9")).encode(),
        json.dumps(dict(good, entries=[{"submitter": "x"}])).encode()]
    for d in variants:
        with pytest.raises(RegistryError):
            Registry.loads(d, fd)
    with pytest.raises(RegistryError):
        Registry(fd, "\u00e9")
