"""Family A v2 (WS-FAM R1 round 3): A v1 byte-unchanged, A v2 seed space disjoint from A v1, thresholds inside the
measured window, no passive manifestation, re-exported types identical to A v1's generator, ref == jaxb and detector
equivalence on A v2 worlds. Development seeds only."""
from __future__ import annotations

import numpy as np
import pytest

from crucible6 import schema
from crucible6.gen import disc
from crucible6.gen.disc import common as C
from crucible6.gen.disc import controllers as CT
from crucible6.gen.disc import family_a as A
from crucible6.gen.disc import family_a2 as A2
from crucible6.gen.disc.detect import detect, jax_detector, new_mem

A1_REFERENCE = {  # generator outputs at the original base 4ae05cd9c (identical at every WS-FAM head since)
    "A-catalysis/test-novel/0": (1343770284, "41c3659fc1e7e9528da977ed75b61a0300d5d5d558f093a48d73191f19d7a989", "c43c4655500e3f4c360d3d0c36583e25b072b9861a5c0b283ccc85516d483ec3"),
    "A-catalysis/train/0": (1353597940, "e037c5f568f7627ede60919db7c5d5fd95fff507027f123177b44998a93d4dfe", "01f4f361c5de17744a3b661a3417e93c2b6794c1b25fa3a83a8066b09e0dc82e"),
    "A-ignition/test-novel/0": (2756650556, "e6e9ca350e8ed3af5f3fe6fa8dbb0e8fa6be93079a5add366d81e87881c347b7", "18c3261e488ba9243173a7c2d550f33b76b379f9b5ac984d30948fa3b3eaa6b2"),
    "A-ignition/train/0": (421141964, "5f0367efbc2ae1944d42766fb8e263ca2b4fcf3178627d22bd49a1c4f4bd2564", "fc64acb6344575122d93619b130e1fff7d3493a5e5969a212546804b4b50b8de"),
    "A-intake/test-novel/0": (1929280292, "e58a18c09cef326f899fcb22df833a662531f73c590c33212a0669655bb2d8f2", "0ca7aa18df8ec759885aa2f30357a5de9adf73a36bf85014b4f73e95630bda11"),
    "A-intake/train/0": (2379719415, "57407f1bf89a12cda7331f0c58f5e3d8af003822b2f1e75ee1e43f1b375e4d2c", "3d0a36abfa9747dce3811eab988111b26e25b7bcfb8c6a8c8008b1b0c10389da"),
    "A-mixed/test-novel/0": (3102666258, "a4eb38ce69bd83ef8c4162d9cf34d5a5a2e5ce0df7a707cd600c0fba40886465", "b699dac78d791449055dc0c8c45da6d61c72dffcf22836cfb739b9af67ee61a2"),
    "A-mixed/train/0": (3798167191, "66e756f831daa830bc9a8bfe1046a828ac76f05cc92e6c6f33e60675fa30976c", "434c309e7b29dab853accef6b0a98b012411e72f6e7a4e8d7c4d77d5a268156d"),
    "A-mixing/test-novel/0": (1154063234, "74582a52f4f2bdc76d0198b7f19d58e163c275475dfcb8615179d9628e5bc871", "9d997f2227e1fd44ebab612c2f786b2ad77f643db45be3df73f0821d7e258932"),
    "A-mixing/train/0": (744623819, "86b759f597f8f890e6d6278f7319491fa10ca06c0fdf3560e78329e8f13cf1a3", "f06de35f603c349cc31f074b54228ecc9ab6a849c883b2e79894ab0dbe37afde"),
    "A-thermal/test-novel/0": (1456763970, "9774b85bdcdce09c4e7b4896be45e4e4ad98ce34ddbf0d65f7804476c1866d93", "3cbb7cb5654a18669c57592720bd3a9c77e21f84f6c0201b0a4836d4cfff3c39"),
    "A-thermal/train/0": (3805900839, "6c48e7c40b5b17ab8cd38230c8afe28e83ed432ff6b8963dcd244a0dfbc620d9", "2e2ef96453c75dc56cb956a5a02719a601833172325039ca8e4ebb645cc05761"),
}


@pytest.mark.parametrize("key", sorted(A1_REFERENCE))
def test_family_a_v1_is_byte_unchanged(key):
    fam, split, i = key.split("/")
    w = disc.generate(fam, disc.dev_seeds(fam, int(i) + 1, split)[int(i)], split)
    assert (w.seed_used, w.world_hash(), w.record_hash()) == A1_REFERENCE[key]


def test_a2_seed_space_is_disjoint_from_a1():
    from crucible6.env.pool import assert_disjoint
    for t in A.MTYPES + ("mixed",):
        for split in disc.SPLITS:
            assert_disjoint(disc.dev_seeds(f"A-{t}", 64, split), disc.dev_seeds(f"A2-{t}", 64, split))
    names = {f["name"]: f for f in disc.list_families()}
    assert all(names[f]["version"] == "A2" and names[f]["status"] == "built" for f in A2.FAMILIES_A2)


@pytest.mark.parametrize("fam", ["A2-thermal", "A2-ignition"])
def test_a2_threshold_inside_measured_window_and_not_passive(fam):
    for i in range(2):
        w = disc.generate(fam, disc.dev_seeds(fam, i + 1)[i])
        hp = w.record["hidden_parameters"]
        win = hp["window"]
        assert win["sitter_peak"] + A2.WINDOW_MARGIN <= win["lo"] <= hp["threshold"] <= win["hi"]
        assert win["hi"] == win["one_agent_active_peak"] - A2.WINDOW_MARGIN
        assert int(w.params["rx_activation"][0]) == hp["threshold"]
        assert w.record["passive_check"]["ok"] and w.record["family_version"] == "A2"
        assert any(CT.privileged(w.cfg, w.params, w.state0, w.record, j)["success"] for j in range(w.cfg.n_agents))
        assert "threshold_band" not in w.record["signature"]


def test_a2_reexported_types_equal_a1_generator():
    for t in ("intake", "mixing", "catalysis"):
        s = disc.dev_seeds(f"A2-{t}", 1)[0]
        w2 = disc.generate(f"A2-{t}", s)
        w1 = A.generate(C.disc_config("v1"), f"A-{t}", s, "train")
        assert w2.seed_used == w1.seed_used and w2.world_hash() == w1.world_hash()
        assert w2.record["family"] == f"A2-{t}" and w2.record["family_version"].startswith("A2")


def test_a2_reference_equals_jaxb_and_detectors():
    import jax
    import jax.numpy as jnp
    from crucible6 import jaxb
    from crucible6.jaxb.layout import pad_params
    w = disc.generate("A2-thermal", disc.dev_seeds("A2-thermal", 1)[0])
    rng = np.random.default_rng(1)
    run = CT.Run(w.cfg, w.params, w.state0, w.record, w.record["feasibility"]["best"]["slot"])
    traj = []
    orig = run.step

    def step(a):
        d = orig(a)
        traj.append(run.last)
        return d
    run.step = step
    CT.run_plan(run, [tuple(x) for x in w.record["plan"]])
    for _ in range(30):
        if run.done():
            break
        run.step(int(rng.integers(schema.n_actions(w.cfg))))
    pj = jaxb.params_to_jax(w.cfg, w.params)
    s = jaxb.state_to_jax(w.cfg, w.state0)
    pb = {k: jnp.asarray(v)[None] for k, v in pad_params(w.cfg, w.params).items()}
    f = jax.jit(jax_detector(w.cfg, w.record))
    mem, cum, n = new_mem(w.cfg), jnp.zeros((1, w.cfg.n_agents), jnp.int64), 0
    for prev, nxt, ev in traj:
        s, _ = jaxb.step(w.cfg, pj, s, np.asarray(nxt["agent_last_action"]) * np.asarray(prev["agent_alive"]))
        for k in nxt:
            assert np.array_equal(np.asarray(s[k]), nxt[k]), k
        d = detect(w.cfg, w.params, w.record, prev, nxt, ev, mem)
        tr, ob, cum, st = f(pb, {k: jnp.asarray(v)[None] for k, v in prev.items()},
                            {k: jnp.asarray(v)[None] for k, v in nxt.items()},
                            {k: jnp.asarray(v)[None] for k, v in ev.items()}, cum)
        assert bool(tr[0]) == d["trigger"] and bool(ob[0]) == d["observed"]
        n += int(d["trigger"])
    assert n >= 1
