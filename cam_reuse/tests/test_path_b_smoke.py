"""CPU smoke test of the Path B learner (hash pseudo-embeddings: no semantics, code paths only)."""
import numpy as np
import torch

from cam_reuse.embed import EmbeddingCache, HashBackend, Projection
from cam_reuse.envs.servicelab import ServiceLabTask, text_inventory
from cam_reuse.experience import ExperienceStore
from cam_reuse.lifetime import ArrowAgent, run_objective
from cam_reuse.path_b.arrow_agent import ArrowConfig, ArrowLearner


def _learner(tmp_path, learn=True):
    emb = EmbeddingCache(None, HashBackend(64))
    inv = text_inventory()
    X = emb.get(inv)
    proj = {"obs": Projection.fit(X, 16), "goal": Projection.fit(X, 8), "act": Projection.fit(X, 8)}
    cfg = ArrowConfig(d_obs=16, d_goal=8, d_act=8, latent=(4, 4), h_dim=32, mlp_features=32, enc_hidden=32,
                      scorer_d=16, chunk_t=8, fifo_chunks=8, ltdm_chunks=8, mb_t=8, mb_n=4, wm_steps=2, ac_steps=2,
                      dream_steps=5, ac_n_sync=4, warmup_steps=8, device="cpu")
    return ArrowLearner(cfg, emb, proj, learn=learn)


def test_lifetime_and_checkpoint_roundtrip(tmp_path):
    L = _learner(tmp_path)
    store = ExperienceStore(tmp_path / "exp.sqlite")
    rng = np.random.default_rng(0)
    for i, f in enumerate(["user login", "file uploads"]):
        s = run_objective(ArrowAgent(L), ServiceLabTask(0, f, budget=12), lifetime="t", index=i, rng=rng,
                          store=store)
        assert s.decisions >= 1
    assert L.n_updates > 0 and store.count() > 0
    p = L.save(str(tmp_path / "ckpt"))
    L2 = _learner(tmp_path)
    L2.load(p)
    for k, v in L.wm.state_dict().items():
        assert torch.equal(v, L2.wm.state_dict()[k])
    assert L2.n_env_steps == L.n_env_steps and L2.replay.n_valid_total == L.replay.n_valid_total
    L3 = _learner(tmp_path)
    L3.load(p, weights_only=True)
    assert L3.replay.n_valid_total == 0


def test_observational_buffer_is_not_overwritten_by_own_experience(tmp_path):
    from cam_reuse.experience import Behaviour, Step
    L = _learner(tmp_path)
    import dataclasses
    L.cfg = dataclasses.replace(L.cfg, obs_chunks=4)
    L2 = ArrowLearner(L.cfg, L.emb, L.proj)
    t = ServiceLabTask(0, "user login", budget=10)
    cands = t.candidates()
    ep, obs = [], t.initial_obs()
    for k in range(10):
        r = t.step(cands[k % len(cands)])
        ep.append(Step(lifetime="o", episode="e", t=k, objective=t.objective, env="x", obs=obs, candidates=cands,
                       action=k % len(cands), behaviour=Behaviour(policy="ornith"), next_obs=r.obs, reward=r.reward,
                       achieved=r.achieved))
        obs = r.obs
        if t.done:
            break
    L2.load_observational([ep] * 6)
    before = {k: v.clone() for k, v in L2.replay.replays[2].f.items()}
    rng = np.random.default_rng(0)
    for i in range(3):
        run_objective(ArrowAgent(L2), ServiceLabTask(0, "file uploads", budget=12), lifetime="t", index=i, rng=rng)
    for k, v in L2.replay.replays[2].f.items():
        assert torch.equal(v, before[k]), k
