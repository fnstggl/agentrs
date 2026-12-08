"""WS-WM alternative learners (Track A, learn.base protocol): a Dreamer-style recurrent world-model learner, its
model-predictive (CEM) variant, PPO + ICM curiosity, and an accounting wrapper over the existing PPO + RND.

    L = DreamerLite(cfg, seed, hp=DreamerHParams(...)); ls = L.init()
    ls, carry, curve = FusedTrainer(fe, L).run(ls, n_updates, env_key, rollout_key)
    L.accounting(ls)        # exact real / replayed / imagined counters and the compute derived from them
    L.predict_future(ls, obs_history, action_history, candidate_actions)   # declared optional capability
"""
from .dreamer import DreamerHParams, DreamerLite, DreamerMPC, wm_dreamer, wm_mpc  # noqa: F401
