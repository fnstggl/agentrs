"""Track A learners (INTERFACE_CONTRACTS section 6): random policy, frozen random-init network, recurrent PPO, and
recurrent PPO + RND (intrinsic bonus computed by the learner).

    L = ppo_rnn(cfg, seed) | frozen(cfg, init_seed) | random_policy(cfg, seed)
    ls = L.init(); a, ls = L.act(ls, obs, key, first=None); ls, metrics = L.update(ls, batch)
    L.save(ls) -> bytes; L.load(bytes) -> ls; L.param_count(); L.declared_priors()
"""
from .base import LearnerBase, spec_of  # noqa: F401
from .ppo_rnn import Frozen, PPOHParams, PPORNN, frozen, ppo_rnn  # noqa: F401
from .random_policy import RandomPolicy, random_policy  # noqa: F401
from .rnd import PPORND, RNDHParams, ppo_rnd  # noqa: F401
from .count import CountHParams, PPOCount, ppo_count  # noqa: F401
from .pop import (PopLearner, PopulationSpec, TransitionStoreSpec, make_pop_train, train_python,  # noqa: F401
                  unreplicate)

LEARNERS = {"random": RandomPolicy, "frozen": Frozen, "ppo_rnn": PPORNN, "ppo_rnd": PPORND, "ppo_count": PPOCount}
