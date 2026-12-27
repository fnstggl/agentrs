"""A published way to learn which experiment to do next, run by its authors' code: ICPE (Russo, Welch, Pacchiano: in-context pure exploration), class ``ICEDQN`` imported unmodified.

Networks, replay buffer, target networks, learning rule and hyperparameters are theirs. Mine: the problems (decide.Twins with the sign), and the loop that plays them, written after
their ``train``, because theirs can only play bandits. Its goal is the probability of the right answer, not the log loss, so with a missing sign betting on a key (0.625) is right for it
and peeking (0.5) is not; only the problem WITH the sign is a fair comparison: there the plan gives 1.0, one step ahead gives 0.5. ICPE sees the actions by name in a fixed order, which
is easier than what my learner gets (random order and looks)."""
import time
import types

import numpy as np
import torch

from swm2.investigation import decide as D
from swm2.investigation import meta as M
from swm2.investigation import sources as S
from swm2.investigation import supervision as SV
from swm2.investigation import upstream as UP


class Box(dict):
    __getattr__ = dict.__getitem__


def config(d=128, layers=3, lr=1e-4):
    net = types.SimpleNamespace(embed_dim=d, num_layers=layers, num_heads=8, dropout=0.1, resid_dropout=0.1, embed_dropout=0.1, activation_type="gelu_new", layer_norm_eps=1e-5, attn_dropout=0.1)
    agent = Box(type="ICEDQN", learning_rate=lr, grad_clipping=2, buffer_size=500000, gamma=0.999, batch_size=128, num_env_instances=40, num_trajectories=1, polyak_update_q_network=0.01, frequency_update_e_network=2,
                replay_ratio=1, e_network_bootstrap_num_batches=30, initial_buffer_bootstrap_num_batches=10, critic_network=net, e_network=net)
    return Box(agent=agent, environment=Box(num_actions=6, enable_stopping_action=True, horizon=4), training=Box(use_oracle_reward=False, cost_per_timestep=0.0, max_training_steps=0), experiment=Box(seed=0))


def agent(cfg):
    base = UP.icpe().ICEDQN

    class Player(base):
        state_dim = property(lambda self: D.Twins.FT)                                        # one token per event: action, outcome, sign, time
    return Player(cfg, torch.device("cpu"))


def play(a, env, buffer=True, train=True):
    """One batch of problems with the agent's own choice of actions; every transition goes to its buffer and it trains as in the original loop."""
    state, count = torch.as_tensor(env.view()[0]), 0
    y = torch.as_tensor(env.y)
    where = np.argsort(env.perm, 1)                                                          # action by name -> position
    while not env.over.all():
        with torch.no_grad():
            act = a._sample_actions(state, greedy=not buffer)[0]
        stopped = torch.as_tensor(env.over.copy())
        env.step(where[np.arange(env.B), act.numpy()])
        new = torch.as_tensor(env.view()[0])
        if buffer:
            z = torch.zeros(env.B)
            a.buffer.add(states=state, actions=act, rewards=z, env_rewards=z, dones=torch.as_tensor(env.over.copy()), next_states=new, optimal_actions=y, stopped=stopped)
            if train:
                a._train_networks()
        state, count = new, count + int((~stopped).sum())
    return state, count


def report(a, seed, B=600, clue=True):
    env = D.Twins(S.rng("twins exam", seed), B, clue)
    a.critic.eval(), a.e_net.eval()
    with torch.no_grad():
        state, _ = play(a, env, buffer=False)
        lp = a.e_net(state).gather(-1, torch.as_tensor(env.y)[:, None])[:, 0].numpy()
    a.critic.train(), a.e_net.train()
    return {"loss": float(-lp.mean()), "right": float(np.exp(lp).mean()), "exact": float(env.exact().mean()), "first": np.bincount(env.hist[:, 0] + 1, minlength=8).tolist(), "keys right": float((env.hist == env.clue[:, None]).any(1).mean())}


def run(seed=0, minutes=12, lr=1e-4, d=128, tag="", most=None):
    torch.manual_seed(seed)
    np.random.seed(seed)                                                                     # their code draws from the global generator
    a, r, t0, log, step, acts = agent(config(d, lr=lr)), S.rng("icpe twins", seed), time.process_time(), [], 0, 0
    while time.process_time() - t0 < 60 * minutes and (most is None or step < most):
        if step % 200 == 0:
            SV.breathe()
            log.append({"step": step, "actions": acts, "cpu_s": round(time.process_time() - t0), **report(a, 100 + seed, 300)})
            print("icpe", seed, {k: v if isinstance(v, (int, list)) else round(v, 3) for k, v in log[-1].items()}, flush=True)
        acts += play(a, D.Twins(r, 40))[1]
        step += 1
    out = report(a, seed)
    M.save(f"published_icpe{tag}_{seed}", {"seed": seed, "lr": lr, "d": d, "steps": step, "actions": acts, "cpu_s": round(time.process_time() - t0), "params": sum(p.numel() for p in [*a.critic.parameters(), *a.e_net.parameters()]), "log": log, "trained": out})
    print("icpe", seed, out, flush=True)
