"""Smoke test: ARROW (Atari) WM + AC + ARROW replay, verbatim modules, CPU, random tensors."""
import sys, time
ARROW = "/workspace/cam-reuse/upstream/ARROW/Code/ARROW_and_DV3/Atari"
sys.path.insert(0, ARROW)

import numpy as np
import torch
from torch.optim import Adam

import rssm, wm as wm_mod, ac as ac_mod, replay as replay_mod  # noqa: E402

torch.manual_seed(0); np.random.seed(0)
dev = "cpu"
LS, H, A = (8, 8), 64, 18          # small latent, GRU, 18 actions (Atari full space)
T, N = 32, 8                       # replay trajectory length / slots

wm = wm_mod.WorldModel(3, LS, A, H, cnn_depth=8, mlp_features=64, mlp_layers=2)
opt = Adam(wm.parameters(), lr=1e-4)
print("WM params:", sum(p.numel() for p in wm.parameters()))

fifo = replay_mod.FifoReplay(T, N // 2, A, dev)
ltdm = replay_mod.LongTermReplay(T, N // 2, A, dev)
buf = replay_mod.MultiTypeReplay(fifo, ltdm, sampling_weights=(0.5, 0.5))

def rand_chunk(n):
    acts = torch.nn.functional.one_hot(torch.randint(0, A, (T, n)), A).float()
    obss = torch.rand(T, n, 3, 64, 64)
    rews = torch.randn(T, n, 1)
    conts = (torch.rand(T, n, 1) > 0.02).float()
    resets = torch.zeros(T, n, 1); resets[0] = 1
    return acts, obss, rews, conts, resets

for _ in range(3):
    buf.add(*rand_chunk(4))
print("n_valid fifo/ltdm/multi:", fifo.n_valid, ltdm.n_valid, buf.n_valid)

t0 = time.time()
for step in range(3):
    mb = buf.minibatch(16, 4, mb_device=dev)
    loss, metrics = wm.compute_loss(*mb)
    opt.zero_grad(); loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(wm.parameters(), 1000); opt.step()
    print(f"WM step {step}: loss={loss.item():.2f} kl={metrics['Loss/kl'].item():.3f} "
          f"recon={metrics['Loss/recon'].item():.1f} rew={metrics['Loss/rew'].item():.3f} gn={gn.item():.1f}")

# train_ac_from_wm hard-codes .cuda() when aco is None -> build our own CPU ActorCritic.
ac = ac_mod.ActorCritic(int(np.prod(LS)) + H, A)
aco = ac_mod.ActorCriticOpt(ac, Adam(ac.parameters(), lr=1e-4))
aco, perf = ac_mod.train_ac_from_wm(wm, buf, steps=3, n_sync=8, dream_steps=5, aco=aco, lr=1e-4)
print("AC trained, lam_returns_mean_ema =", float(perf))
states, actions, rewards, lam = ac_mod.dream_rollout(wm, ac, buf, n_sync=8, n_steps=5)
print("dream shapes:", tuple(states.shape), tuple(actions.shape), tuple(rewards.shape), tuple(lam.shape))
print(f"OK verbatim ARROW smoke in {time.time() - t0:.1f}s")
