"""Adapter smoke test: ARROW numerical core with
   (a) vector observations (D=4096 LLM embeddings),
   (b) variable-size candidate action sets scored by a candidate-scoring actor,
   (c) goal conditioning (goal embedding in obs + in actor/critic state).
Upstream files are NOT edited: encoder/decoder are swapped after construction, obs are stored as
[.., D, 1, 1] so rssm.py:142-143 and wm.py:109-111 run verbatim, replay storage is generalised by
subclassing, and ac.dream_rollout is replaced (monkeypatched) so ac.train_ac_from_wm and
ActorCritic.compute_loss run verbatim.
"""
import math, random, sys, time
ARROW = "/workspace/cam-reuse/upstream/ARROW/Code/ARROW_and_DV3/Atari"
sys.path.insert(0, ARROW)

import numpy as np
import torch, torch.nn as nn, torch.distributions as td
from torch.optim import Adam
from sortedcontainers import SortedList

import rssm, wm as wm_mod, ac as ac_mod, replay as replay_mod  # noqa: E402
from rssm import get_mlp_layers
from wm import symlog

torch.manual_seed(0); np.random.seed(0); random.seed(0)
D, G, DA = 4096, 4096, 4096         # obs-emb, goal-emb, action-emb dims (9B LLM hidden size)
LS, H = (16, 16), 128               # small RSSM for CPU
T, NSLOT, KMAX, V = 16, 8, 12, 500  # replay chunk len, slots, max candidates, action-bank size
OBS = D + G                         # goal concatenated into the observation vector

# ---------- (a) vector obs: swap encoder/decoder, keep RSSM/WM code verbatim ----------
class VecEncoder(nn.Module):        # replaces vae.Encoder; consumes [B, OBS, 1, 1]
    def __init__(self, d_in, out):
        super().__init__(); self.output_size = out
        self.net = nn.Sequential(*get_mlp_layers(d_in, out, hidden_features=512, layers=2))
    def forward(self, x): return self.net(symlog(x.flatten(1)))   # DV3-style symlog vector input

class VecDecoder(nn.Module):        # replaces vae.Decoder; emits [B, OBS, 1, 1]
    def __init__(self, d_in, d_out):
        super().__init__(); self.d_out = d_out
        self.net = nn.Sequential(*get_mlp_layers(d_in, d_out, final_activation=None, hidden_features=512))
    def forward(self, zh): return self.net(zh.flatten(1)).view(-1, self.d_out, 1, 1)

wm = wm_mod.WorldModel(1, LS, DA, H, cnn_depth=8, mlp_features=256, mlp_layers=2)
wm.rssm.image_embedder = VecEncoder(OBS, wm.rssm.image_embedder.output_size)
wm.decoder = VecDecoder(wm.zh_transform.out_features, OBS)
wm_opt = Adam(wm.parameters(), lr=1e-4)
print("WM params:", sum(p.numel() for p in wm.parameters()))

# ---------- replay: generalised field storage, same FIFO / LTDM / mixture logic ----------
FIELDS = dict(acts=((DA,), torch.float32), obss=((OBS, 1, 1), torch.float32),
              rews=((1,), torch.float32), conts=((1,), torch.float32), resets=((1,), torch.float32),
              cand_ids=((KMAX,), torch.long), cand_mask=((KMAX,), torch.bool))

def _alloc(self, t, n):
    self.t, self.n = t, n
    self.f = {k: torch.zeros(t, n, *s, dtype=dt) for k, (s, dt) in FIELDS.items()}
    for k in ("acts", "obss", "rews", "conts", "resets"): setattr(self, k, self.f[k])

def _minibatch(self, mb_t, mb_n, mb_device="cpu"):      # == replay.Replay.minibatch, per field
    t_size = min(mb_t, self.t)
    t0 = np.random.randint(0, self.t - t_size + 1, size=mb_n); ns = np.random.randint(0, self.n_valid, size=mb_n)
    return {k: torch.stack([v[a:a + t_size, i] for a, i in zip(t0, ns)], 1).to(mb_device) for k, v in self.f.items()}

class FieldFifo(replay_mod.FifoReplay):
    def __init__(self, t, n): replay_mod.Replay.__init__(self); _alloc(self, t, n); self.n_idx = 0
    def add(self, **b):
        dn = b["acts"].shape[1]; idx = (self.n_idx + torch.arange(dn)) % self.n
        for k, v in b.items(): self.f[k][:, idx] = v
        self.n_idx = (self.n_idx + dn) % self.n; self.n_valid = min(self.n_valid + dn, self.n)
    minibatch = _minibatch

class FieldLTDM(replay_mod.LongTermReplay):
    def __init__(self, t, n):
        replay_mod.Replay.__init__(self); _alloc(self, t, n)
        self.collection = SortedList([(float("-inf"), i) for i in range(n)]); self.n_valid = 0
    def add(self, **b):                                 # same random-priority reservoir rule
        for j in range(b["acts"].shape[1]):
            lp, li = self.collection[0]; rp = np.random.randn()
            if rp > lp:
                del self.collection[0]; self.collection.add((rp, li)); self.n_valid = min(self.n, self.n_valid + 1)
                for k, v in b.items(): self.f[k][:, li] = v[:, j]
    minibatch = _minibatch

class FieldMulti(replay_mod.MultiTypeReplay):
    def add(self, **b):
        for r in self.replays: r.add(**b)

buf = FieldMulti(FieldFifo(T, NSLOT // 2), FieldLTDM(T, NSLOT // 2), sampling_weights=(0.5, 0.5))
bank = torch.randn(V, DA) / math.sqrt(DA) * 8       # text-embedding cache: candidate id -> embedding

def rand_chunk(n):                                   # an "LLM env" chunk with variable K per state
    k = torch.randint(2, KMAX + 1, (T, n)); mask = torch.arange(KMAX) < k[..., None]
    ids = torch.randint(0, V, (T, n, KMAX)) * mask
    chosen = torch.gather(ids, -1, (torch.rand(T, n, 1) * k[..., None]).long())[..., 0]
    prev = torch.roll(chosen, 1, 0); prev[0] = 0      # ARROW convention: acts[t] = a_{t-1}
    goal = torch.randn(1, n, G).expand(T, n, G)
    obs = torch.cat([torch.randn(T, n, D), goal], -1)[..., None, None]
    resets = torch.zeros(T, n, 1); resets[0] = 1
    return dict(acts=bank[prev], obss=obs, rews=torch.randn(T, n, 1), conts=(torch.rand(T, n, 1) > .05).float(),
                resets=resets, cand_ids=ids, cand_mask=mask)

for _ in range(3): buf.add(**rand_chunk(4))

def wm_step(mb):
    loss, m = wm.compute_loss(mb["acts"], mb["obss"], mb["rews"], mb["conts"], mb["resets"])  # verbatim
    wm_opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(wm.parameters(), 1000); wm_opt.step()
    return loss.item(), m

t0 = time.time()
for s in range(3):
    l, m = wm_step(buf.minibatch(8, 4, "cpu"))
    print(f"WM step {s}: loss={l:.1f} kl={m['Loss/kl'].item():.3f} recon={m['Loss/recon'].item():.1f}")

# ---------- (b) candidate-scoring actor; critic / losses inherited verbatim ----------
class CandidateScorer(nn.Module):
    """logits_k = <f(s), g(e_k)>/sqrt(d), masked; replaces the fixed-size `actor` MLP.
    Candidates are bound with .bind() so ActorCritic.compute_loss (which calls self.actor(states))
    stays verbatim."""
    def __init__(self, s_dim, a_dim, d=256):
        super().__init__(); self.d = d
        self.fs = nn.Sequential(*get_mlp_layers(s_dim, d, final_activation=None))
        self.fa = nn.Sequential(*get_mlp_layers(a_dim, d, final_activation=None))
        self._c = None
    def bind(self, cand_emb, cand_mask): self._c = (cand_emb, cand_mask); return self
    def forward(self, s):
        e, m = self._c
        logits = (self.fs(s).unsqueeze(-2) * self.fa(e)).sum(-1) / math.sqrt(self.d)
        return logits.masked_fill(~m, -1e9).log_softmax(-1)   # finite fill -> entropy stays finite

S_DIM = int(np.prod(LS)) + H + G
ac = ac_mod.ActorCritic(S_DIM, 1)                 # builds the verbatim twohot critic
ac.actor = CandidateScorer(S_DIM, DA)
aco = ac_mod.ActorCriticOpt(ac, Adam(ac.parameters(), lr=1e-4))

@torch.no_grad()
def dream_rollout(wm, ac, data, n_sync=1, n_steps=16, discount=0.997, lam=0.95, temperature=1.0, n_ctx_frames=4):
    """ac.dream_rollout with 4 changes: (1) no image-shape assert, (2) goal appended to AC state,
    (3) candidate set taken from the last real context state and held fixed over the horizon,
    (4) sampled index -> action embedding fed to the RSSM. Lambda-return code is verbatim."""
    z, h = wm.rssm.initial_state(n_sync); no_reset = torch.zeros(n_sync, 1)
    ctx = data.minibatch(n_ctx_frames, n_sync, "cpu")
    _, z, h = wm.rssm(z, ctx["acts"], h, ctx["obss"], ctx["resets"], temperature=temperature)
    z, h = z[-1], h[-1]
    goal = ctx["obss"][-1, :, D:, 0, 0]
    cids, cmask = ctx["cand_ids"][-1], ctx["cand_mask"][-1]; cemb = bank[cids]
    ac.actor.bind(cemb, cmask)
    states, actions, rewards, returns_preds, conts = [], [], [], [], []
    for _ in range(n_steps):
        state = torch.cat([ac_mod.zh_to_ac_state(z, h), goal], -1)
        zh = wm.zh_transform(z, h)
        reward = ac_mod.symexp(wm.reward_fc(zh)); cont = wm.continue_fc(zh)
        action_log, returns_pred = ac(state)
        action = td.OneHotCategorical(logits=action_log).sample()          # one-hot over KMAX slots
        a_emb = (action.unsqueeze(-1) * cemb).sum(-2)
        states.append(state); actions.append(action); rewards.append(reward)
        returns_preds.append(returns_pred); conts.append(cont)
        _, z, h = wm.rssm(z, a_emb, h, None, no_reset, temperature=temperature)
    states, actions, rewards, returns_preds = map(torch.stack, (states, actions, rewards, returns_preds))
    lam_returns = torch.zeros_like(returns_preds)
    for t in reversed(range(n_steps)):
        if t == n_steps - 1:
            _, final = ac(state); next_returns_pred = final; next_r = final
        else:
            next_returns_pred = returns_preds[t + 1]; next_r = lam_returns[t + 1]
        lam_returns[t] = rewards[t] + discount * conts[t] * ((1 - lam) * next_returns_pred + lam * next_r)
    ac.actor.bind(cemb.expand(n_steps, *cemb.shape), cmask.expand(n_steps, *cmask.shape))  # align with [T N]
    return states, actions, rewards, lam_returns

ac_mod.dream_rollout = dream_rollout              # train_ac_from_wm looks it up as a module global
aco, perf = ac_mod.train_ac_from_wm(wm, buf, steps=3, n_sync=8, dream_steps=5, aco=aco, lr=1e-4)
print("AC trained (verbatim train_ac_from_wm/compute_loss), lam_returns_mean_ema =", float(perf))

# acting at a real state: filter posterior, score that state's candidates
mb = buf.minibatch(4, 2, "cpu")
z0, h0 = wm.rssm.initial_state(2)
_, z, h = wm.rssm(z0, mb["acts"], h0, mb["obss"], mb["resets"])
s = torch.cat([ac_mod.zh_to_ac_state(z[-1], h[-1]), mb["obss"][-1, :, D:, 0, 0]], -1)
logp = ac.actor.bind(bank[mb["cand_ids"][-1]], mb["cand_mask"][-1])(s)
print("act: K per state =", mb["cand_mask"][-1].sum(-1).tolist(), "| p(masked) =", float(logp.exp()[~mb["cand_mask"][-1]].sum()))
print(f"OK adapter smoke in {time.time() - t0:.1f}s")
