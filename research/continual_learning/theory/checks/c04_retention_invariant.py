"""Checks for Thm 2.3 (retention invariant for structurally isolated pathways) and its necessity
counterexamples: (a) shared input normaliser with running statistics, (b) BatchNorm left in train mode,
(c) learned router re-trained on a new task, (d) floating-point environment (batch composition),
(e) shared encoder drift. Everything in float32 on CPU, as in a deployed model."""
from common import check, info, finish
import os
import torch

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
torch.manual_seed(0)
torch.use_deterministic_algorithms(True)


class Pathway(torch.nn.Module):          # protected module: Linear -> BN -> ReLU -> Linear
    def __init__(self):
        super().__init__()
        self.l1 = torch.nn.Linear(8, 32); self.bn = torch.nn.BatchNorm1d(32); self.l2 = torch.nn.Linear(32, 4)

    def forward(self, x):
        return self.l2(torch.relu(self.bn(self.l1(x))))


class RunningNorm(torch.nn.Module):      # shared input preprocessing with running statistics
    def __init__(self, d):
        super().__init__()
        self.register_buffer("mu", torch.zeros(d)); self.register_buffer("var", torch.ones(d))

    def forward(self, x, update=False):
        if update:
            self.mu.mul_(0.9).add_(0.1 * x.mean(0)); self.var.mul_(0.9).add_(0.1 * x.var(0))
        return (x - self.mu) / torch.sqrt(self.var + 1e-5)


old = Pathway()
for _ in range(20):                      # "train" task 1 briefly so BN stats are non-trivial
    old(torch.randn(64, 8) * 2 + 1)
old.eval()
for p in old.parameters():
    p.requires_grad_(False)
X_old = torch.randn(512, 8) * 2 + 1
ref = old(X_old).clone()

# (0) invariant satisfied: frozen params + eval-mode BN + frozen inputs + fixed batch composition
new = Pathway()
opt = torch.optim.Adam(new.parameters(), 1e-2)
for _ in range(50):
    xb = torch.randn(64, 8) * 3 - 2
    loss = new(xb).pow(2).mean(); opt.zero_grad(); loss.backward(); opt.step()
same = torch.equal(old(X_old), ref)
check("T2.3", "isolated pathway (frozen params, eval BN, frozen inputs, same batch): bitwise identical after new training",
      same, "True", same)

# (a) shared running-normaliser updated by new data
norm = RunningNorm(8)
for _ in range(20):
    norm(X_old, update=True)
ref_a = old(norm(X_old)).clone()
for _ in range(20):
    norm(torch.randn(64, 8) * 3 - 2, update=True)  # new-task data flows through shared preprocessing
d_a = (old(norm(X_old)) - ref_a).abs().max().item()
check("T2.3-a", "violation: shared preprocessing stats updated by new data -> frozen pathway output changes",
      d_a, "> 1e-3", d_a > 1e-3)

# (b) BatchNorm forward in train mode (e.g. model.train() during new-task training) updates running stats
old_b = Pathway(); old_b.load_state_dict(old.state_dict()); old_b.eval()
for p in old_b.parameters():
    p.requires_grad_(False)
old_b.train()
old_b(torch.randn(64, 8) * 3 - 2)    # one forward pass of new data in train mode, no gradient step at all
old_b.eval()
d_b = (old_b(X_old) - ref).abs().max().item()
check("T2.3-b", "violation: BN in train mode during new-task forward -> running stats drift (no param update)",
      d_b, "> 1e-3", d_b > 1e-3)

# (c) learned router retrained on task 2 stops selecting the protected pathway for some task-1 inputs
router = torch.nn.Linear(8, 2)
ropt = torch.optim.SGD(router.parameters(), 0.1)
X_new = torch.randn(512, 8) * 2 - 1
for _ in range(200):     # train router: task 1 -> expert 0, task 2 -> expert 1
    xb = torch.cat([X_old, X_new]); yb = torch.cat([torch.zeros(512), torch.ones(512)]).long()
    l = torch.nn.functional.cross_entropy(router(xb), yb); ropt.zero_grad(); l.backward(); ropt.step()
acc1 = (router(X_old).argmax(1) == 0).float().mean().item()
for _ in range(200):     # later: router trained only on task-2 data (no replay for routing)
    l = torch.nn.functional.cross_entropy(router(X_new), torch.ones(512).long()); ropt.zero_grad(); l.backward(); ropt.step()
acc2 = (router(X_old).argmax(1) == 0).float().mean().item()
check("T2.3-c", "violation: router trained without task-1 routing data -> protected expert no longer selected",
      f"selection rate {acc1:.3f} -> {acc2:.3f}", "drop > 0.05", acc1 - acc2 > 0.05)

# (d) floating-point environment: same inputs, different batch composition
single = torch.stack([old(X_old[i:i + 1])[0] for i in range(64)])
batched = old(X_old[:64])
eq = torch.equal(single, batched)
maxdiff = (single - batched).abs().max().item()
info(f"batch-composition: bitwise equal={eq}, max diff={maxdiff:.3e} (platform/BLAS dependent)")
check("T2.3-d", "fp environment: outputs agree within float32 rounding across batch compositions",
      maxdiff, "<= 1e-5 (bitwise equality is NOT guaranteed by math, only by fixed kernels)", maxdiff <= 1e-5)

# (e) shared encoder drift: frozen head on top of a trainable encoder
enc = torch.nn.Linear(8, 8); head = torch.nn.Linear(8, 4)
for p in head.parameters():
    p.requires_grad_(False)
ref_e = head(enc(X_old)).detach().clone()
eopt = torch.optim.SGD(enc.parameters(), 0.05)
for _ in range(20):
    l = (head(enc(X_new)) - 1).pow(2).mean(); eopt.zero_grad(); l.backward(); eopt.step()
d_e = (head(enc(X_old)) - ref_e).abs().max().item()
check("T2.3-e", "violation: frozen head, shared encoder trained on new task -> old outputs change", d_e, "> 1e-3",
      d_e > 1e-3)
finish()
