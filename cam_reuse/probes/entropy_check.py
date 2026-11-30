import runpy, sys, torch
g = runpy.run_path(sys.argv[1])            # re-runs the adapter smoke, then reuses its objects
ac, wm, buf, ac_mod = g["ac"], g["wm"], g["buf"], g["ac_mod"]
st, acts, _, lam = ac_mod.dream_rollout(wm, ac, buf, n_sync=8, n_steps=5)
ac.zero_grad()
r, ent, cl = ac.compute_loss(st, acts, lam, 1.0)
(r - 3e-4 * ent + cl).backward()
gs = sum(p.grad.abs().sum().item() for p in ac.actor.fa.parameters())
print(f"reinforce={r.item():.4f} entropy={ent.item():.4f} (finite={torch.isfinite(ent).item()}) critic={cl.item():.3f} |grad cand-encoder|={gs:.3e}")
