"""E-G1 discovery learner: verified experience -> persistent LoRA weights (no domain logic; audited by audit_learner).

Reads ONLY §3.4 experience records (prompt, valid_actions, attempts with verdicts) and the public action grammar.

Training signal per record (one forward pass scores all valid actions with a tree-shaped mask):
  s(a) = sum_t log p(a_t | prompt, a_<t)            sequence log-likelihood of each valid action string
  q(a) = softmax_a s(a)                              a proper distribution over the valid actions
  solved record   : -log q(a*)                       (verified action; STaR / RFT keep-correct)
  unsolved record : -log sum_{a not tried} q(a)      (partial-label likelihood over the actions not yet excluded;
                                                      bounded below by 0, unlike the unbiased complementary-label
                                                      estimator, which assumes uniform exclusions)
  solved after k>1 attempts: the wrong attempts are implied by the verified action and add nothing.
Optional generic, label-preserving surface operators (variant "ops"): permute the prompt's lines; render the lines as a
JSON list; render each line's comma-separated fragments as "fragment | fragment"; lower-case. They change form only,
never content, so the verified label stays valid. None names a field, value or domain word.

Usage (CPU 103, one thread):
  python demo/ft_learner.py train --model SmolLM2-135M --records R/records.jsonl --variant base|ops --epochs 2 \
      --out runs/eg1/<name>
  python demo/ft_learner.py eval --model SmolLM2-135M --adapter runs/eg1/<name>/adapter.pt --views V --out P
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from demo.decoder import Reader, snapshot  # noqa: E402

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)



class LoRA(torch.nn.Module):
    def __init__(self, base: torch.nn.Linear, r: int, alpha: float, seed: int):
        super().__init__()
        self.base = base
        g = torch.Generator().manual_seed(seed)
        self.a = torch.nn.Parameter(torch.randn(r, base.in_features, generator=g) / base.in_features ** 0.5)
        self.b = torch.nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + ((x @ self.a.t()) @ self.b.t()) * self.scale


def add_lora(m, r: int = 16, alpha: float = 32.0, targets=("q_proj", "k_proj", "v_proj", "o_proj"),
             layers=None) -> list:
    """Attach LoRA to the attention projections of decoder layers `layers` (None = all). Gradients then flow only
    through the layers at and above the lowest adapted one, which bounds the backward cost."""
    for p in m.parameters():
        p.requires_grad_(False)
    params, k = [], 0
    for name, mod in m.named_modules():
        attn = getattr(mod, "self_attn", None)
        if attn is None:
            continue
        li = int(re.search(r"layers\.(\d+)$", name).group(1))
        if layers is not None and li not in layers:
            continue
        for t in targets:
            lin = getattr(attn, t, None)
            if isinstance(lin, torch.nn.Linear):
                lo = LoRA(lin, r, alpha, seed=1000 + k)
                k += 1
                setattr(attn, t, lo)
                params += [lo.a, lo.b]
    return params


def lora_state(m) -> dict:
    return {n: p.detach().clone() for n, p in m.named_parameters() if p.requires_grad}


def load_lora(m, path: str, r: int = 16, alpha: float = 32.0) -> None:
    sd = torch.load(path)
    layers = {int(x) for x in re.findall(r"layers\.(\d+)\.", " ".join(sd))}
    add_lora(m, r, alpha, layers=layers)
    named = dict(m.named_parameters())
    for n, v in sd.items():
        named[n].data.copy_(v)


# ------------------------------------------------------------------------------------------- generic operators
def op_permute(text: str, r: random.Random) -> str:
    lines = text.split("\n")
    r.shuffle(lines)
    return "\n".join(lines)


def op_jsonlist(text: str, r: random.Random) -> str:
    return json.dumps(text.split("\n"))


def op_fragments(text: str, r: random.Random) -> str:
    return "\n".join(" | ".join(f.strip() for f in ln.split(",")) for ln in text.split("\n"))


def op_lower(text: str, r: random.Random) -> str:
    return text.lower()


OPS = [op_permute, op_jsonlist, op_fragments, op_lower]


# ------------------------------------------------------------------------------------------- scoring with grad
def _segment(reader: Reader, user: str, actions: list):
    """Token ids, position ids and the causal-tree mask of one (prompt + all candidate continuations) segment."""
    tok = reader.tok
    prompt = tok.encode(reader._chat(reader.system, user), add_special_tokens=False)
    cands = [tok.encode(a, add_special_tokens=False) for a in actions]
    P = len(prompt)
    ids, pos, own = list(prompt), list(range(P)), [-1] * P
    for i, c in enumerate(cands):
        for j, t in enumerate(c[:-1]):
            ids.append(t)
            pos.append(P + j)
            own.append(i)
    o = torch.tensor(own)
    idx = torch.arange(len(ids))
    allowed = (idx[None, :] <= idx[:, None]) & ((o[None, :] == -1) | (o[None, :] == o[:, None]))
    return ids, pos, allowed, P, cands


def score_packed(reader: Reader, items: list) -> list:
    """items: [(user, actions)]. Packs all segments into ONE sequence with a block-diagonal tree mask and returns,
    per item, the tensor of sequence log-likelihoods of its actions. The LM head is applied only where needed."""
    segs = [_segment(reader, u, acts) for u, acts in items]
    N = sum(len(s[0]) for s in segs)
    neg = torch.finfo(torch.float32).min
    mask = torch.full((N, N), neg)
    ids, pos, offs = [], [], []
    o = 0
    for sid, spos, allowed, P, cands in segs:
        n = len(sid)
        mask[o:o + n, o:o + n] = torch.where(allowed, 0.0, neg)
        ids += sid
        pos += spos
        offs.append(o)
        o += n
    h = reader.m.model(input_ids=torch.tensor([ids]), attention_mask=mask[None, None],
                       position_ids=torch.tensor([pos])).last_hidden_state[0]
    need, where = [], []
    for (sid, spos, allowed, P, cands), off in zip(segs, offs):
        q = off + P
        rows = []
        for c in cands:
            rows.append([off + P - 1] + [q + j - 1 for j in range(1, len(c))])
            q += len(c) - 1
        where.append(rows)
        for r in rows:
            need += r
    uniq = sorted(set(need))
    at = {x: k for k, x in enumerate(uniq)}
    lp = torch.log_softmax(reader.m.lm_head(h[uniq]).float(), -1)
    out = []
    for (sid, spos, allowed, P, cands), rows in zip(segs, where):
        out.append(torch.stack([sum(lp[at[r], c[k]] for k, r in enumerate(rr)) for rr, c in zip(rows, cands)]))
    return out


def score_actions(reader: Reader, user: str, actions: list) -> torch.Tensor:
    return score_packed(reader, [(user, actions)])[0]


def record_loss_from_scores(s: torch.Tensor, rec: dict) -> torch.Tensor:
    acts = rec["valid_actions"]
    logq = torch.log_softmax(s, 0)
    if rec["solved"]:
        a = next(x["action"] for x in rec["attempts"] if x["verdict"] == "correct")
        return -logq[acts.index(a)]
    tried = {x["action"] for x in rec["attempts"]}
    keep = [i for i, a in enumerate(acts) if a not in tried]
    return -torch.logsumexp(logq[keep], 0)


def train(a) -> None:
    t0 = time.process_time()
    recs = [json.loads(x) for x in open(a.records)][: a.n]
    if a.majority_keep:
        # generic class-balancing subsample: keep every unsolved record and every solved record whose verified
        # action is not the most frequent verified action; keep `majority_keep` of the most frequent (seeded)
        ver = [next((x["action"] for x in r["attempts"] if x["verdict"] == "correct"), None) for r in recs]
        top = Counter(v for v in ver if v).most_common(1)[0][0]
        maj = [i for i, v in enumerate(ver) if v == top]
        keep_maj = set(random.Random(a.seed + 7).sample(maj, min(a.majority_keep, len(maj))))
        recs = [r for i, (r, v) in enumerate(zip(recs, ver)) if v != top or i in keep_maj]
    if a.solved_only:      # ablation: drop the partial-label (unsolved) records
        recs = [r for r in recs if r["solved"]]
    reader = Reader(a.model)
    reader.system = a.system
    nl = reader.m.config.num_hidden_layers
    params = add_lora(reader.m, a.rank, a.alpha, layers=set(range(nl - a.top_layers, nl)) if a.top_layers else None)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    r = random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "train_log.jsonl"), "w")
    reader.m.train()
    nstep = 0
    for ep in range(a.epochs):
        order = list(range(len(recs)))
        r.shuffle(order)
        tot, cnt = 0.0, 0
        for b in range(0, len(order), a.pack):
            batch = [recs[i] for i in order[b:b + a.pack]]
            users = []
            for rec in batch:
                u = rec["prompt"]
                if a.variant == "ops" and r.random() < 0.5:
                    u = r.choice(OPS)(u, r)
                users.append(u)
            scores = score_packed(reader, [(u, rec["valid_actions"]) for u, rec in zip(users, batch)])
            loss = sum(record_loss_from_scores(s, rec) for s, rec in zip(scores, batch)) / len(batch)
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            nstep += 1
            tot += float(loss) * len(batch)
            cnt += len(batch)
            if nstep % 10 == 0:
                log.write(json.dumps({"epoch": ep, "records": b + len(batch), "mean_loss": tot / cnt,
                                      "cpu_s": time.process_time() - t0}) + "\n")
                log.flush()
                tot, cnt = 0.0, 0
    sd = lora_state(reader.m)
    path = os.path.join(a.out, "adapter.pt")
    torch.save(sd, path)
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    json.dump({"args": vars(a), "trainable_params": sum(v.numel() for v in sd.values()), "adapter_sha256": h,
               "base_params": sum(p.numel() for n, p in reader.m.named_parameters() if not p.requires_grad),
               "train_cpu_s": time.process_time() - t0, "n_records": len(recs), "optimizer_steps": nstep,
               "solved": sum(x["solved"] for x in recs)}, open(os.path.join(a.out, "train_meta.json"), "w"),
              indent=1)
    print(json.dumps({"saved": path, "sha256": h, "cpu_s": time.process_time() - t0}))


def evaluate(a) -> None:
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(snapshot(a.model), dtype=torch.float32)
    if a.adapter:
        load_lora(m, a.adapter, a.rank, a.alpha)
    m.eval()
    reader = Reader(a.model, model_obj=m)
    reader.set_system(a.system)
    views = [json.loads(x) for x in open(a.views)]
    if a.families:
        fams = set(a.families.split(","))
        views = [v for v in views if v["id"].split("-")[0] in fams]
    with open(a.out, "w") as f:
        for v in views:
            t = time.process_time()
            res = reader.answer(v)
            f.write(json.dumps({"id": v["id"], **res, "cpu_s": time.process_time() - t}) + "\n")
    print(json.dumps({"n": len(views), "out": a.out}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--model", default="SmolLM2-135M")
    ap.add_argument("--records", default="")
    ap.add_argument("--setup", default="")
    ap.add_argument("--variant", default="base", choices=["base", "ops"])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--solved-only", action="store_true", help="ablation: train on verified records only")
    ap.add_argument("--majority-keep", type=int, default=0, help="subsample the most frequent verified action")
    ap.add_argument("--top-layers", type=int, default=0, help="adapt only the top k decoder layers (0 = all)")
    ap.add_argument("--pack", type=int, default=4, help="records per optimizer step, packed in one sequence")
    ap.add_argument("--system", default="Decide the case. Reply with exactly one action.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--views", default="")
    ap.add_argument("--families", default="")
    a = ap.parse_args()
    train(a) if a.cmd == "train" else evaluate(a)


if __name__ == "__main__":
    main()
