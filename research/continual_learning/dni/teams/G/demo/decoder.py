"""Shared syntax-only decoder (DEMO_DESIGN.md §3.5, §7.3): identical for every arm, no domain logic.

It only (a) enumerates the valid answer strings a view lists and scores each by the model's own token log-probability
given the prompt, and (b) greedily decodes a whole number under the grammar [0-9]{1,6} (thousands commas tolerated and
stripped). Primary choice = highest MEAN token log-prob (the design's rule); the SUM rule is recorded alongside as a
diagnostic from the same forward pass.

Efficiency: the system text (manual [+ oracle policy]) is prefilled once and its KV cache is reused for every item by
cropping; all candidate continuations of one item are scored in ONE forward pass with a tree-shaped 4-D attention mask
(each candidate attends to the prompt and to its own earlier tokens only). `selftest()` checks this equals naive
per-candidate scoring.
"""
from __future__ import annotations

import glob
import os

import torch

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

MODELS = {"SmolLM2-135M": "models--HuggingFaceTB--SmolLM2-135M-Instruct",
          "SmolLM2-360M": "models--HuggingFaceTB--SmolLM2-360M-Instruct",
          "Qwen3-0.6B": "models--Qwen--Qwen3-0.6B", "Qwen3-1.7B": "models--Qwen--Qwen3-1.7B"}


def snapshot(name: str) -> str:
    if os.path.isdir(name):
        return name
    return glob.glob(f"/workspace/.hf_home/hub/{MODELS[name]}/snapshots/*/")[0]


class Reader:
    def __init__(self, model: str, model_obj=None, tok=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        path = snapshot(model)
        self.name = model
        self.tok = tok or AutoTokenizer.from_pretrained(path)
        self.m = model_obj or AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
        self.m.eval()
        self.qwen = "qwen" in path.lower()
        self.eot = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.digit_ids = [self.tok.convert_tokens_to_ids(str(d)) for d in range(10)]
        self.comma_id = self.tok.convert_tokens_to_ids(",")
        self.cache = None
        self.prefix_ids: list = []

    # ------------------------------------------------------------------ prompt construction
    def _chat(self, system: str, user: str) -> str:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        kw = {"enable_thinking": False} if self.qwen else {}
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)

    def set_system(self, system: str) -> None:
        sentinel = "⁣USER⁣"
        full = self._chat(system, sentinel)
        self.system = system
        self.prefix_text = full[: full.index(sentinel)]
        self.prefix_ids = self.tok.encode(self.prefix_text, add_special_tokens=False)
        with torch.no_grad():
            out = self.m(torch.tensor([self.prefix_ids]), use_cache=True)
        self.cache = out.past_key_values

    def _encode(self, user: str) -> list:
        ids = self.tok.encode(self._chat(self.system, user), add_special_tokens=False)
        P = len(self.prefix_ids)
        if ids[:P] != self.prefix_ids:
            raise RuntimeError("prefix tokenisation mismatch")
        return ids[P:]

    def _extend(self, ids: list) -> torch.Tensor:
        """Run `ids` on top of the current cache; return logits of the last position."""
        L = self.cache.get_seq_length()
        with torch.no_grad():
            out = self.m(torch.tensor([ids]), past_key_values=self.cache, use_cache=True,
                         position_ids=torch.arange(L, L + len(ids))[None])
        self.cache = out.past_key_values
        return out.logits[0, -1]

    def _crop(self, n: int) -> None:
        self.cache.crop(n)

    # ------------------------------------------------------------------ scoring
    def _score(self, last_logits: torch.Tensor, cands: list) -> tuple:
        """Mean and sum token log-prob of each candidate token list continuing the cached context (tree attention)."""
        L = self.cache.get_seq_length()
        lp0 = torch.log_softmax(last_logits.float(), -1)
        flat_ids, pos, owner = [], [], []
        for i, c in enumerate(cands):
            for j, t in enumerate(c[:-1]):          # the last token's prediction is never needed as input
                flat_ids.append(t)
                pos.append(L + j)
                owner.append((i, j))
        sums = [float(lp0[c[0]]) for c in cands]
        lens = [len(c) for c in cands]
        if flat_ids:
            Q = len(flat_ids)
            mask = torch.full((1, 1, Q, L + Q), torch.finfo(torch.float32).min)
            mask[:, :, :, :L] = 0.0
            for q, (i, j) in enumerate(owner):
                for q2, (i2, j2) in enumerate(owner):
                    if i2 == i and j2 <= j:
                        mask[0, 0, q, L + q2] = 0.0
            with torch.no_grad():
                out = self.m(torch.tensor([flat_ids]), past_key_values=self.cache, use_cache=True,
                             attention_mask=mask, position_ids=torch.tensor([pos]))
            lps = torch.log_softmax(out.logits[0].float(), -1)
            for q, (i, j) in enumerate(owner):
                sums[i] += float(lps[q, cands[i][j + 1]])
            self._crop(L)
        means = [s / n for s, n in zip(sums, lens)]
        return means, sums

    def choose(self, user_prefix_logits, strings: list, lead: str = "") -> dict:
        cands = [self.tok.encode(lead + s, add_special_tokens=False) for s in strings]
        means, sums = self._score(user_prefix_logits, cands)
        bm = max(range(len(strings)), key=lambda i: (means[i], -i))
        bs = max(range(len(strings)), key=lambda i: (sums[i], -i))
        return {"pred": strings[bm], "pred_sum": strings[bs], "mean": [m.hex() for m in means],
                "sum": [s.hex() for s in sums]}

    def number(self, last_logits: torch.Tensor, max_digits: int = 6) -> dict:
        out_ids, digits = [], 0
        logits = last_logits
        L0 = self.cache.get_seq_length()
        while True:
            allowed = list(self.digit_ids) if digits < max_digits else []
            if digits >= 1 and out_ids[-1] in self.digit_ids:
                allowed += [self.eot]
                if digits < max_digits:
                    allowed += [self.comma_id]
            if not allowed:
                break
            sub = logits[allowed]
            t = allowed[int(torch.argmax(sub))]
            if t == self.eot:
                break
            out_ids.append(t)
            digits += t in self.digit_ids
            logits = self._extend([t])
        self._crop(L0)
        s = self.tok.decode(out_ids).replace(",", "")
        return {"pred": s}

    # ------------------------------------------------------------------ one view
    def answer(self, view: dict) -> dict:
        P = len(self.prefix_ids)
        ids = self._encode(view["prompt"])
        last = self._extend(ids)
        t = view["answer_type"]
        if t == "action":
            r = self.choose(last, view["valid_actions"])
        elif t == "index":
            r = self.choose(last, view["valid"])
        elif t == "number":
            r = self.number(last)
        elif t == "lines3":
            preds, preds_sum, det = [], [], []
            for i in range(1, 4):
                lead_ids = self.tok.encode(("" if i == 1 else "\n") + f"{i}.", add_special_tokens=False)
                last = self._extend(lead_ids)
                rr = self.choose(last, view["valid_actions"], lead=" ")
                preds.append(rr["pred"])
                preds_sum.append(rr["pred_sum"])
                det.append(rr)
                last = self._extend(self.tok.encode(" " + rr["pred"], add_special_tokens=False))
            r = {"pred": preds, "pred_sum": preds_sum, "lines": det}
        else:
            raise ValueError(t)
        self._crop(P)
        return r


def naive_scores(reader: Reader, user: str, strings: list) -> list:
    """Reference implementation (no cache, one sequence per candidate) used by selftest()."""
    base = reader.tok.encode(reader._chat(reader.system, user), add_special_tokens=False)
    out = []
    for s in strings:
        c = reader.tok.encode(s, add_special_tokens=False)
        ids = torch.tensor([base + c])
        with torch.no_grad():
            lp = torch.log_softmax(reader.m(ids).logits[0].float(), -1)
        out.append(sum(float(lp[len(base) - 1 + j, c[j]]) for j in range(len(c))) / len(c))
    return out


def selftest(model: str = "SmolLM2-135M") -> float:
    r = Reader(model)
    r.set_system("You sort items. Valid labels: alpha, beta:gamma_delta, epsilon:zeta_eta_theta.")
    strings = ["alpha", "beta:gamma_delta", "epsilon:zeta_eta_theta", "0", "1"]
    user = "Item 123 costs $500. Label it."
    last = r._extend(r._encode(user))
    res = r.choose(last, strings)
    r._crop(len(r.prefix_ids))
    ref = naive_scores(r, user, strings)
    err = max(abs(float.fromhex(a) - b) for a, b in zip(res["mean"], ref))
    return err


if __name__ == "__main__":
    import sys
    print("max |tree - naive| mean-logprob error:", selftest(sys.argv[1] if len(sys.argv) > 1 else "SmolLM2-135M"))
