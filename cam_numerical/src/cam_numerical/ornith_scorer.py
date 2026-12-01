"""Frozen Ornith-1.5-9B as (i) a contextual representation and (ii) a prior over a candidate set (N5).

For one decision context — CAM Live's native agent prompt (objective, every earlier tool call with its tool response,
the latest observation; ``cam_reuse.path_a.ornith_policy.OrnithPolicy.messages``) — this returns

* ``hidden``: the last prompt token's hidden state at selected layers (the representation Ornith itself acts from,
  with the whole episode history in context — spec 5D/5E), and
* ``logp``: log p_Ornith(candidate completion | prompt) for every candidate, where the completion is the candidate's
  native tool call rendered by Ornith's own chat template (so p is the probability Ornith's sampler would assign to
  emitting exactly that call). One prefill per prompt; the candidates are scored by expanding the prompt cache.

Ornith's weights are never changed here. The acting / data-collection loop is ``scripts/collect_ornith_servicelab.py``.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch

from . import HOME  # noqa: F401
from cam_reuse.path_a.ornith_policy import OrnithPolicy, ORNITH, ORNITH_REV  # noqa: E402
from cam_reuse.path_a.servicelab_runner import TOOLS  # noqa: E402
from cam_reuse.experience import Candidate  # noqa: E402


def call_of(c: Candidate) -> Dict:
    return {"name": c.op, "arguments": {k: str(v) for k, v in c.args.items()}}


def _repeat_cache(cache, n: int) -> None:
    """Expand a (hybrid) cache n times along the batch dimension. Attention layers use transformers' own
    ``batch_repeat_interleave``; Gated DeltaNet layers (``LinearAttentionLayer``, which lacks it in transformers 5.24)
    get their convolution and recurrent states repeated the same way."""
    for layer in cache.layers:
        try:
            layer.batch_repeat_interleave(n)
        except AttributeError:
            for states in (layer.conv_states, layer.recurrent_states):
                for k, v in list(states.items()):
                    if isinstance(v, torch.Tensor):
                        states[k] = v.repeat_interleave(n, dim=0)


class OrnithScorer:
    def __init__(self, layers: Sequence[int] = (12, 20, 28, 32), device: str = "cuda"):
        self.pol = OrnithPolicy(device=device)
        self.tok, self.model = self.pol.tok, self.pol.model
        self.layers = list(layers)
        self.device = torch.device(device)
        self._compl_cache: Dict[str, List[int]] = {}

    # ------------------------------------------------------------------ prompts
    def prompt(self, objective: str, history: Sequence[Tuple[Dict, str]], observation: str, extra: str = "") -> str:
        return self.pol.render(self.pol.messages(objective, history, observation, extra_context=extra), TOOLS)

    def completion_ids(self, objective: str, cand: Candidate) -> List[int]:
        """Token ids of the assistant turn that emits exactly this tool call (Ornith's chat template), i.e. the
        suffix of [prompt + assistant tool-call message] after the generation prompt. Independent of the history."""
        key = cand.text
        if key in self._compl_cache:
            return self._compl_cache[key]
        msgs = self.pol.messages(objective, [], "x")
        pre = self.pol.render(msgs, TOOLS)
        full = self.tok.apply_chat_template(
            msgs + [{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": call_of(cand)}]}],
            tools=TOOLS, tokenize=False, add_generation_prompt=False, enable_thinking=self.pol.thinking)
        if not full.startswith(pre):
            raise RuntimeError("chat template: the assistant turn does not extend the generation prompt")
        suffix = full[len(pre):]
        if suffix.endswith("<|im_end|>\n"):       # generation stops at <|im_end|>; the template's newline is not
            suffix = suffix[:-1]                  # something the sampler emits
        ids = self.tok(suffix, add_special_tokens=False)["input_ids"]
        self._compl_cache[key] = ids
        return ids

    # ------------------------------------------------------------------ scoring
    @torch.no_grad()
    def score(self, prompt: str, completions: Sequence[List[int]]) -> Tuple[torch.Tensor, torch.Tensor]:
        """(hidden [n_layers, d] float16 on CPU, logp [A] float32 on CPU) for one prompt."""
        enc = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        out = self.model(**enc, use_cache=True, output_hidden_states=True, logits_to_keep=1)
        hs = out.hidden_states                     # tuple (embeddings, layer 1 .. layer N)
        hidden = torch.stack([hs[l][0, -1] for l in self.layers]).to(torch.float16).cpu()
        first_lp = out.logits[0, -1].float().log_softmax(-1)              # next-token distribution
        del hs
        A = len(completions)
        L = max(len(c) for c in completions)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        ids = torch.full((A, L), pad, dtype=torch.long, device=self.device)
        msk = torch.zeros((A, L), dtype=torch.long, device=self.device)
        for i, c in enumerate(completions):
            ids[i, :len(c)] = torch.tensor(c, device=self.device)
            msk[i, :len(c)] = 1
        cache = out.past_key_values
        _repeat_cache(cache, A)
        n0 = enc["input_ids"].shape[1]
        attn = torch.cat([torch.ones((A, n0), dtype=torch.long, device=self.device), msk], 1)
        pos = (torch.arange(L, device=self.device) + n0).unsqueeze(0).expand(A, L)
        out2 = self.model(input_ids=ids, attention_mask=attn, past_key_values=cache, position_ids=pos, use_cache=True)
        tok_lp = torch.zeros((A, L), device=self.device)
        tok_lp[:, 0] = first_lp[ids[:, 0]]
        if L > 1:                                  # log p(token j+1) = logit - logsumexp, one candidate at a time
            for i in range(A):                     # (a float [A, L, V] log-softmax is >1 GB with this vocabulary)
                lg = out2.logits[i, :-1].float()
                tok_lp[i, 1:] = lg.gather(-1, ids[i, 1:].unsqueeze(-1)).squeeze(-1) - torch.logsumexp(lg, -1)
        logp = (tok_lp * msk).sum(1).float().cpu()
        del out, out2, cache
        return hidden, logp

    @property
    def info(self) -> Dict[str, str]:
        return {"backbone": ORNITH, "revision": ORNITH_REV, "layers": ",".join(map(str, self.layers))}
