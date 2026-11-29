"""Frozen pretrained generators for the arm-A backbone comparison (Workstream A of the operator redirection of
2026-11-29b, section 2): another model than the agent's own backbone writes the next action itself, in

* ``cam`` format: the agent's proposer prompt text (instructions, objective, tool list, OWN RECORDS, observation
  digest) wrapped in the model's own chat template, actions as JSON lines (CAM's action schema), or
* ``native`` format: the model's native agent format: the tools through its chat template as function
  definitions (the environment's own JSON Schemas), the objective as the user turn, every executed action of the
  OWN RECORDS as an assistant tool call with its tool response (the same text as in OWN RECORDS), the observation
  digest as the last user turn; the model's native tool call is mapped onto CAM's action schema (operation =
  function name, arguments = its arguments) and parsed by the same strict parser.

Both formats carry the same information (``inputs_sha256`` hashes the objective, tool list, records and digest the
generator was given, so paired arms can be checked at decision 0 although their prompt texts differ). Reasoning:
the model's own thinking format with a token budget; a reasoning cut by the budget is closed and the answer is
generated after it (the same budget for every model). The model is loaded from its pinned local snapshot only
(``local_files_only``); remote code only when asked for (a reviewed snapshot) and only that snapshot's files.

Nothing here is used by the live agent; :class:`FrozenProposer` replaces arm A's proposer in
``eval.competence``."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

#: sampling each model's card recommends (native runs); the CAM-format runs use the proposer's own settings
RECOMMENDED = {"qwen3": {"think": (0.6, 0.95, 20), "plain": (0.7, 0.8, 20)},
               "qwen3_5": {"think": (1.0, 0.95, 0), "plain": (0.7, 0.8, 20)},
               "nanbeige": {"think": (0.6, 0.95, 0), "plain": (0.6, 0.95, 0)}}


def local_snapshot(repo: str, revision: str = "") -> str:
    """The local snapshot directory of ``repo`` at ``revision`` in the HF cache (refs/main when not given)."""
    base = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub",
                        "models--" + repo.replace("/", "--"))
    rev = revision or open(os.path.join(base, "refs", "main")).read().strip()
    path = os.path.join(base, "snapshots", rev)
    if not os.path.isfile(os.path.join(path, "config.json")):
        raise FileNotFoundError(f"no local snapshot of {repo} at {rev}")
    return path


class FrozenLM:
    """A pretrained causal LM from its pinned local snapshot, bf16 on ``device``, used without gradients."""

    def __init__(self, repo: str, revision: str = "", *, remote_code: bool = False, device: str = "cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.repo, self.revision, self.device = repo, revision, device
        self.path = local_snapshot(repo, revision)
        with open(os.path.join(self.path, "config.json")) as f:
            self.config = json.load(f)
        self.model_type = str(self.config.get("model_type", ""))
        t0 = time.time()
        if remote_code:
            # the reviewed Nanbeige code calls DynamicCache.get_max_length (transformers <= 4.47; removed later);
            # for a dynamic cache it returned None (no maximum) - provided here, nothing else is changed
            from transformers import DynamicCache
            if not hasattr(DynamicCache, "get_max_length"):
                DynamicCache.get_max_length = lambda self: None
        self.tok = AutoTokenizer.from_pretrained(self.path, local_files_only=True, trust_remote_code=bool(remote_code))
        if self.model_type == "qwen3_5":                  # image-text-to-text checkpoint, used for text only
            from transformers import Qwen3_5ForConditionalGeneration as M
            self.lm = M.from_pretrained(self.path, local_files_only=True, dtype=torch.bfloat16, device_map=device)
        else:
            kw = {"dtype": torch.bfloat16} if not remote_code else {"torch_dtype": torch.bfloat16}
            self.lm = AutoModelForCausalLM.from_pretrained(self.path, local_files_only=True, device_map=device,
                                                           trust_remote_code=bool(remote_code), **kw)
        self.lm.eval()
        self.load_s = time.time() - t0
        fam = "qwen3_5" if self.model_type.startswith("qwen3_5") else (
            "nanbeige" if "nanbeige" in self.model_type else "qwen3")
        self.family = fam

    def info(self) -> Dict[str, Any]:
        n = sum(p.numel() for p in self.lm.parameters())
        return {"repo": self.repo, "revision": self.revision, "model_type": self.model_type, "params": int(n),
                "load_s": round(self.load_s, 1)}

    def n_tokens(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False).input_ids)

    def chat(self, messages: Sequence[Dict[str, Any]], *, tools: Any = None, thinking: bool = False) -> str:
        kw = {"tools": list(tools)} if tools else {}
        return self.tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True,
                                            enable_thinking=bool(thinking), **kw)

    def sample(self, prompt: str, *, n: int = 1, max_new: int = 384, temperature: float = 0.7, top_p: float = 1.0,
               top_k: int = 0, seed: int = 0) -> List[str]:
        import torch
        ids = self.tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
        torch.manual_seed(int(seed))
        with torch.no_grad():
            # use_cache explicitly: Ornith-1.5-9B's config.json sets "use_cache": false (measured: without the cache
            # every new token recomputes the whole prompt, 0.5 s per token on a 2.4k-token prompt instead of ~0.07 s)
            out = self.lm.generate(ids, do_sample=True, temperature=float(temperature), top_p=float(top_p),
                                   top_k=int(top_k), max_new_tokens=int(max_new), num_return_sequences=int(n),
                                   use_cache=True,
                                   pad_token_id=self.tok.pad_token_id if self.tok.pad_token_id is not None
                                   else self.tok.eos_token_id)
        return [self.tok.decode(o[ids.shape[1]:], skip_special_tokens=False) for o in out]


def _clean(t: str) -> str:
    for s in ("<|im_end|>", "<|endoftext|>", "</s>"):
        t = t.replace(s, "")
    return t


def close_think(p1: str, body: str) -> str:
    """The answer prompt after a (possibly budget-cut) reasoning: the template may already have opened <think>."""
    return (p1 if p1.rstrip().endswith("<think>") else p1 + "<think>\n") + body + "\n</think>\n\n"


from ..native_format import (NATIVE_LAST, NATIVE_USER, inputs_sha256, native_calls,  # noqa: E402,F401
                             native_messages, native_tools, records_of)


class FrozenProposer:
    """Arm A's proposer over a :class:`FrozenLM` (``propose`` has ``agent.AgentProposer.propose``'s signature).
    ``fmt``: ``"cam"`` | ``"native"``; ``think_tokens`` 0 = the model's non-thinking turn."""

    def __init__(self, lm: FrozenLM, base: Any, *, fmt: str = "native", think_tokens: int = 0,
                 max_new_tokens: int = 384, sampling: Optional[Tuple[float, float, int]] = None):
        self.lm, self.base, self.fmt = lm, base, fmt
        self.think_tokens, self.max_new_tokens = int(think_tokens), int(max_new_tokens)
        rec = RECOMMENDED.get(lm.family, RECOMMENDED["qwen3"])["think" if think_tokens else "plain"]
        self.sampling = tuple(sampling) if sampling else (rec if fmt == "native" else
                                                           (float(getattr(base, "temperature", 0.7)), 1.0, 0))
        self.desc_chars = getattr(base, "desc_chars", 0)
        self.keep_prompt = True
        self._calls = 0

    def __getattr__(self, name: str) -> Any:            # anything else (prompt pieces, settings) from CAM's proposer
        return getattr(self.base, name)

    def propose(self, tools: Sequence[Any], observation_digest: str, *, objective: str = "", latent: Any = None,
                k: Optional[int] = None, id_prefix: str = "act", seed: Optional[int] = None,
                num_return_sequences: Optional[int] = None, memory: str = "", **_: Any) -> Any:
        from ..agent import normalise_proposal
        from ..predict.candidates import PROV_BACKBONE, ProposalResult, parse_actions
        tools = list(tools)
        tmap = {t.name: t for t in tools}
        avail = [t for t in tools if t.available]
        self._calls += 1
        seed = self._calls if seed is None else int(seed)
        n = max(1, int(num_return_sequences or 1))
        temp, top_p, top_k = self.sampling
        if self.fmt == "native":
            msgs = native_messages(objective, memory, observation_digest)
            ftools = native_tools(avail)
        else:
            text = self.base.prompt(avail, observation_digest, objective, k, memory=memory)
            msgs, ftools = [{"role": "user", "content": text}], None
        t0 = time.perf_counter()
        thinking: List[str] = []
        finished: List[bool] = []
        if self.think_tokens > 0:
            p1 = self.lm.chat(msgs, tools=ftools, thinking=True)
            first = self.lm.sample(p1, n=n, max_new=self.think_tokens, temperature=temp, top_p=top_p, top_k=top_k,
                                   seed=seed)
            texts = []
            for t in first:
                body = t.split("</think>")[0].replace("<think>", "").strip()
                thinking.append(body)
                finished.append("</think>" in t)
                texts += self.lm.sample(close_think(p1, body), n=1, max_new=self.max_new_tokens, temperature=temp,
                                        top_p=top_p, top_k=top_k, seed=seed + 1)
            prompt = p1
        else:
            prompt = self.lm.chat(msgs, tools=ftools, thinking=False)
            texts = self.lm.sample(prompt, n=n, max_new=self.max_new_tokens, temperature=temp, top_p=top_p,
                                   top_k=top_k, seed=seed)
        seconds = time.perf_counter() - t0
        texts = [_clean(t) for t in texts]
        actions, rejections, notes = [], [], {}
        n_items = 0
        for t in texts:
            if self.fmt == "native":
                items = native_calls(t)
                lines = [json.dumps(normalise_proposal(x, tmap, notes)) for x in items]
            else:
                items = []
                lines = []
                for ln in t.split("\n"):
                    ln = ln.strip()
                    if not ln.startswith("{"):
                        continue
                    try:
                        obj = json.loads(ln, strict=False)
                    except ValueError:
                        lines.append(ln)
                        continue
                    for x in (obj if isinstance(obj, list) else [obj]):
                        lines.append(json.dumps(normalise_proposal(x, tmap, notes)))
            res = parse_actions("\n".join(lines), tools, provenance=PROV_BACKBONE, id_prefix=id_prefix)
            seen = {a.action_id for a in actions}
            actions += [a for a in res.actions if a.action_id not in seen]
            rejections += res.rejections
            n_items += res.n_items
        reasons: Dict[str, int] = {}
        for r in rejections:
            reasons[r.reason] = reasons.get(r.reason, 0) + 1
        stats = {"generator": self.lm.info(), "format": self.fmt, "think_tokens_budget": self.think_tokens,
                 "sampling": {"temperature": temp, "top_p": top_p, "top_k": top_k}, "seconds": round(seconds, 2),
                 "n_items": n_items, "n_backbone_valid": len(actions), "rejection_reasons": reasons,
                 "normalised": notes, "prompt_chars": len(prompt), "prompt_tokens": self.lm.n_tokens(prompt),
                 "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                 "inputs_sha256": inputs_sha256(objective, avail, memory, observation_digest),
                 "prompt_tools": [t.name for t in avail], "raw": [t[:3000] for t in texts],
                 "thinking": [b[:3000] for b in thinking] if thinking else None, "think_finished": finished or None,
                 "prompt_text": prompt}
        return ProposalResult(actions, stats, rejections, texts)
