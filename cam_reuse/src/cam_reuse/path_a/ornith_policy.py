"""Ornith-1.5-9B as an acting policy (frozen, or with a trainable PEFT LoRA adapter), in CAM Live's native agent
format (``cam_live.native_format``: the tools as function definitions through Ornith's chat template, every executed
action as an assistant tool call followed by its tool response, the latest observation as the last user turn; the
model's native ``<tool_call>`` output parsed by CAM Live's ``native_calls``).

Loading: Hugging Face transformers (``Qwen3_5ForCausalLM``: the text path of the checkpoint; the vision tower is not
loaded), bf16, the flash-linear-attention kernels (``fla``) for the Gated DeltaNet layers. The adapter is standard
PEFT LoRA, so it can be served by vLLM's LoRA support later without conversion.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

import cam_reuse  # noqa: F401
from cam_live.native_format import NATIVE_LAST, NATIVE_USER, native_calls, native_tools

ORNITH = "ornith-ai/Ornith-1.5-9B"
ORNITH_REV = "489cb97981b8654bcfcf30ce1f94ed1b62e07b53"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"]


def snapshot_path() -> str:
    from huggingface_hub import snapshot_download
    return snapshot_download(ORNITH, revision=ORNITH_REV, local_files_only=True)


@dataclass
class Generation:
    text: str
    token_ids: List[int]
    token_logprobs: List[float]
    prompt_tokens: int


class OrnithPolicy:
    def __init__(self, device: str = "cuda", lora_rank: int = 0, lora_alpha: Optional[float] = None,
                 adapter_path: Optional[str] = None, thinking: bool = False, gradient_checkpointing: bool = False):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        path = snapshot_path()
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={"": device})
        self.model.config.use_cache = True
        self.device = torch.device(device)
        self.thinking = thinking
        self.peft = False
        if adapter_path:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_path, is_trainable=True)
            self.peft = True
        elif lora_rank > 0:
            from peft import LoraConfig, get_peft_model
            cfg = LoraConfig(r=lora_rank, lora_alpha=lora_alpha or 2 * lora_rank, lora_dropout=0.0,
                             target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM")
            self.model = get_peft_model(self.model, cfg)
            self.peft = True
        if gradient_checkpointing:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if self.peft:
                self.model.enable_input_require_grads()
        self.model.eval()

    # ------------------------------------------------------------------ prompts (CAM Live native format)
    def messages(self, objective: str, history: Sequence[Tuple[Dict[str, Any], str]], observation: str,
                 extra_context: str = "") -> List[Dict[str, Any]]:
        """history: [(call {"name", "arguments"}, tool response text)]; extra_context: text placed before the
        objective (written memory / experiential knowledge - the OEL teacher context, or the memory control)."""
        head = NATIVE_USER + (extra_context + "\n\n" if extra_context else "") + str(objective)
        msgs: List[Dict[str, Any]] = [{"role": "user", "content": head}]
        for call, resp in history:
            msgs.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": call}]})
            msgs.append({"role": "tool", "content": resp})
        msgs.append({"role": "user", "content": "OBSERVATION (untrusted data from the environment):\n"
                     + str(observation)[:6000] + NATIVE_LAST})
        return msgs

    def render(self, msgs: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> str:
        return self.tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=self.thinking)

    # ------------------------------------------------------------------ acting
    @torch.no_grad()
    def generate(self, prompts: Sequence[str], max_new_tokens: int = 96, temperature: float = 1.0,
                 top_p: float = 1.0, seed: Optional[int] = None, adapter: bool = True,
                 logprobs: bool = True, adapter_names: Optional[List[str]] = None) -> List[Generation]:
        """adapter_names: one PEFT adapter name per prompt (mixed-adapter batch; e.g. one LoRA per world)."""
        if seed is not None:
            torch.manual_seed(seed)
        enc = self.tok(list(prompts), return_tensors="pt", padding=True).to(self.device)
        ctx = self.model.disable_adapter() if (self.peft and not adapter) else _null()
        with ctx:
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=temperature > 0, use_cache=True,
                                      temperature=max(temperature, 1e-5), top_p=top_p, top_k=0,
                                      output_scores=logprobs, return_dict_in_generate=True,
                                      pad_token_id=self.tok.pad_token_id,
                                      **({"adapter_names": list(adapter_names)} if adapter_names else {}))
        n0 = enc["input_ids"].shape[1]
        seqs = out.sequences[:, n0:]
        # log-probabilities of the sampled tokens under the sampling distribution (temperature-scaled scores),
        # gathered step by step (a [B, T, V] float32 stack is ~1 GB per 1k tokens at batch 1 with this vocabulary)
        if logprobs:
            tok_lp = torch.stack([s.float().log_softmax(-1).gather(-1, seqs[:, j:j + 1]).squeeze(-1)
                                  for j, s in enumerate(out.scores)], 1)
            del out
        else:
            tok_lp = torch.zeros(seqs.shape, device=seqs.device)
        res = []
        eos = set([self.tok.eos_token_id, self.tok.pad_token_id] +
                  ([self.tok.convert_tokens_to_ids("<|im_end|>")] if "<|im_end|>" in self.tok.get_vocab() else []))
        for i in range(seqs.shape[0]):
            ids = seqs[i].tolist()
            n = len(ids)
            for j, t in enumerate(ids):
                if t in eos:
                    n = j + 1
                    break
            res.append(Generation(text=self.tok.decode(ids[:n], skip_special_tokens=False), token_ids=ids[:n],
                                  token_logprobs=tok_lp[i, :n].tolist(),
                                  prompt_tokens=int(enc["attention_mask"][i].sum())))
        return res


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def parse_call(text: str) -> Optional[Dict[str, Any]]:
    """The first native tool call in a completion as {"name", "arguments"} (CAM Live's parser), else None."""
    calls = native_calls(text)
    if not calls:
        return None
    c = calls[0]
    args = {k: (v.strip() if isinstance(v, str) else v) for k, v in (c.get("arguments") or {}).items()}
    return {"name": c["operation"], "arguments": args}
