"""vLLM as Ornith's rollout engine for CAM Reuse (fast sampling with LoRA; training stays on transformers + PEFT).

* ``export_for_vllm``: our PEFT adapters are saved from Ornith loaded as a text-only causal LM (``model.layers.*``);
  vLLM serves the checkpoint's own architecture (``Qwen3_5ForConditionalGeneration``, ``model.language_model.*``),
  so the keys are renamed. Without this vLLM matches no module and silently serves the base model (observed), which
  ``VllmServer.load_lora`` guards against by checking that the adapter changes a probe's log-probabilities.
* ``VllmServer``: a vLLM OpenAI-compatible server in its own venv (``/workspace/cam-reuse/venvs/vllm``, vLLM 0.26.0
  cu129 wheel, torch 2.11 cu128) on the GPU this process was given, with runtime LoRA loading and sleep mode
  (level 1: weights to CPU, KV cache freed) so a trainer can use the same GPU between rollout phases.
* ``VllmPolicy``: the acting interface of ``OrnithPolicy`` (messages / render / generate / tok) over HTTP; prompts
  are sent as token ids (the trainer's tokenisation is exactly the one sampled from), responses come back as token
  ids with the sampled tokens' log-probabilities (raw distribution = the sampling distribution at temperature 1).
"""
from __future__ import annotations

import atexit
import json
import os
import shutil
import socket
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .ornith_policy import Generation, OrnithPolicy, snapshot_path

VLLM_PY = "/workspace/cam-reuse/venvs/vllm/bin/python"
_SRC_PREFIX = "base_model.model.model.layers."
_DST_PREFIX = "base_model.model.model.language_model.layers."


def export_for_vllm(adapter_dir: str, out_dir: str) -> str:
    from safetensors.torch import load_file, save_file
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sd = load_file(str(Path(adapter_dir) / "adapter_model.safetensors"))
    new = {}
    for k, v in sd.items():
        if not k.startswith(_SRC_PREFIX):
            raise ValueError(f"unexpected adapter key {k}")
        new[_DST_PREFIX + k[len(_SRC_PREFIX):]] = v.contiguous()
    save_file(new, str(out / "adapter_model.safetensors"))
    shutil.copy(Path(adapter_dir) / "adapter_config.json", out / "adapter_config.json")
    return str(out)


def _die_with_parent():
    """The server (and the engine core it spawns, via its own handling) must not outlive the process that owns it:
    an orphaned server keeps the GPU (observed)."""
    import ctypes
    import signal
    ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)          # PR_SET_PDEATHSIG


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class VllmServer:
    def __init__(self, *, log: str, gpu_mem: float = 0.92, max_num_seqs: int = 32, max_model_len: int = 8192,
                 max_lora_rank: int = 16, sleep_mode: bool = True, port: Optional[int] = None):
        self.port = port or _free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.model = snapshot_path()
        self.loras: Dict[str, str] = {}
        env = dict(os.environ, VLLM_ALLOW_RUNTIME_LORA_UPDATING="True", VLLM_SERVER_DEV_MODE="1",
                   HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1")
        env.pop("PYTHONPATH", None)
        argv = [VLLM_PY, "-m", "vllm.entrypoints.openai.api_server", "--model", self.model, "--served-model-name",
                "base", "--host", "127.0.0.1", "--port", str(self.port), "--dtype", "bfloat16",
                "--gpu-memory-utilization", str(gpu_mem), "--max-model-len", str(max_model_len),
                "--max-num-seqs", str(max_num_seqs), "--max-num-batched-tokens", "4096", "--enable-prefix-caching",
                "--enable-lora", "--max-lora-rank", str(max_lora_rank), "--max-loras", "4",
                "--limit-mm-per-prompt", json.dumps({"image": 0, "video": 0}), "--seed", "0"] + \
            (["--enable-sleep-mode"] if sleep_mode else [])
        self.proc = subprocess.Popen(argv, stdout=open(log, "a"), stderr=subprocess.STDOUT, env=env, cwd="/tmp",
                                     preexec_fn=_die_with_parent)
        atexit.register(self.close)
        try:
            self._wait_ready()
        except BaseException:
            self.close()
            raise
        self.asleep = False

    def _req(self, path: str, body: Optional[Dict[str, Any]] = None, method: str = "POST", timeout: float = 600):
        data = json.dumps(body).encode() if body is not None else None
        r = urllib.request.Request(self.base + path, data=data, method=method,
                                   headers={"Content-Type": "application/json"} if data else {})
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            txt = resp.read().decode()
        try:
            return json.loads(txt) if txt else {}
        except ValueError:
            return {"text": txt}

    def _wait_ready(self, timeout: float = 1800):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vLLM server exited with {self.proc.returncode}")
            try:
                self._req("/health", method="GET", timeout=5)
                return
            except Exception:
                time.sleep(5)
        raise TimeoutError("vLLM server did not become ready")

    def sleep(self):
        if not self.asleep:
            self._req("/sleep?level=1")
            self.asleep = True

    def wake(self):
        if self.asleep:
            self._req("/wake_up")
            self.asleep = False

    def load_lora(self, name: str, adapter_dir: str, export_root: str, probe: Optional[Sequence[int]] = None):
        path = export_for_vllm(adapter_dir, str(Path(export_root) / name))
        self._req("/v1/load_lora_adapter", {"lora_name": name, "lora_path": path})
        self.loras[name] = path
        if probe:                                    # the adapter must change the model (guards a silent no-op)
            a = self.complete([probe], ["base"], temperature=0.0, max_tokens=8, logprobs=True, top=5)[0]
            b = self.complete([probe], [name], temperature=0.0, max_tokens=8, logprobs=True, top=5)[0]
            if a["token_ids"] == b["token_ids"] and all(abs(x - y) < 1e-6 for x, y in zip(a["logprobs"], b["logprobs"])):
                raise RuntimeError(f"LoRA {name} has no effect in vLLM (module names not matched?)")

    def unload_lora(self, name: str):
        if name in self.loras:
            self._req("/v1/unload_lora_adapter", {"lora_name": name})
            self.loras.pop(name)

    def complete(self, prompts: Sequence[Sequence[int]], models: Sequence[str], *, temperature: float = 1.0,
                 max_tokens: int = 128, seed: Optional[int] = None, logprobs: bool = True, top: int = 0,
                 stop_ids: Sequence[int] = (), workers: int = 64) -> List[Dict[str, Any]]:
        def one(i):
            body = {"model": models[i], "prompt": list(prompts[i]), "max_tokens": max_tokens,
                    "temperature": temperature, "top_p": 1.0, "skip_special_tokens": False,
                    "return_token_ids": True, "stop_token_ids": list(stop_ids), "include_stop_str_in_output": True}
            if logprobs:
                body["logprobs"] = top
            if seed is not None:
                body["seed"] = int(seed) * 1009 + i
            r = self._req("/v1/completions", body)
            c = r["choices"][0]
            lp = (c.get("logprobs") or {}).get("token_logprobs") or []
            return {"text": c["text"], "token_ids": list(c.get("token_ids") or []), "logprobs": [float(x) for x in lp],
                    "finish": c.get("finish_reason")}
        with ThreadPoolExecutor(max_workers=min(workers, max(1, len(prompts)))) as ex:
            return list(ex.map(one, range(len(prompts))))

    def close(self):
        if self.proc.poll() is not None:
            return
        try:
            self.proc.terminate()
            self.proc.wait(timeout=60)
        except Exception:
            self.proc.kill()


class VllmPolicy:
    """OrnithPolicy's acting interface, generation served by a VllmServer. ``adapter_names`` entries: a loaded LoRA
    name or "__base__"; ``adapter=True`` without names uses ``default_lora``."""
    peft = True

    def __init__(self, server: VllmServer, tok, thinking: bool = False, default_lora: Optional[str] = None):
        self.server, self.tok, self.thinking = server, tok, thinking
        self.default_lora = default_lora
        self.stop_ids = [i for i in {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")} if i is not None]

    messages = OrnithPolicy.messages
    render = OrnithPolicy.render

    def probe_ids(self) -> List[int]:
        r = self.tok.apply_chat_template([{"role": "user", "content": "Name a component of a web service."}],
                                         tokenize=True, add_generation_prompt=True, enable_thinking=False)
        return list(r["input_ids"] if hasattr(r, "keys") else r)

    def load_lora(self, name: str, adapter_dir: str, export_root: str, check: bool = True):
        self.server.load_lora(name, adapter_dir, export_root, probe=self.probe_ids() if check else None)

    def generate(self, prompts: Sequence[str], max_new_tokens: int = 96, temperature: float = 1.0,
                 top_p: float = 1.0, seed: Optional[int] = None, adapter: bool = True, logprobs: bool = True,
                 adapter_names: Optional[List[str]] = None) -> List[Generation]:
        ids = [self.tok(p, add_special_tokens=False).input_ids for p in prompts]
        if adapter_names:
            models = ["base" if n == "__base__" else n for n in adapter_names]
        else:
            models = [self.default_lora if (adapter and self.default_lora) else "base"] * len(prompts)
        outs = self.server.complete(ids, models, temperature=temperature, max_tokens=max_new_tokens, seed=seed,
                                    logprobs=logprobs, stop_ids=self.stop_ids)
        res = []
        for p, o in zip(ids, outs):
            lps = o["logprobs"] if logprobs else [0.0] * len(o["token_ids"])
            res.append(Generation(text=self.tok.decode(o["token_ids"], skip_special_tokens=False),
                                  token_ids=o["token_ids"], token_logprobs=lps[:len(o["token_ids"])],
                                  prompt_tokens=len(p)))
        return res
