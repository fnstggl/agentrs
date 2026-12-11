"""Team J experiment E3: confirm CUAWright Skill Factory's synthesis path with DeepSeek.

Part A (offline, no network): can the module's LLM door be pointed at an OpenAI-compatible
chat-completions endpoint (https://api.deepseek.com) through its own model classes?
Part B (ONE real call, cap $0.20): manual-mode `evolve` (verify=off) on the three recorded
Google-Flights trajectories, with the module's LLM routed through swm.llm.LLMClient so the
spend is recorded in swm/results/cost_ledger.jsonl.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/home/user/agentrs/swm/src")

import cuawright.webwright.skill_factory as SF
from cuawright.webwright.skill_factory import configure_llm
from cuawright.webwright.skill_factory.library import Library
import cuawright.webwright.skill_factory.update as U
from cuawright.webwright.models import get_model

OUT = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    OUT.append(s)


# ---------------------------------------------------------------- Part A: offline
log("== Part A: native model classes vs DeepSeek (no network)")
try:
    m = get_model({"model_class": "openai", "model_name": "deepseek-flash",
                   "openai_endpoint": "https://api.deepseek.com/chat/completions", "openai_api_key": "dummy"})
    m._post_url()
    log("openai class: accepted (unexpected)")
except Exception as e:
    log("openai class + chat/completions URL ->", type(e).__name__, str(e)[:120])
m = get_model({"model_class": "openrouter", "model_name": "deepseek-flash",
               "openrouter_endpoint": "https://api.deepseek.com/chat/completions", "openrouter_api_key": "dummy",
               "max_output_tokens": 16000})
msgs = [m.format_message(role="system", content="S"), m.format_message(role="user", content="U")]
pl = m._build_text_payload(msgs)
log("openrouter class post URL:", m._post_url(), "| text payload keys:", sorted(pl), "| messages:", pl["messages"])
# env-var door (llm._model) only forwards *openai_endpoint*; with SKILL_MODEL_CLASS=openrouter it is dropped
os.environ.update({"SKILL_MODEL_CLASS": "openrouter", "SKILL_MODEL_ENDPOINT": "https://api.deepseek.com/chat/completions",
                   "SKILL_MODEL_NAME": "deepseek-flash", "OPENROUTER_API_KEY": os.environ.get("OPENROUTER_API_KEY", "dummy")})
import cuawright.webwright.skill_factory.llm as SL
SL._DEFAULT_MODEL = None
mm = SL._model()
log("env door with SKILL_MODEL_CLASS=openrouter -> class", type(mm).__name__, "| endpoint actually used:", mm._post_url())
for k in ("SKILL_MODEL_CLASS", "SKILL_MODEL_ENDPOINT", "SKILL_MODEL_NAME"):
    os.environ.pop(k)

# ---------------------------------------------------------------- Part B: one real call
from swm.llm import LLMClient  # noqa: E402


class SwmModelAdapter:
    """Duck-typed webwright Model: format_message + __call__(messages, max_output_tokens)."""

    def __init__(self, client):
        self.client = client
        self.results = []

    def format_message(self, *, role, content, **_):
        return {"role": role, "content": content}

    def __call__(self, messages, max_output_tokens=None, **_):
        res = self.client.chat(messages, purpose="skill_synth", max_tokens=max_output_tokens or 4096,
                               meta={"team": "J", "what": "cuawright _refine on 3 recorded flights solves"})
        self.results.append(res)
        return res.text


if "--call" not in sys.argv:
    Path(sys.argv[1]).write_text("\n".join(OUT) + "\n")
    sys.exit(0)

client = LLMClient("ds-flash", run_id="archJ-cuawright-synth", run_cap_usd=0.20, thinking=False, timeout_s=600)
adapter = SwmModelAdapter(client)
configure_llm(adapter)

EX = Path(SF.__file__).parent / "examples" / "trajectories"
P = {
    "lax_ord": {"origin_city": "Los Angeles", "origin_code": "LAX", "destination_city": "Chicago", "destination_code": "ORD", "date": "2026-08-15"},
    "sea_jfk": {"origin_city": "Seattle", "origin_code": "SEA", "destination_city": "New York", "destination_code": "JFK", "date": "2026-08-15"},
    "sfo_bos": {"origin_city": "San Francisco", "origin_code": "SFO", "destination_city": "Boston", "destination_code": "BOS", "date": "2026-08-15"},
}
manifest = {
    "template": "What is the earliest nonstop flight from {{origin_city}} ({{origin_code}}) to {{destination_city}} ({{destination_code}}) on {{date}} (one-way)? Return the answer as a list: [flight_number, airline, departure_time], e.g. [\"AS 336\", \"Alaska\", \"6:00 AM\"].",
    "runs": [{"dir": str(EX / k), "admit": True, "params": v, "verdict": "skip", "site": "www.google.com",
              "start_url": "https://www.google.com/flights",
              "output_schema": {"type": "array", "items": {"type": "string"}}} for k, v in P.items()],
}
lib_root = Path(sys.argv[2])
traces = U.traces_from_manifest(manifest)
log("\n== Part B: evolve(verify=off) on", len(traces), "recorded solves; library:", lib_root)
cl = U.evolve(traces, Library(lib_root), verify="off")
log("changelog:", json.dumps(cl))
u = client.total
log(f"LLM usage: calls={u.calls} prompt={u.prompt_tokens} cached={u.cached_tokens} completion={u.completion_tokens} "
    f"reasoning={u.reasoning_tokens} cost_usd={u.cost_usd:.5f} latency_s={u.latency_s:.1f}")
Path(sys.argv[1]).write_text("\n".join(OUT) + "\n")
