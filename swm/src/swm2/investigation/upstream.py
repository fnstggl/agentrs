"""Loads third-party research code from separate checkouts at pinned commits. Nothing of theirs is copied into this repository.

``fetch()`` clones what is missing. Every loader checks the commit and refuses modified files. The only replaced parts are boundaries that need a
GPU or report to a web service; they are listed in results/swm3/investigation/UPSTREAM_IMPLEMENTATIONS.md.
"""
from __future__ import annotations

import contextlib
import importlib
import importlib.util
import os
import subprocess
import sys
import types

import torch

ROOT = os.environ.get("AGENTRS_UPSTREAM", "/home/user")
PINS = {"sapientinc/hrm-text": "aaa948ea674fd84b7bc455c9cfb455ecfefdf914", "zgcagi/recurloop": "c09c0768f03eb2798aa5ecbb83811c8275ff08ce",
        "mbzuai-oryx/loopedwsp": "faa5fa4f7fc5c0d82a7a47895ad7521d9cbc40dd", "microsoft/ticl": "4d60af2dcec2182b389d24bc889a0a32b7984e37",
        "rssalessio/icpe": "032a7deddf9266361e8ac0be95bb081585a53ff0", "facebookresearch/jepa": "51c59d518fc63c08464af6de585f78ac0c7ed4d5"}


def fetch():
    for slug, sha in PINS.items():
        d = os.path.join(ROOT, slug)
        if not os.path.isdir(os.path.join(d, ".git")):
            subprocess.run(["git", "clone", "-q", "--depth", "1", f"https://github.com/{slug}", d], check=True, env=dict(os.environ, GIT_LFS_SKIP_SMUDGE="1"))
        subprocess.run(["git", "-C", d, "fetch", "-q", "--depth", "1", "origin", sha], check=True)
        subprocess.run(["git", "-C", d, "checkout", "-q", sha], check=True)


def where(slug):
    d = os.path.join(ROOT, slug)
    if not os.path.isdir(d):
        raise RuntimeError(f"{slug} is not checked out; run python -m swm2.investigation.upstream")
    head = subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", d, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
    if head != PINS[slug] or dirty:
        raise RuntimeError(f"{slug}: expected unmodified {PINS[slug]}, found {head} {dirty[:80]}")
    return d


# ---- the one thing that needs a GPU in HRM-Text: packed flash attention. Replaced by torch's own attention over padded sequences.
_MASK = [None]


def _attention(q, k, v, is_causal=False, **info):
    """q, k, v: [..., tokens, heads, size], as upstream passes them. The mask, if any, is [batch, 1, 1, tokens], True = may be read."""
    return attend(q.transpose(-3, -2), k.transpose(-3, -2), v.transpose(-3, -2), _MASK[0]).transpose(-3, -2)


def attend(q, k, v, mask=None):
    """Scaled dot-product attention as plain matrix products: same values as torch's own (tested), several times faster backward on this CPU."""
    s = q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5
    if mask is not None:
        s = s.masked_fill(~mask, torch.finfo(s.dtype).min)
    return torch.softmax(s, -1) @ v


@contextlib.contextmanager
def reading(mask):
    old, _MASK[0] = _MASK[0], mask
    try:
        yield
    finally:
        _MASK[0] = old


def _unavailable(*a, **k):
    raise RuntimeError("GPU path of upstream code")


_HRM = {}


def hrm():
    """The upstream class ``HierarchicalReasoningModel`` and its modules, imported from the pinned checkout."""
    if _HRM:
        return _HRM
    d = where("sapientinc/hrm-text")
    names = ("models", "models.common", "models.layers", "models.transformer", "models.baselines", "models.baselines.hrm_nocarry_bp_warmup", "models.flash_attention_prefixlm_v2", "flash_attn_interface")
    saved = {n: sys.modules.pop(n) for n in list(sys.modules) if n == "models" or n.startswith("models.")}
    shim = types.ModuleType("flash_attn_interface")
    shim.flash_attn_with_kvcache = shim._flash_attn_backward = shim.maybe_contiguous = _unavailable
    pre = types.ModuleType("models.flash_attention_prefixlm_v2")
    pre.flash_attn_varlen_prefixlm = _attention
    sys.modules["flash_attn_interface"], sys.modules["models.flash_attention_prefixlm_v2"] = shim, pre
    sys.path.insert(0, d)
    try:
        for n in names[3:4] + names[5:6]:
            _HRM[n.split(".")[-1]] = importlib.import_module(n)
    finally:
        sys.path.remove(d)
        for n in names:
            sys.modules.pop(n, None)
        sys.modules.update(saved)
    if not _HRM["hrm_nocarry_bp_warmup"].__file__.startswith(d):
        raise RuntimeError("another package was imported")
    return _HRM


def mothernet():
    """The upstream module with ``MLPModelDecoder`` (parent state -> all weights of a child network). It needs torch and numpy only."""
    d = where("microsoft/ticl")
    return _file("ticl_decoders", os.path.join(d, "ticl", "models", "decoders.py"))


class _Silent(types.ModuleType):
    """Stands in for a package that reports to a web service, prints tables or solves convex programs; any use of it is an error."""

    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        return _unavailable


def icpe():
    """In-context pure exploration (rssalessio/icpe): module with the class ``ICEDQN``, unmodified. Trackers and solvers it imports are inert stand-ins."""
    d, name = where("rssalessio/icpe"), "ice.agents.bandit.sequential.icedqn"
    if name in sys.modules:
        return sys.modules[name]
    fake = {k: _Silent(k) for k in ("wandb", "tabulate", "cvxpy", "omegaconf", "hydra", "gymnasium")}      # also when a real one is installed: nothing is reported anywhere
    fake["gymnasium"].Env = type("Env", (), {})                                                           # base class of their bandits, which are not used
    saved = {k: sys.modules.pop(k) for k in fake if k in sys.modules}
    import torch._dynamo  # noqa: F401  (these look for optional packages themselves: load them before the stand-ins exist)
    from transformers import GPT2Config, GPT2Model  # noqa: F401
    sys.modules.update(fake)
    sys.path.insert(0, d)
    try:
        m = importlib.import_module(name)
    finally:
        sys.path.remove(d)
        for k in fake:
            sys.modules.pop(k, None)
        sys.modules.update(saved)
    if not m.__file__.startswith(d):
        raise RuntimeError("another package was imported")
    return m


def loopedwsp():
    return _file("loopedwsp_run", os.path.join(where("mbzuai-oryx/loopedwsp"), "weights", "run.py"))


def _file(name, path):
    if name not in sys.modules:
        sp = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
        sys.modules[name] = m
    return sys.modules[name]


if __name__ == "__main__":
    fetch()
    print({k: where(k) for k in PINS})
