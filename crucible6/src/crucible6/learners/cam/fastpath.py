"""Exact fast path for CAM-baseline (WS-PERF, docs/CAM_PERF.md): bit-identical, cheaper implementations of torch's
autograd plumbing around CAM's unchanged network and learner.

Nothing here changes a forward value, a gradient value, the order of any floating-point reduction, a kernel or a
hyperparameter; it removes memory traffic that torch's generic backward formulas create around them. The vendored
files are untouched: `install(model)` swaps the Python class of four module instances of an already-built
`SLCore` for subclasses that override `forward` only (same Parameter objects, same state_dict keys, same parameter
order for Adam). Under no_grad (acting, bootstrap values, predictions) every subclass calls the original forward.
Equality is proven by tests/test_cam_perf*.py (byte-identical checkpoints, parameters and Adam state after N updates
against the reference path) and by bench/cam_perf*.py on Family A, for the pinned torch build (VERIFIED_TORCH).

1. Hash-table embeddings (`perc.emb` 65,536 x 192 and `act_emb` 65,536 x 128): `ExactEmbedding`.
   torch's embedding backward returns a DENSE gradient for every use (zero-filled 50 / 34 MB, written by
   embedding_dense_backward), and autograd sums the uses' dense gradients one by one (8 perception uses and 32 action-
   label uses per replayed minibatch). Here each use computes the same per-row sums with the same kernel
   (aten.embedding_dense_backward on the compacted rows: identical per-row order of additions, starting from +0) and
   adds them into one accumulator in the same order in which autograd would have accumulated the dense gradients;
   the accumulator becomes `weight.grad` at the end of the backward pass (engine callback), as AccumulateGrad would
   have set it. Rows a use does not touch receive +0.0 in torch's sum, which is the identity for every value that can
   occur (a sum that starts from +0 is never -0.0).
2. Packed q / k / v in-projection of `nn.MultiheadAttention` (the two self-attention layers and the pooling
   attention): `ExactMHA`. torch splits the packed projection into q, k, v by a contiguous copy, three selects and
   view / transpose chains; its backward zero-fills a [3, L, B, E] tensor per select, adds the three, and copies
   through reshapes. Here one autograd Function produces the same q / k / v values (for the pooling attention's
   batched-matmul path the same copy, views and strides; for the self-attention's scaled-dot-product path strided
   views of the projection itself, for which the CPU flash-attention kernel's outputs and gradients are bit-identical,
   tested) and its backward writes each incoming gradient, plus +0.0 (torch's zero-filled sum maps -0.0 to +0.0;
   nothing else changes), straight into the packed [L, B, 3E] gradient that torch's reshape would have produced. Everything else (masks, projections, scaled-dot-product
   attention, softmax path of the pooling attention, output projection) is torch's own code path, line for line.

Scope and guards: the installed forward is used only with grad enabled, in training mode, for the exact call patterns
CAM uses (checked per call; anything else runs torch's original forward). `install` refuses a torch build other than
VERIFIED_TORCH unless forced, because the equivalence is a property of torch's formulas and kernels.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

VERIFIED_TORCH = ("2.14.1+cpu",)


class FastPathUnavailable(RuntimeError):
    pass


# ================================================================================================ 1. embeddings
class _EmbeddingAccumulator:
    """Gradient of one embedding weight over all its uses in one backward pass (rows only; dense once)."""

    def __init__(self, weight: nn.Parameter, padding_idx):
        self.weight = weight
        self.padding_idx = -1 if padding_idx is None else int(padding_idx)
        self.acc = None
        self.task = None
        self.uses = 0                       # instrumentation (tests): uses accumulated in the last pass

    def add(self, ids: torch.Tensor, grad: torch.Tensor) -> None:
        task = torch._C._current_graph_task_id()
        if self.acc is None or self.task != task:
            self.acc = torch.zeros(self.weight.shape, dtype=grad.dtype)
            self.task = task
            self.uses = 0
            torch.autograd.Variable._execution_engine.queue_callback(self._finish)
        self.uses += 1
        rows, inv = torch.unique(ids.reshape(-1), sorted=True, return_inverse=True)
        pad = -1
        if self.padding_idx >= 0:
            hit = (rows == self.padding_idx).nonzero()
            if hit.numel():
                pad = int(hit[0, 0])
        g = torch.ops.aten.embedding_dense_backward(grad, inv.reshape(ids.shape), rows.numel(), pad, False)
        if pad >= 0:
            keep = torch.ones(rows.numel(), dtype=torch.bool)
            keep[pad] = False
            rows, g = rows[keep], g[keep]
        self.acc.index_add_(0, rows, g)

    def _finish(self) -> None:
        acc, self.acc, self.task = self.acc, None, None
        w = self.weight
        if w.grad is None:
            w.grad = acc
        else:                                   # AccumulateGrad with an existing gradient: in-place sum
            w.grad.add_(acc)


class _EmbeddingFn(Function):
    @staticmethod
    def forward(ctx, ids, weight, module):
        ctx.save_for_backward(ids)
        ctx.module = module
        return F.embedding(ids, weight, module.padding_idx, module.max_norm, module.norm_type,
                           module.scale_grad_by_freq, module.sparse)

    @staticmethod
    def backward(ctx, grad):
        (ids,) = ctx.saved_tensors
        ctx.module._exact_acc.add(ids, grad)
        return None, None, None


class ExactEmbedding(nn.Embedding):
    """nn.Embedding whose weight gradient is accumulated over uses without dense per-use temporaries (bit-identical)."""

    def forward(self, input):
        if (torch.is_grad_enabled() and self.weight.requires_grad and self.max_norm is None
                and not self.scale_grad_by_freq and not self.sparse):
            return _EmbeddingFn.apply(input, self.weight, self)
        return super().forward(input)


# ================================================================================================ 2. attention
class _SplitPacked(Function):
    """proj [L, B, n*E] -> n head-split views exactly as torch's _in_projection_packed + multi_head_attention_forward
    make them (contiguous [n, L, B, E] copy, select, view(L, B*H, hd), transpose(0, 1) and, for the SDPA path,
    view(B, H, L, hd)). Backward: each incoming gradient + 0.0 written into the packed [L, B, n*E] gradient."""

    @staticmethod
    def forward(ctx, proj, n, E, H, four_d):
        L, B = proj.shape[0], proj.shape[1]
        hd = E // H
        ctx.dims = (L, B, n, E, H, hd)
        if four_d and proj.is_contiguous():
            # scaled-dot-product path: [B, H, L, hd] views of the packed projection itself. The CPU flash-attention
            # kernel gives bit-identical outputs and gradients for these strides and for those of torch's contiguous
            # [n, L, B, E] copy (tests/test_cam_perf.py), so that copy is skipped
            V = proj.view(L, B, n, H, hd)
            return tuple(V[:, :, i].permute(1, 2, 0, 3) for i in range(n))
        P = proj.unflatten(-1, (n, E)).unsqueeze(0).transpose(0, -2).squeeze(-2).contiguous()
        outs = []
        for i in range(n):
            x = P[i].view(L, B * H, hd).transpose(0, 1)
            if four_d:
                x = x.view(B, H, L, hd)
            outs.append(x)
        return tuple(outs)

    @staticmethod
    def backward(ctx, *grads):
        L, B, n, E, H, hd = ctx.dims
        dt = next(g for g in grads if g is not None).dtype
        out = torch.empty((L, B, n * E), dtype=dt)
        dst = out.view(L, B, n, H, hd)
        for i, g in enumerate(grads):
            if g is None:                      # torch: a zero-filled select gradient
                dst[:, :, i].zero_()
                continue
            # [B*H, L, hd] or [B, H, L, hd] -> [L, B, H, hd] slot i of the packed gradient (exact copy)
            dst[:, :, i].copy_(g.reshape(B, H, L, hd).permute(2, 0, 1, 3))
        out.add_(0.0)                          # torch's sum with the zero-filled selects: -0.0 -> +0.0, else identity
        return out, None, None, None, None


def _mha_exact(query, key, value, num_heads, in_proj_weight, in_proj_bias, dropout_p, out_proj_weight,
               out_proj_bias, training, key_padding_mask, need_weights, attn_mask, average_attn_weights, is_causal):
    """F.multi_head_attention_forward (torch 2.14.1) for CAM's two patterns, with the packed in-projection split by
    _SplitPacked: self-attention (query is key is value, need_weights False -> SDPA) and pooling attention (key is
    value, need_weights True -> baddbmm / softmax / bmm). Batched inputs, no bias_k / bias_v / zero attention /
    separate projection weights / static keys."""
    tgt_len, bsz, embed_dim = query.shape
    src_len, _, _ = key.shape
    key_padding_mask = F._canonical_mask(mask=key_padding_mask, mask_name="key_padding_mask",
                                         other_type=F._none_or_dtype(attn_mask), other_name="attn_mask",
                                         target_type=query.dtype)
    if is_causal and key_padding_mask is None and not need_weights:
        attn_mask = None
    else:
        attn_mask = F._canonical_mask(mask=attn_mask, mask_name="attn_mask", other_type=None, other_name="",
                                      target_type=query.dtype, check_other=False)
        if key_padding_mask is not None:
            is_causal = False
    head_dim = embed_dim // num_heads
    E = embed_dim
    if query is key:                                                   # self-attention (k is v checked by caller)
        proj = F.linear(query, in_proj_weight, in_proj_bias)
        q, k, v = _SplitPacked.apply(proj, 3, E, num_heads, not need_weights)
    else:
        w_q, w_kv = in_proj_weight.split([E, E * 2])
        b_q, b_kv = (None, None) if in_proj_bias is None else in_proj_bias.split([E, E * 2])
        q = F.linear(query, w_q, b_q)
        kv_proj = F.linear(key, w_kv, b_kv)
        k, v = _SplitPacked.apply(kv_proj, 2, E, num_heads, not need_weights)
        q = q.view(tgt_len, bsz * num_heads, head_dim).transpose(0, 1)
        if not need_weights:
            q = q.view(bsz, num_heads, tgt_len, head_dim)
    if attn_mask is not None:
        if attn_mask.dim() == 2:
            attn_mask = attn_mask.unsqueeze(0)
    if key_padding_mask is not None:
        key_padding_mask = (key_padding_mask.view(bsz, 1, 1, src_len).expand(-1, num_heads, -1, -1)
                            .reshape(bsz * num_heads, 1, src_len))
        attn_mask = key_padding_mask if attn_mask is None else attn_mask + key_padding_mask
    if not training:
        dropout_p = 0.0
    if need_weights:
        _B, _Nt, Eh = q.shape
        q_scaled = q * math.sqrt(1.0 / float(Eh))
        if attn_mask is not None:
            w = torch.baddbmm(attn_mask, q_scaled, k.transpose(-2, -1))
        else:
            w = torch.bmm(q_scaled, k.transpose(-2, -1))
        w = F.softmax(w, dim=-1)
        if dropout_p > 0.0:
            w = F.dropout(w, p=dropout_p)
        attn_output = torch.bmm(w, v)
        attn_output = attn_output.transpose(0, 1).reshape(tgt_len * bsz, embed_dim)
        attn_output = F.linear(attn_output, out_proj_weight, out_proj_bias)
        attn_output = attn_output.view(tgt_len, bsz, attn_output.size(1))
        w = w.view(bsz, num_heads, tgt_len, src_len)
        if average_attn_weights:
            w = w.mean(dim=1)
        return attn_output, w
    if attn_mask is not None:
        if attn_mask.size(0) == 1 and attn_mask.dim() == 3:
            attn_mask = attn_mask.unsqueeze(0)
        else:
            attn_mask = attn_mask.view(bsz, num_heads, -1, src_len)
    attn_output = F.scaled_dot_product_attention(q, k, v, attn_mask, dropout_p, is_causal)
    attn_output = attn_output.permute(2, 0, 1, 3).reshape(bsz * tgt_len, embed_dim)
    attn_output = F.linear(attn_output, out_proj_weight, out_proj_bias)
    attn_output = attn_output.view(tgt_len, bsz, attn_output.size(1))
    return attn_output, None


class ExactMHA(nn.MultiheadAttention):
    """nn.MultiheadAttention whose training-mode backward of the packed in-projection split is fused (bit-identical).
    Only the batch-first, packed-weight, no-bias_k/v patterns CAM uses take the exact path; everything else, and every
    call without grad or in eval mode, is torch's own forward."""

    def _exact_applies(self, query, key, value) -> bool:
        return (torch.is_grad_enabled() and self.training and self.batch_first and query.dim() == 3
                and key is value and self._qkv_same_embed_dim and self.in_proj_weight is not None
                and self.bias_k is None and self.bias_v is None and not self.add_zero_attn
                and not (query.is_nested or key.is_nested) and not torch.is_autocast_enabled()
                and not torch.overrides.has_torch_function((query, key, value)))

    def forward(self, query, key, value, key_padding_mask=None, need_weights=True, attn_mask=None,
                average_attn_weights=True, is_causal=False):
        if not self._exact_applies(query, key, value):
            return super().forward(query, key, value, key_padding_mask=key_padding_mask, need_weights=need_weights,
                                   attn_mask=attn_mask, average_attn_weights=average_attn_weights,
                                   is_causal=is_causal)
        # nn.MultiheadAttention.forward (training, batched): canonical masks, then the batch-first transposes
        key_padding_mask = F._canonical_mask(mask=key_padding_mask, mask_name="key_padding_mask",
                                             other_type=F._none_or_dtype(attn_mask), other_name="attn_mask",
                                             target_type=query.dtype)
        attn_mask = F._canonical_mask(mask=attn_mask, mask_name="attn_mask", other_type=None, other_name="",
                                      target_type=query.dtype, check_other=False)
        if query is key:
            query = key = value = query.transpose(1, 0)
        else:
            query, key = (x.transpose(1, 0) for x in (query, key))
            value = key
        out, w = _mha_exact(query, key, value, self.num_heads, self.in_proj_weight, self.in_proj_bias, self.dropout,
                            self.out_proj.weight, self.out_proj.bias, self.training, key_padding_mask, need_weights,
                            attn_mask, average_attn_weights, is_causal)
        return out.transpose(1, 0), w


# ================================================================================================ install
def install(model, force: bool = False) -> dict:
    """Swap the classes of CAM's hash-table embeddings and attention modules for the exact fast-path subclasses.
    Parameters, buffers, state_dict and parameter order are untouched. Returns what was swapped."""
    if torch.__version__ not in VERIFIED_TORCH and not force:
        raise FastPathUnavailable(f"CAM fast path verified for torch {VERIFIED_TORCH}, not {torch.__version__}")
    swapped = {}
    for name, mod in model.named_modules():
        if type(mod) is nn.Embedding:
            mod.__class__ = ExactEmbedding
            mod._exact_acc = _EmbeddingAccumulator(mod.weight, mod.padding_idx)
            swapped[name] = "ExactEmbedding"
        elif type(mod) is nn.MultiheadAttention:
            mod.__class__ = ExactMHA
            swapped[name] = "ExactMHA"
    return swapped
