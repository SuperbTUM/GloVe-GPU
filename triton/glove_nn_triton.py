"""
Triton rewrite of pycuda/glove_nn_pycuda.py (neural network GloVe inference).

Best practices applied:
1. Fused kernels on memory-bound paths, dense GEMM left on cuBLAS:
   - fused_embed_linear_sigmoid_kernel: GPU embedding gather + Linear(N*D -> H)
     + bias + tl.sigmoid in one kernel (coalesced W1 loads + tl.trans).
   - fused_bias_softmax_ce_kernel (V <= 4096): single-pass register softmax +
     bias + masked CE loss in one kernel.
   - fused_bias_softmax_ce_online_kernel (V > 4096): tiled online-softmax
     fallback for arbitrary vocabulary sizes.
2. @triton.autotune + @triton.heuristics:
   - Tunes tile sizes, num_warps, and num_stages per GPU/shape.
   - Stack order keeps @triton.heuristics inner so EVEN_M/EVEN_N/EVEN_D/EVEN_V
     can inspect autotuned BLOCK_* sizes and elide boundary masks.
   - Uses reset_to_zero=["loss_acc_ptr"] on kernels using tl.atomic_add.
3. Minimal global memory traffic & launch overhead:
   - Scalar target logit lookup (L1 hit) instead of a full-row reduction.
   - Direct tl.atomic_add into one epoch accumulator (no per-batch losses.sum()).
   - Uniform scalar branch skips unmasked slots entirely when store_probs=False
     (using structured `if` instead of dynamic early return).
   - Optional fast base-2 exponential (--fast-exp) using tl.math.exp2.
   - Optional CUDA Graph capture/replay (--cuda-graph) to remove per-batch
     Python launch overhead, and triton.testing.do_bench (--do-bench) to
     measure steady-state single-batch GPU kernel time separately.
4. Built-in numerical verification (--verify) against a PyTorch reference.

Setup on Windows (Python 3.13, CUDA 12.x driver):
    pip install torch --index-url https://download.pytorch.org/whl/cu126
    pip install triton-windows

Quick test without downloading data.pk / partially_trained.pk:
    python triton/glove_nn_triton.py --synthetic --verify --do-bench
    python triton/glove_nn_triton.py --synthetic --verify --cuda-graph --tf32 --fast-exp --no-store-probs
"""

import argparse
import os
import pickle
import time

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

TRAIN_CONFIG = {
    "batch_size": 100,
    "hidden_dim": 128,
    "embedding_dim": 16,
}

SYNTHETIC_CONFIG = {
    "num_samples": 375_000,
    "vocab_size": 251,
    "context_length": 4,
    "batch_size": TRAIN_CONFIG["batch_size"],
    "hidden_dim": TRAIN_CONFIG["hidden_dim"],
    "embedding_dim": TRAIN_CONFIG["embedding_dim"],
}

SINGLE_PASS_MAX_V = 4096


@triton.jit
def _exp_shifted(x, shift, FAST_EXP: tl.constexpr):
    diff = x - shift
    if FAST_EXP:
        out = tl.math.exp2(diff * 1.4426950408889634)
    else:
        out = tl.exp(diff)
    return out


@triton.jit
def _accumulate_target_ce(
    logits_row,
    bias_row,
    loss_acc_ptr,
    target_id,
    row_max,
    denom,
    stride_lv,
    stride_bv,
    EPS: tl.constexpr,
    FAST_EXP: tl.constexpr,
):
    """Loads the single target logit/bias from L1 and atomically accumulates CE."""
    t_logit = tl.load(logits_row + target_id * stride_lv)
    t_bias = tl.load(bias_row + target_id * stride_bv)
    t_prob = _exp_shifted(t_logit + t_bias, row_max, FAST_EXP) / denom
    ce = -tl.log(t_prob + EPS)
    tl.atomic_add(loss_acc_ptr, ce)


# Decorator order matters: @autotune (outer) injects BLOCK_M/BLOCK_N before
# @heuristics (inner) computes EVEN_M/EVEN_N. Keep heuristic outputs out of `key`.
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 32}, num_warps=2, num_stages=2),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128}, num_warps=8, num_stages=3),
    ],
    key=["B", "H", "N", "D", "USE_TF32"],
)
@triton.heuristics(
    {
        "EVEN_M": lambda args: args["B"] % args["BLOCK_M"] == 0,
        "EVEN_N": lambda args: args["H"] % args["BLOCK_N"] == 0,
        "EVEN_D": lambda args: args["D"] % args["BLOCK_D"] == 0,
    }
)
@triton.jit
def fused_embed_linear_sigmoid_kernel(
    ids_ptr,  # (B, N) int32
    emb_ptr,  # (V, D) float32
    w1_ptr,  # (H, N * D) float32
    b1_ptr,  # (H,) float32
    out_ptr,  # (B, H) float32
    B,
    H,
    stride_ib,
    stride_in,
    stride_ev,
    stride_ed,
    stride_w1h,
    stride_w1k,
    stride_ob,
    stride_oh,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    USE_TF32: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_D: tl.constexpr,
):
    """Fuses embedding gather + Linear(N*D -> H) + bias + sigmoid."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < B
    mask_n = offs_n < H

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for c in tl.static_range(0, N):
        if EVEN_M:
            word_ids = tl.load(ids_ptr + offs_m * stride_ib + c * stride_in)
        else:
            word_ids = tl.load(
                ids_ptr + offs_m * stride_ib + c * stride_in,
                mask=mask_m,
                other=0,
            )

        for d_start in tl.static_range(0, D, BLOCK_D):
            offs_d = d_start + tl.arange(0, BLOCK_D)
            mask_d = offs_d < D

            emb_ptrs = (
                emb_ptr
                + word_ids[:, None] * stride_ev
                + offs_d[None, :] * stride_ed
            )
            if EVEN_M and EVEN_D:
                emb_tile = tl.load(emb_ptrs)
            elif EVEN_M:
                emb_tile = tl.load(emb_ptrs, mask=mask_d[None, :], other=0.0)
            elif EVEN_D:
                emb_tile = tl.load(emb_ptrs, mask=mask_m[:, None], other=0.0)
            else:
                emb_tile = tl.load(
                    emb_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0
                )

            k_offs = c * D + offs_d
            # Load (BLOCK_N, BLOCK_D) coalesced along K, then transpose for dot.
            w1_ptrs = (
                w1_ptr
                + offs_n[:, None] * stride_w1h
                + k_offs[None, :] * stride_w1k
            )
            if EVEN_N and EVEN_D:
                w1_t = tl.load(w1_ptrs)
            elif EVEN_N:
                w1_t = tl.load(w1_ptrs, mask=mask_d[None, :], other=0.0)
            elif EVEN_D:
                w1_t = tl.load(w1_ptrs, mask=mask_n[:, None], other=0.0)
            else:
                w1_t = tl.load(
                    w1_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0
                )

            if USE_TF32:
                acc = tl.dot(emb_tile, tl.trans(w1_t), acc=acc, input_precision="tf32")
            else:
                acc = tl.dot(emb_tile, tl.trans(w1_t), acc=acc, input_precision="ieee")

    if EVEN_N:
        bias = tl.load(b1_ptr + offs_n)
    else:
        bias = tl.load(b1_ptr + offs_n, mask=mask_n, other=0.0)
    out = tl.sigmoid(acc + bias[None, :])

    out_ptrs = out_ptr + offs_m[:, None] * stride_ob + offs_n[None, :] * stride_oh
    if EVEN_M and EVEN_N:
        tl.store(out_ptrs, out)
    elif EVEN_M:
        tl.store(out_ptrs, out, mask=mask_n[None, :])
    elif EVEN_N:
        tl.store(out_ptrs, out, mask=mask_m[:, None])
    else:
        tl.store(out_ptrs, out, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _single_pass_softmax_ce_row(
    logits_ptr,
    bias_ptr,
    probs_ptr,
    loss_acc_ptr,
    b,
    n,
    target_id,
    is_valid_target,
    V,
    stride_lb,
    stride_ln,
    stride_lv,
    stride_bn,
    stride_bv,
    stride_pb,
    stride_pn,
    stride_pv,
    EPS: tl.constexpr,
    BLOCK_V: tl.constexpr,
    STORE_PROBS: tl.constexpr,
    FAST_EXP: tl.constexpr,
    EVEN_V: tl.constexpr,
):
    offs_v = tl.arange(0, BLOCK_V)
    mask_v = offs_v < V
    logits_row = logits_ptr + b * stride_lb + n * stride_ln
    bias_row = bias_ptr + n * stride_bn

    if EVEN_V:
        logits = tl.load(logits_row + offs_v * stride_lv)
        bias = tl.load(bias_row + offs_v * stride_bv)
        x = logits + bias
    else:
        logits = tl.load(logits_row + offs_v * stride_lv, mask=mask_v, other=-float("inf"))
        bias = tl.load(bias_row + offs_v * stride_bv, mask=mask_v, other=0.0)
        x = tl.where(mask_v, logits + bias, -float("inf"))

    row_max = tl.max(x, axis=0)
    numerator = _exp_shifted(x, row_max, FAST_EXP)
    denom = tl.sum(numerator, axis=0)

    if STORE_PROBS:
        probs = numerator / denom
        probs_row = probs_ptr + b * stride_pb + n * stride_pn
        if EVEN_V:
            tl.store(probs_row + offs_v * stride_pv, probs)
        else:
            tl.store(probs_row + offs_v * stride_pv, probs, mask=mask_v)

    if is_valid_target:
        _accumulate_target_ce(
            logits_row,
            bias_row,
            loss_acc_ptr,
            target_id,
            row_max,
            denom,
            stride_lv,
            stride_bv,
            EPS,
            FAST_EXP,
        )


@triton.jit
def _online_softmax_ce_row(
    logits_ptr,
    bias_ptr,
    probs_ptr,
    loss_acc_ptr,
    b,
    n,
    target_id,
    is_valid_target,
    V,
    stride_lb,
    stride_ln,
    stride_lv,
    stride_bn,
    stride_bv,
    stride_pb,
    stride_pn,
    stride_pv,
    EPS: tl.constexpr,
    BLOCK_V: tl.constexpr,
    STORE_PROBS: tl.constexpr,
    FAST_EXP: tl.constexpr,
    EVEN_V: tl.constexpr,
):
    logits_row = logits_ptr + b * stride_lb + n * stride_ln
    bias_row = bias_ptr + n * stride_bn

    row_max = -float("inf")
    denom = 0.0
    for start in range(0, V, BLOCK_V):
        offs_v = start + tl.arange(0, BLOCK_V)
        if EVEN_V:
            logits = tl.load(logits_row + offs_v * stride_lv)
            bias = tl.load(bias_row + offs_v * stride_bv)
            x = logits + bias
        else:
            mask_v = offs_v < V
            logits = tl.load(
                logits_row + offs_v * stride_lv, mask=mask_v, other=-float("inf")
            )
            bias = tl.load(bias_row + offs_v * stride_bv, mask=mask_v, other=0.0)
            x = tl.where(mask_v, logits + bias, -float("inf"))

        tile_max = tl.max(x, axis=0)
        new_max = tl.maximum(row_max, tile_max)
        alpha = _exp_shifted(row_max, new_max, FAST_EXP)
        p = _exp_shifted(x, new_max, FAST_EXP)
        denom = denom * alpha + tl.sum(p, axis=0)
        row_max = new_max

    if STORE_PROBS:
        probs_row = probs_ptr + b * stride_pb + n * stride_pn
        for start in range(0, V, BLOCK_V):
            offs_v = start + tl.arange(0, BLOCK_V)
            if EVEN_V:
                logits = tl.load(logits_row + offs_v * stride_lv)
                bias = tl.load(bias_row + offs_v * stride_bv)
                probs = _exp_shifted(logits + bias, row_max, FAST_EXP) / denom
                tl.store(probs_row + offs_v * stride_pv, probs)
            else:
                mask_v = offs_v < V
                logits = tl.load(
                    logits_row + offs_v * stride_lv, mask=mask_v, other=-float("inf")
                )
                bias = tl.load(bias_row + offs_v * stride_bv, mask=mask_v, other=0.0)
                probs = _exp_shifted(logits + bias, row_max, FAST_EXP) / denom
                tl.store(probs_row + offs_v * stride_pv, probs, mask=mask_v)

    if is_valid_target:
        _accumulate_target_ce(
            logits_row,
            bias_row,
            loss_acc_ptr,
            target_id,
            row_max,
            denom,
            stride_lv,
            stride_bv,
            EPS,
            FAST_EXP,
        )


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=1, num_stages=2),
        triton.Config({}, num_warps=2, num_stages=2),
        triton.Config({}, num_warps=4, num_stages=2),
        triton.Config({}, num_warps=8, num_stages=2),
    ],
    key=["V", "STORE_PROBS", "FAST_EXP"],
    reset_to_zero=["loss_acc_ptr"],
)
@triton.heuristics(
    {
        "EVEN_V": lambda args: args["V"] == args["BLOCK_V"],
    }
)
@triton.jit
def fused_bias_softmax_ce_kernel(
    logits_ptr,  # (B, N, V) float32
    bias_ptr,  # (N, V) float32
    targets_ptr,  # (B, N) int32 (0 means unmasked / ignored)
    probs_ptr,  # (B, N, V) float32 (used only when STORE_PROBS=True)
    loss_acc_ptr,  # 0-d scalar float32 accumulator
    V,
    stride_lb,
    stride_ln,
    stride_lv,
    stride_bn,
    stride_bv,
    stride_tb,
    stride_tn,
    stride_pb,
    stride_pn,
    stride_pv,
    EPS: tl.constexpr,
    BLOCK_V: tl.constexpr,
    STORE_PROBS: tl.constexpr,
    FAST_EXP: tl.constexpr,
    EVEN_V: tl.constexpr,
):
    """Single-pass bias + per-context softmax + masked CE loss for V <= 4096.

    Per-context max subtraction yields identical probabilities to full-row max
    subtraction (the constant cancels per context group) and avoids underflow
    when different context slots have different logit scales.
    Matches mask_zero=True in glove_nn_pycuda.py: target_id == 0 contributes 0.
    """
    b = tl.program_id(0)
    n = tl.program_id(1)

    target_id = tl.load(targets_ptr + b * stride_tb + n * stride_tn).to(tl.int32)
    is_valid_target = (target_id > 0) & (target_id < V)

    # Keep compile-time (STORE_PROBS) and runtime (is_valid_target) branches
    # separate so Triton never mixes Python bool with a runtime scalar tensor.
    if STORE_PROBS:
        _single_pass_softmax_ce_row(
            logits_ptr,
            bias_ptr,
            probs_ptr,
            loss_acc_ptr,
            b,
            n,
            target_id,
            is_valid_target,
            V,
            stride_lb,
            stride_ln,
            stride_lv,
            stride_bn,
            stride_bv,
            stride_pb,
            stride_pn,
            stride_pv,
            EPS,
            BLOCK_V,
            STORE_PROBS,
            FAST_EXP,
            EVEN_V,
        )
    else:
        if is_valid_target:
            _single_pass_softmax_ce_row(
                logits_ptr,
                bias_ptr,
                probs_ptr,
                loss_acc_ptr,
                b,
                n,
                target_id,
                is_valid_target,
                V,
                stride_lb,
                stride_ln,
                stride_lv,
                stride_bn,
                stride_bv,
                stride_pb,
                stride_pn,
                stride_pv,
                EPS,
                BLOCK_V,
                STORE_PROBS,
                FAST_EXP,
                EVEN_V,
            )


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_V": 1024}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 1024}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_V": 2048}, num_warps=8, num_stages=2),
    ],
    key=["V", "STORE_PROBS", "FAST_EXP"],
    reset_to_zero=["loss_acc_ptr"],
)
@triton.heuristics(
    {
        "EVEN_V": lambda args: args["V"] % args["BLOCK_V"] == 0,
    }
)
@triton.jit
def fused_bias_softmax_ce_online_kernel(
    logits_ptr,  # (B, N, V) float32
    bias_ptr,  # (N, V) float32
    targets_ptr,  # (B, N) int32
    probs_ptr,  # (B, N, V) float32 (used only when STORE_PROBS=True)
    loss_acc_ptr,  # 0-d scalar float32 accumulator
    V,
    stride_lb,
    stride_ln,
    stride_lv,
    stride_bn,
    stride_bv,
    stride_tb,
    stride_tn,
    stride_pb,
    stride_pn,
    stride_pv,
    EPS: tl.constexpr,
    BLOCK_V: tl.constexpr,
    STORE_PROBS: tl.constexpr,
    FAST_EXP: tl.constexpr,
    EVEN_V: tl.constexpr,
):
    """Tiled online-softmax bias + masked CE loss for large vocabularies (V > 4096)."""
    b = tl.program_id(0)
    n = tl.program_id(1)

    target_id = tl.load(targets_ptr + b * stride_tb + n * stride_tn).to(tl.int32)
    is_valid_target = (target_id > 0) & (target_id < V)

    if STORE_PROBS:
        _online_softmax_ce_row(
            logits_ptr,
            bias_ptr,
            probs_ptr,
            loss_acc_ptr,
            b,
            n,
            target_id,
            is_valid_target,
            V,
            stride_lb,
            stride_ln,
            stride_lv,
            stride_bn,
            stride_bv,
            stride_pb,
            stride_pn,
            stride_pv,
            EPS,
            BLOCK_V,
            STORE_PROBS,
            FAST_EXP,
            EVEN_V,
        )
    else:
        if is_valid_target:
            _online_softmax_ce_row(
                logits_ptr,
                bias_ptr,
                probs_ptr,
                loss_acc_ptr,
                b,
                n,
                target_id,
                is_valid_target,
                V,
                stride_lb,
                stride_ln,
                stride_lv,
                stride_bn,
                stride_bv,
                stride_pb,
                stride_pn,
                stride_pv,
                EPS,
                BLOCK_V,
                STORE_PROBS,
                FAST_EXP,
                EVEN_V,
            )


def fused_embed_linear_sigmoid(
    input_ids: torch.Tensor,
    word_embedding_weights: torch.Tensor,
    emb_to_hid_weights: torch.Tensor,
    hid_bias: torch.Tensor,
    use_tf32: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Computes sigmoid(gather(input_ids, emb) @ emb_to_hid_weights.T + hid_bias)."""
    B, N = input_ids.shape
    V, D = word_embedding_weights.shape
    H, ND = emb_to_hid_weights.shape
    assert ND == N * D, f"Expected weight shape ({H}, {N * D}), got {emb_to_hid_weights.shape}"
    assert hid_bias.shape == (H,), f"Expected bias shape ({H},), got {hid_bias.shape}"
    assert input_ids.is_cuda and word_embedding_weights.is_cuda
    assert V >= 1

    if input_ids.dtype != torch.int32:
        input_ids = input_ids.to(torch.int32)
    if out is None:
        out = torch.empty((B, H), device=word_embedding_weights.device, dtype=torch.float32)

    BLOCK_D = max(16, triton.next_power_of_2(min(D, 32)))
    grid = lambda meta: (triton.cdiv(B, meta["BLOCK_M"]), triton.cdiv(H, meta["BLOCK_N"]))

    fused_embed_linear_sigmoid_kernel[grid](
        input_ids,
        word_embedding_weights,
        emb_to_hid_weights,
        hid_bias,
        out,
        B,
        H,
        input_ids.stride(0),
        input_ids.stride(1),
        word_embedding_weights.stride(0),
        word_embedding_weights.stride(1),
        emb_to_hid_weights.stride(0),
        emb_to_hid_weights.stride(1),
        out.stride(0),
        out.stride(1),
        N=N,
        D=D,
        BLOCK_D=BLOCK_D,
        USE_TF32=use_tf32,
    )
    return out


def fused_bias_softmax_ce(
    logits: torch.Tensor,
    out_bias: torch.Tensor,
    target_ids: torch.Tensor,
    eps: float = 1e-6,
    store_probs: bool = True,
    fast_exp: bool = False,
    out_probs: torch.Tensor | None = None,
    loss_acc: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Computes softmax(logits + out_bias) per context slot and accumulates CE loss.

    Note: Warm up once with a dedicated `loss_acc` buffer before accumulating
    across batches, because `@triton.autotune` specifies `reset_to_zero=["loss_acc_ptr"]`.
    """
    B, N, V = logits.shape
    if target_ids.dtype != torch.int32:
        target_ids = target_ids.to(torch.int32)
    out_bias_2d = out_bias.view(N, V)

    if store_probs:
        probs = (
            torch.empty((B, N, V), device=logits.device, dtype=torch.float32)
            if out_probs is None
            else out_probs
        )
    else:
        probs = logits

    if loss_acc is None:
        loss_acc = torch.zeros((), device=logits.device, dtype=torch.float32)

    if V <= SINGLE_PASS_MAX_V:
        BLOCK_V = max(16, triton.next_power_of_2(V))
        fused_bias_softmax_ce_kernel[(B, N)](
            logits,
            out_bias_2d,
            target_ids,
            probs,
            loss_acc,
            V,
            logits.stride(0),
            logits.stride(1),
            logits.stride(2),
            out_bias_2d.stride(0),
            out_bias_2d.stride(1),
            target_ids.stride(0),
            target_ids.stride(1),
            probs.stride(0),
            probs.stride(1),
            probs.stride(2),
            EPS=eps,
            BLOCK_V=BLOCK_V,
            STORE_PROBS=store_probs,
            FAST_EXP=fast_exp,
        )
    else:
        fused_bias_softmax_ce_online_kernel[(B, N)](
            logits,
            out_bias_2d,
            target_ids,
            probs,
            loss_acc,
            V,
            logits.stride(0),
            logits.stride(1),
            logits.stride(2),
            out_bias_2d.stride(0),
            out_bias_2d.stride(1),
            target_ids.stride(0),
            target_ids.stride(1),
            probs.stride(0),
            probs.stride(1),
            probs.stride(2),
            EPS=eps,
            STORE_PROBS=store_probs,
            FAST_EXP=fast_exp,
        )

    return (probs if store_probs else None), loss_acc


class Model:
    def __init__(
        self,
        trained: dict,
        batch_size: int,
        vocab_size: int,
        embedding_dim: int,
        hidden_dim: int,
        context_length: int,
        device: str = "cuda",
        use_tf32: bool = False,
        store_probs: bool = True,
        fast_exp: bool = False,
    ):
        self.batch_size = batch_size
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.context_length = context_length
        self.device = torch.device(device)
        self.use_tf32 = use_tf32
        self.store_probs = store_probs
        self.fast_exp = fast_exp

        self.word_embedding_weights = torch.as_tensor(
            trained["word_embedding_weights"], dtype=torch.float32, device=self.device
        ).contiguous()
        self.emb_to_hid_weights = torch.as_tensor(
            trained["embed_to_hid_weights"], dtype=torch.float32, device=self.device
        ).contiguous()
        self.hid_bias = torch.as_tensor(
            trained["hid_bias"], dtype=torch.float32, device=self.device
        ).contiguous()
        self.hid_to_out_weights = torch.as_tensor(
            trained["hid_to_output_weights"], dtype=torch.float32, device=self.device
        ).contiguous()
        self.out_bias = torch.as_tensor(
            trained["output_bias"], dtype=torch.float32, device=self.device
        ).contiguous()

    def sample_input_mask(self, batch_size: int | None = None) -> torch.Tensor:
        """One-hot bool mask of shape (B, N) with exactly one True per row."""
        bs = self.batch_size if batch_size is None else batch_size
        mask_idx = torch.randint(self.context_length, (bs,), device=self.device)
        mask = torch.zeros((bs, self.context_length), dtype=torch.bool, device=self.device)
        mask.scatter_(1, mask_idx.unsqueeze(1), True)
        return mask

    def forward_and_loss(
        self,
        input_batch_masked: torch.Tensor,
        target_batch_masked: torch.Tensor,
        eps: float = 1e-6,
        out_hidden: torch.Tensor | None = None,
        out_logits: torch.Tensor | None = None,
        out_probs: torch.Tensor | None = None,
        loss_acc: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        B = input_batch_masked.shape[0]
        hidden = fused_embed_linear_sigmoid(
            input_batch_masked,
            self.word_embedding_weights,
            self.emb_to_hid_weights,
            self.hid_bias,
            use_tf32=self.use_tf32,
            out=out_hidden,
        )
        # Keep dense GEMM on cuBLAS, then fuse bias + softmax + CE in Triton.
        if out_logits is None:
            logits = torch.matmul(hidden, self.hid_to_out_weights.t()).view(
                B, self.context_length, self.vocab_size
            )
        else:
            torch.matmul(hidden, self.hid_to_out_weights.t(), out=out_logits)
            logits = out_logits.view(B, self.context_length, self.vocab_size)

        return fused_bias_softmax_ce(
            logits,
            self.out_bias,
            target_batch_masked,
            eps=eps,
            store_probs=self.store_probs,
            fast_exp=self.fast_exp,
            out_probs=out_probs,
            loss_acc=loss_acc,
        )

    def forward_and_loss_reference(
        self,
        input_batch_masked: torch.Tensor,
        target_batch_masked: torch.Tensor,
        eps: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """PyTorch reference matching glove_nn_pycuda.py."""
        B, N = input_batch_masked.shape
        V = self.vocab_size
        emb = self.word_embedding_weights[input_batch_masked.long()].reshape(
            B, N * self.embedding_dim
        )
        hidden = torch.sigmoid(emb @ self.emb_to_hid_weights.t() + self.hid_bias)
        logits = (hidden @ self.hid_to_out_weights.t() + self.out_bias).view(B, N, V)
        logits_shifted = logits - logits.amax(dim=-1, keepdim=True)
        exp_logits = torch.exp(logits_shifted)
        probs = exp_logits / exp_logits.sum(dim=-1, keepdim=True)
        target_one_hot = F.one_hot(target_batch_masked.long(), num_classes=V).float()
        target_one_hot[:, :, 0] = 0.0
        ce_loss = -(target_one_hot * torch.log(probs + eps)).sum()
        return probs, ce_loss


def resolve_path(path: str) -> str:
    if os.path.exists(path):
        return path
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidate = os.path.join(repo_root, path)
    if os.path.exists(candidate):
        return candidate
    raise FileNotFoundError(
        f"Could not find '{path}'. Pass --data/--checkpoint or run with --synthetic."
    )


def make_synthetic_data(vocab_size: int | None = None) -> tuple[dict, dict]:
    rng = np.random.default_rng(0)
    V = SYNTHETIC_CONFIG["vocab_size"] if vocab_size is None else vocab_size
    N = SYNTHETIC_CONFIG["context_length"]
    D = SYNTHETIC_CONFIG["embedding_dim"]
    H = SYNTHETIC_CONFIG["hidden_dim"]
    M = SYNTHETIC_CONFIG["num_samples"]

    data = {
        "train_inputs": rng.integers(0, V, size=(M, N), dtype=np.int32),
        "vocab": [f"w{i}" for i in range(V)],
    }
    trained = {
        "word_embedding_weights": rng.normal(scale=0.1, size=(V, D)).astype(np.float32),
        "embed_to_hid_weights": rng.normal(scale=0.1, size=(H, N * D)).astype(np.float32),
        "hid_bias": np.zeros((H,), dtype=np.float32),
        "hid_to_output_weights": rng.normal(scale=0.1, size=(N * V, H)).astype(np.float32),
        "output_bias": np.zeros((N * V,), dtype=np.float32),
    }
    return data, trained


def inference(model: Model, data_inputs: torch.Tensor) -> float:
    batch_size = model.batch_size
    num_batches = data_inputs.shape[0] // batch_size
    loss_acc = torch.zeros((), dtype=torch.float32, device=model.device)
    for m in range(num_batches):
        batch = data_inputs[m * batch_size : (m + 1) * batch_size]
        mask = model.sample_input_mask(batch_size)
        input_masked = batch.masked_fill(mask, 0)
        target_masked = batch.masked_fill(~mask, 0)
        model.forward_and_loss(input_masked, target_masked, loss_acc=loss_acc)
    return (loss_acc / (num_batches * batch_size)).item()


class CUDAGraphRunner:
    """Captures one masked batch step in a CUDA Graph to eliminate Python launch overhead."""

    def __init__(self, model: Model):
        self.model = model
        B = model.batch_size
        N = model.context_length
        H = model.hidden_dim
        V = model.vocab_size
        device = model.device

        self.static_batch = torch.zeros((B, N), dtype=torch.int32, device=device)
        self.mask_idx = torch.empty((B,), dtype=torch.int64, device=device)
        self.mask = torch.empty((B, N), dtype=torch.bool, device=device)
        self.inv_mask = torch.empty((B, N), dtype=torch.bool, device=device)
        self.static_input = torch.empty((B, N), dtype=torch.int32, device=device)
        self.static_target = torch.empty((B, N), dtype=torch.int32, device=device)
        self.static_hidden = torch.empty((B, H), dtype=torch.float32, device=device)
        self.static_logits = torch.empty((B, N * V), dtype=torch.float32, device=device)
        self.static_probs = (
            torch.empty((B, N, V), dtype=torch.float32, device=device)
            if model.store_probs
            else None
        )
        self.loss_acc = torch.zeros((), dtype=torch.float32, device=device)

        def _step() -> None:
            self.mask_idx.random_(0, N)
            self.mask.zero_()
            self.mask.scatter_(1, self.mask_idx.unsqueeze(1), True)
            torch.logical_not(self.mask, out=self.inv_mask)
            self.static_input.copy_(self.static_batch).masked_fill_(self.mask, 0)
            self.static_target.copy_(self.static_batch).masked_fill_(self.inv_mask, 0)
            self.model.forward_and_loss(
                self.static_input,
                self.static_target,
                out_hidden=self.static_hidden,
                out_logits=self.static_logits,
                out_probs=self.static_probs,
                loss_acc=self.loss_acc,
            )

        # Warm up on a side stream so autotuning finishes before graph capture.
        side_stream = torch.cuda.Stream(device=device)
        side_stream.wait_stream(torch.cuda.current_stream(device=device))
        with torch.cuda.stream(side_stream):
            for _ in range(3):
                _step()
        torch.cuda.current_stream(device=device).wait_stream(side_stream)

        self.loss_acc.zero_()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            _step()

    def run_epoch(self, data_inputs: torch.Tensor) -> float:
        batch_size = self.model.batch_size
        num_batches = data_inputs.shape[0] // batch_size
        self.loss_acc.zero_()
        for m in range(num_batches):
            self.static_batch.copy_(data_inputs[m * batch_size : (m + 1) * batch_size])
            self.graph.replay()
        return (self.loss_acc / (num_batches * batch_size)).item()


def verify(model: Model, data_inputs: torch.Tensor) -> None:
    batch = data_inputs[: model.batch_size]
    mask = model.sample_input_mask(batch.shape[0])
    input_masked = batch.masked_fill(mask, 0)
    target_masked = batch.masked_fill(~mask, 0)

    orig_store = model.store_probs
    model.store_probs = True
    try:
        loss_tri = torch.zeros((), dtype=torch.float32, device=model.device)
        probs_tri, _ = model.forward_and_loss(input_masked, target_masked, loss_acc=loss_tri)
        probs_ref, loss_ref = model.forward_and_loss_reference(input_masked, target_masked)
    finally:
        model.store_probs = orig_store

    max_prob_diff = (probs_tri - probs_ref).abs().max().item()
    loss_diff = (loss_tri - loss_ref).abs().item()
    atol = 5e-3 if (model.use_tf32 or model.fast_exp) else 1e-4
    mode = f"{'tf32' if model.use_tf32 else 'ieee'}, {'exp2' if model.fast_exp else 'exp'}"
    print(f"Verify ({mode}): max |probs diff| = {max_prob_diff:.3e}, |loss diff| = {loss_diff:.3e}")
    assert torch.allclose(probs_tri, probs_ref, atol=atol, rtol=atol), (
        f"Probs mismatch: max diff {max_prob_diff}"
    )
    assert torch.allclose(loss_tri, loss_ref, atol=atol * model.batch_size, rtol=atol), (
        f"Loss mismatch: diff {loss_diff}"
    )

    if not orig_store:
        loss_noprobs = torch.zeros((), dtype=torch.float32, device=model.device)
        model.forward_and_loss(input_masked, target_masked, loss_acc=loss_noprobs)
        noprobs_diff = (loss_noprobs - loss_ref).abs().item()
        print(f"Verify (no-store-probs): |loss diff| = {noprobs_diff:.3e}")
        assert torch.allclose(loss_noprobs, loss_ref, atol=atol * model.batch_size, rtol=atol), (
            f"no-store-probs loss mismatch: diff {noprobs_diff}"
        )

    print("Verification passed.")


def print_best_configs(vocab_size: int) -> None:
    best_embed = getattr(fused_embed_linear_sigmoid_kernel, "best_config", None)
    if best_embed is not None:
        print(f"Best embed_linear_sigmoid config: {best_embed}")
    softmax_kernel = (
        fused_bias_softmax_ce_kernel
        if vocab_size <= SINGLE_PASS_MAX_V
        else fused_bias_softmax_ce_online_kernel
    )
    best_softmax = getattr(softmax_kernel, "best_config", None)
    if best_softmax is not None:
        print(f"Best bias_softmax_ce config:      {best_softmax}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Triton neural GloVe inference")
    parser.add_argument("--data", default="data.pk", help="Path to data.pk")
    parser.add_argument("--checkpoint", default="partially_trained.pk", help="Path to checkpoint")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic data matching repo shapes")
    parser.add_argument("--vocab-size", type=int, default=None, help="Override vocab size for --synthetic (e.g. 8192 to test online softmax)")
    parser.add_argument("--verify", action="store_true", help="Compare Triton output against PyTorch reference")
    parser.add_argument("--tf32", action="store_true", help="Enable TF32 in tl.dot on Ampere+ GPUs")
    parser.add_argument("--fast-exp", action="store_true", help="Use hardware exp2(x * log2e) instead of exp(x)")
    parser.add_argument("--no-store-probs", action="store_true", help="Skip writing softmax probabilities to HBM and skip unmasked slots")
    parser.add_argument("--cuda-graph", action="store_true", help="Replay each batch step via CUDA Graph to cut Python launch overhead")
    parser.add_argument("--do-bench", action="store_true", help="Report steady-state single-batch GPU latency via triton.testing.do_bench")
    parser.add_argument("--runs", type=int, default=10, help="Number of timed inference passes")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to run Triton kernels.")

    if args.synthetic:
        data, trained = make_synthetic_data(vocab_size=args.vocab_size)
    else:
        with open(resolve_path(args.data), "rb") as f:
            data = pickle.load(f)
        with open(resolve_path(args.checkpoint), "rb") as f:
            trained = pickle.load(f)

    data_inputs = torch.as_tensor(data["train_inputs"], dtype=torch.int32, device="cuda").contiguous()
    model = Model(
        trained=trained,
        batch_size=TRAIN_CONFIG["batch_size"],
        vocab_size=len(data["vocab"]),
        embedding_dim=TRAIN_CONFIG["embedding_dim"],
        hidden_dim=TRAIN_CONFIG["hidden_dim"],
        context_length=data_inputs.shape[1],
        device="cuda",
        use_tf32=args.tf32,
        store_probs=not args.no_store_probs,
        fast_exp=args.fast_exp,
    )

    # Warm up Triton autotuning/compilation with a dedicated accumulator.
    _ = inference(model, data_inputs[: model.batch_size])
    if args.verify:
        verify(model, data_inputs)

    if args.do_bench:
        batch = data_inputs[: model.batch_size]
        mask = model.sample_input_mask(batch.shape[0])
        input_masked = batch.masked_fill(mask, 0)
        target_masked = batch.masked_fill(~mask, 0)
        bench_loss = torch.zeros((), dtype=torch.float32, device=model.device)
        ms = triton.testing.do_bench(
            lambda: model.forward_and_loss(input_masked, target_masked, loss_acc=bench_loss)
        )
        print(f"Single-batch GPU latency (do_bench): {ms * 1000:.2f} us")

    graph_runner = CUDAGraphRunner(model) if args.cuda_graph else None

    torch.cuda.synchronize()
    start = time.perf_counter()
    train_loss = 0.0
    for _ in range(args.runs):
        if graph_runner is not None:
            train_loss = graph_runner.run_epoch(data_inputs)
        else:
            train_loss = inference(model, data_inputs)
    torch.cuda.synchronize()
    end = time.perf_counter()

    print_best_configs(model.vocab_size)
    mode = "CUDA Graph" if graph_runner is not None else "eager"
    print(f"Inference CE loss ({mode}): {train_loss:.4f}")
    print(f"GPU execution time is {(end - start) / args.runs:.4f} seconds on average of {args.runs} attempts.")


if __name__ == "__main__":
    main()
