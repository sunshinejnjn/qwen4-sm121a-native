# SPDX-License-Identifier: Apache-2.0
"""Tier 2 Stage 3: INT4 per-token-head KV cache for Qwen4Exp QSA on pre-SM80 GPUs.

Extends the plugin's QSA support to ``--kv-cache-dtype int4_per_token_head`` on
SM75 (RTX 2080 Ti class). Upstream vLLM accepts this dtype only via the generic
Triton attention backend; Qwen4Exp full-attention layers route to
``Qwen4ExpQSABackend``, whose whitelist never included int4 -- this module closes
that gap via in-memory splicing only (no site-packages edits), stacking on Tier 1
(``qsa_fp16``) and Stage 2 (``qsa_fp8_pth``) exactly like Stage 2 stacks on Tier 1.

Format (mirrors upstream ``vllm/v1/attention/ops/int4_per_token_head.py``):

- Each K or V token slot is ``[head_size//2 packed int4 bytes | float32 scale |
  12 B pad]`` -> ``cache_head_size = head_size//2 + 16`` (= 144 for head_dim 256);
  ``state_content_bytes = 2 * cache_head_size`` (= 288), filled via ``customize_spec``.
- Asymmetric per-(token, head) quantization at 16 levels: min/max include zero, one
  float32 ``scale`` covers the range, and the integer zero-point is steganographically
  stored in the low 4 mantissa bits of the packed scale (``(bits & -16) | (zp & 0xF)``
  bitcast back to float32). Dequantization ``x ~= (q - zp) * scale`` runs in fp32
  inside the reader kernel and rounds to the query dtype for both dots.
- Writer reuses upstream's proven ``_reshape_cache_int4_kernel`` through
  ``_run_reshape_kernel`` with inline-slot views for data and scales. v1 skips the
  RHT pre-rotation (quality is validated against the FP8-pth baseline on
  GSM8K/BoolQ/GPQA; adding host-side ``single_rht`` plus an inverse-RHT post-pass
  before the gate is the documented fallback if the gap warrants it).
- Reader is a NEW ``@triton.jit`` split-K kernel defined in THIS file: upstream
  kernels cannot be spliced (the decorator needs an on-disk source file), so this
  is a faithful copy of ``_qsa_sparse_paged_gqa_splitk_kernel`` with ONLY the K/V
  load sections replaced by packed-byte load + nibble unpack + dequant. Online
  softmax rescaling, the fused sigmoid output gate (applied after rounding to the
  output dtype in FP32), split-K partial/LSE stores and the merge-kernel contract
  are unchanged; the merge kernel itself is imported from upstream and reused as-is.

Env gate: ``QWEN4_QSA_INT4`` (default ``auto``): ``auto`` installs only when Tier 1
AND Stage 2 are installed (anchor stacking), the least-capable visible GPU is
< SM80, and the upstream int4 ops expose the writer plumbing this module reuses;
``on``/``off`` force/skip like the other gates. SM80+ stays stock by construction
(Tier 1's auto-gate), so forcing ``on`` cannot change SM80+ behavior unless the
lower tiers also injected there.
"""
from __future__ import annotations

import logging
import os

_LOG = logging.getLogger(__name__)
_TAG = "[qwen4-sm75-dflashvocatrimj-plugin:qsa-int4]"

_INSTALLED = False


def _env_mode() -> str:
    val = os.environ.get("QWEN4_QSA_INT4", "auto").strip().lower()
    if val in ("1", "on", "true", "yes"):
        return "on"
    if val in ("0", "off", "false", "no"):
        return "off"
    if val not in ("", "auto"):
        _LOG.warning("%s unrecognized QWEN4_QSA_INT4=%r; treating as 'auto'", _TAG, val)
    return "auto"


def _derive(anchor: str, old_sub: str, new_sub: str, label: str) -> str:
    """Replace ``old_sub`` in ``anchor`` exactly once; fail loudly otherwise."""
    n = anchor.count(old_sub)
    if n != 1:
        raise RuntimeError(
            f"{_TAG} {label}: derive target found {n} occurrences (expected 1): "
            f"{old_sub!r}"
        )
    return anchor.replace(old_sub, new_sub, 1)


# --------------------------------------------------------------------------
# Layout helpers + writer host glue
# --------------------------------------------------------------------------


def int4_cache_views(kv_cache, head_size: int):
    """Split a logical ``[B, H, N, 2 * (D//2 + 16)]`` inline INT4 cache into views.

    Returns ``(key_data, value_data, k_scale, v_scale)``: uint8 ``[B, N, H, D//2]``
    packed-nibble data views and float32 ``[B, N, H]`` scale views reinterpreted from
    the inline ``[D//2 : D//2 + 4]`` bytes of each slot (zero-point steganography in
    the low mantissa bits). Mirrors Stage 2's ``fp8_per_token_head_cache_views`` for
    the INT4 slot geometry. All returned views alias ``kv_cache`` -- never call
    ``.contiguous()`` on them before handing them to a writer/reader kernel that
    writes through ``slot_mapping``/page offsets into the ORIGINAL cache.
    """
    import torch

    slot_bytes = head_size // 2 + 16
    if (
        kv_cache.ndim != 4
        or kv_cache.dtype != torch.uint8
        or head_size <= 0
        or head_size % 2
        or kv_cache.shape[-1] != 2 * slot_bytes
    ):
        raise ValueError("QSA per-token-head INT4 cache has an invalid layout")
    key_slot, value_slot = kv_cache.transpose(1, 2).split(slot_bytes, dim=-1)
    packed = head_size // 2
    key_data = key_slot[..., :packed]
    value_data = value_slot[..., :packed]
    k_scale = key_slot[..., packed : packed + 4].view(torch.float32).squeeze(-1)
    v_scale = value_slot[..., packed : packed + 4].view(torch.float32).squeeze(-1)
    return key_data, value_data, k_scale, v_scale


def int4_write_kv(key, value, kv_cache, slot_mapping, head_size: int) -> None:
    """Quantize + scatter K/V into the inline INT4 per-token-head slot layout.

    Reuses upstream's writer kernel and launcher verbatim (asymmetric min/max-incl-0
    quantization at 16 levels with zp-in-scale-mantissa steganography); v1 feeds it
    un-rotated K/V (no RHT pre-rotation -- see module docstring). Key/value inputs
    are read-only here so ``strided`` views are fine; cache views must stay views.
    """
    from vllm.v1.attention.ops.int4_per_token_head import (
        _INT4_PACKING_FACTOR,
        _reshape_cache_int4_kernel,
        _run_reshape_kernel,
    )

    key_data, value_data, k_scale, v_scale = int4_cache_views(kv_cache, head_size)
    _run_reshape_kernel(
        _reshape_cache_int4_kernel,
        key=key.contiguous(),
        value=value.contiguous(),
        key_cache=key_data,
        value_cache=value_data,
        k_scale_cache=k_scale,
        v_scale_cache=v_scale,
        slot_mapping=slot_mapping,
        packing_factor=_INT4_PACKING_FACTOR,
    )


# Module-level function references injected into vllm's qsa module dict at install
# time so the spliced method bodies resolve them through their own globals.
_qdf_int4_write = None
_qdf_int4_attend = None


def _int4_write_impl(impl, key, value, kv_cache, slot_mapping) -> None:
    """Spliced do_kv_cache_update branch target."""
    int4_write_kv(key, value, kv_cache, slot_mapping, impl.head_size)
# --------------------------------------------------------------------------
# Reader kernel: INT4 split-K sparse attention (defined HERE because Triton
# needs an on-disk source file for @triton.jit; upstream kernels cannot be
# spliced into exec'd sources). This is a faithful copy of upstream
# ``_qsa_sparse_paged_gqa_splitk_kernel`` (ops/qsa.py) with ONLY the K/V load
# sections replaced by packed-byte load + nibble unpack + dequant. Selection
# helpers (``qsa_selected_tokens`` / ``qsa_selection_count``) resolve through
# this module's globals; the installer binds them before the first launch.
# --------------------------------------------------------------------------

from vllm.triton_utils import HAS_TRITON as _HAS_TRITON_INT4
from vllm.triton_utils import tl, triton


@triton.jit(
    do_not_specialize=["num_rows", "num_requests", "num_cache_blocks"],
    do_not_specialize_on_alignment=["positions_ptr", "token_to_req_ptr"],
)
def _qsa_int4_sparse_paged_gqa_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_scale_ptr,
    v_scale_ptr,
    indices_ptr,
    positions_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    softmax_scale,
    output_scale,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_ks_block,
    stride_ks_token,
    stride_ks_head,
    stride_vs_block,
    stride_vs_token,
    stride_vs_head,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    launch_pdl: tl.constexpr = False,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    position = tl.load(positions_ptr + row)
    valid_count = qsa_selection_count(position, BLOCK_TOPK, COMPRESS_RATIO)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE

    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    # exp2-based online softmax scale conversion; identical to upstream (the
    # per-token-head dequant scales are applied inside the K/V loads below).
    score_scale = softmax_scale * 1.4426950408889634

    tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))

    for tile in range(split_id, tile_end, NUM_SPLITS):
        columns = tile * BLOCK_N + column_offsets
        selected_token = qsa_selected_tokens(
            indices_ptr + row * stride_indices_row,
            position,
            columns,
            BLOCK_TOPK,
            COMPRESS_RATIO,
        )
        safe_token = tl.maximum(selected_token, 0)
        valid = (request >= 0) & (request < num_requests) & (selected_token >= 0)
        selected_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid &= selected_page < PAGE_TABLE_WIDTH
        physical_page = tl.load(
            block_table_ptr
            + safe_request * stride_table_req
            + tl.minimum(selected_page, PAGE_TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        # physical_page * block stride can overflow int32 for large caches.
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        # --- INT4 K load: packed bytes (one per dim PAIR), nibble unpack by
        # dim parity (low nibble = even dim), then dequant (q - zp) * scale in
        # fp32 and round to the query dtype for the QK dot. The packed scale
        # word carries the zero-point in its low mantissa bits (steganography
        # from the writer); recover both halves before dequantizing. Each byte
        # is addressed twice (dim // 2); L1 absorbs the duplicate fetches.
        keys_packed = tl.load(
            k_cache_ptr
            + safe_page[None, :] * stride_k_block
            + page_offset[None, :] * stride_k_token
            + kv_head * stride_k_head
            + (dim_offsets // 2)[:, None],
            mask=valid[None, :],
            other=0,
        )
        k_scale_word = tl.load(
            k_scale_ptr
            + safe_page[None, :] * stride_ks_block
            + page_offset[None, :] * stride_ks_token
            + kv_head * stride_ks_head,
            mask=valid[None, :],
            other=0.0,
        )
        k_bits = k_scale_word.to(tl.int32, bitcast=True)
        k_zp = (k_bits & 0xF).to(tl.float32)
        k_scale = (k_bits & -16).to(tl.float32, bitcast=True)
        k_q = tl.where(
            (dim_offsets % 2 == 0)[:, None],
            keys_packed & 0xF,
            (keys_packed >> 4) & 0xF,
        ).to(tl.float32)
        keys = ((k_q - k_zp) * k_scale).to(query.dtype)
        # --- INT4 V load: same unpack/dequant contract as K; V keeps the
        # query dtype for the PV dot (P <= 1 so fp16/bf16 range suffices).
        values_packed = tl.load(
            v_cache_ptr
            + safe_page[:, None] * stride_v_block
            + page_offset[:, None] * stride_v_token
            + kv_head * stride_v_head
            + (dim_offsets // 2)[None, :],
            mask=valid[:, None],
            other=0,
        )
        v_scale_word = tl.load(
            v_scale_ptr
            + safe_page[:, None] * stride_vs_block
            + page_offset[:, None] * stride_vs_token
            + kv_head * stride_vs_head,
            mask=valid[:, None],
            other=0.0,
        )
        v_bits = v_scale_word.to(tl.int32, bitcast=True)
        v_zp = (v_bits & 0xF).to(tl.float32)
        v_scale = (v_bits & -16).to(tl.float32, bitcast=True)
        v_q = tl.where(
            (dim_offsets % 2 == 0)[None, :],
            values_packed & 0xF,
            (values_packed >> 4) & 0xF,
        ).to(tl.float32)
        values = ((v_q - v_zp) * v_scale).to(query.dtype)
        scores = tl.dot(query, keys)
        scores *= score_scale
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        accumulator = tl.dot(
            probabilities.to(values.dtype),
            values,
            acc=accumulator * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    # output_scale is 1.0 for INT4 (the per-token-head scales are applied in the
    # loads); kept as a parameter for parity with the upstream kernel shape.
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    normalized_output = tl.where(
        has_values[:, None],
        accumulator * inv_normalizer[:, None],
        0.0,
    )
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if NUM_SPLITS == 1:
        # Preserve the unfused path's output-dtype rounding before applying the
        # gate in FP32 (verbatim upstream behavior).
        normalized_output = normalized_output.to(output_ptr.dtype.element_ty)
        output_gate = tl.load(
            output_gate_ptr
            + row * stride_output_gate_row
            + (first_head + head_offsets[:, None]) * stride_output_gate_head
            + dim_offsets[None, :],
            mask=output_mask,
            other=0.0,
        ).to(tl.float32)
        normalized_output = normalized_output.to(tl.float32) * tl.sigmoid(output_gate)
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = (split_id * num_rows + row).to(tl.int64)
        tl.store(
            partial_output_ptr
            + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None])
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )
        if launch_pdl:
            tl.extra.cuda.gdc_launch_dependents()


# --------------------------------------------------------------------------
# Reader host glue (called from the spliced attend_paged int4 branch)
# --------------------------------------------------------------------------


def _int4_attend(
    impl,
    layer: "torch.nn.Module",
    rows,
    kv_cache: "torch.Tensor",
    block_table: "torch.Tensor",
    compress_ratio: int,
    use_prefill_config: bool,
) -> None:
    """Attend ``rows`` over an INT4 per-token-head KV cache.

    Called from the spliced ``attend_paged`` int4 branch. Splits the logical
    ``[B, H, N, 2*(D//2+16)]`` uint8 cache into packed-data views plus float32
    per-token-head scale views and runs this module's split-K kernel once for
    the whole batch -- decode and prefill rows share one call because
    ``use_prefill_config`` only selects tile tuning and never changes results.
    When the selected config splits more than one way, the UPSTREAM merge kernel
    (imported and reused as-is, not copied) combines the FP32 partials; its
    LSE-weighted merge + output-dtype rounding + FP32 gate contract is unchanged.
    ``softmax_scale`` is plain ``head_dim**-0.5`` (v1 has no RHT pre-rotation)
    and ``output_scale`` is 1.0 (the per-token-head scales are applied inside the
    kernel's dequant). Config selection reuses upstream ``_select_config`` with
    ``is_fp8=False`` so workspace reservation stays consistent with the default
    tile table this hardware falls into.
    """
    import torch

    from vllm.models.qwen4_exp.nvidia.ops import qsa as _ops_qsa
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import qsa_selection_width
    from vllm.platforms import current_platform

    head_size = impl.head_size
    key_data, value_data, k_scale, v_scale = int4_cache_views(kv_cache, head_size)
    query = rows.query
    if query.dtype != layer.q_dtype or query.dtype not in (
        torch.float16,
        torch.bfloat16,
    ):
        raise NotImplementedError(
            "Qwen4Exp QSA INT4 per-token-head requires FP16/BF16 Q"
        )
    out = rows.output
    assert rows.output_gate.is_contiguous()
    output_gate_view = rows.output_gate.view_as(query)
    if query.shape[0] == 0:
        return

    indices = rows.block_indices
    positions = rows.positions
    token_to_req = rows.token_to_req
    if indices.ndim != 2 or indices.shape[0] != query.shape[0]:
        raise ValueError("QSA indices must have one row per query")
    assert indices.dtype == block_table.dtype == torch.int32
    assert token_to_req.dtype == torch.int32
    assert positions.dtype == torch.int64 and positions.stride(0) == 1
    assert query.stride(2) == key_data.stride(3) == value_data.stride(3) == 1
    assert query.device == key_data.device == value_data.device

    num_kv_heads = key_data.shape[2]
    group_size = query.shape[1] // num_kv_heads
    block_m = triton.next_power_of_2(group_size)
    block_topk = indices.shape[1]
    selection_width = qsa_selection_width(block_topk, compress_ratio)
    block_n, partial_warps, num_tiles, num_splits = _ops_qsa._select_config(
        query.shape[0], num_kv_heads, use_prefill_config, selection_width, False
    )

    # Split=1 writes output directly and compiles out all workspace accesses.
    if num_splits == 1:
        partial_output = out
        partial_lse = out
    else:
        # FP32 partials preserve accuracy across splits; reuse shared workspace.
        partial_output, partial_lse = _ops_qsa.alloc_qsa_splitk_partials(
            num_splits, query
        )

    # Only overlap when a merge kernel follows; single-pass has no consumer to chain.
    use_pdl = num_splits > 1 and current_platform.is_arch_support_pdl()
    partial_grid = (query.shape[0], num_kv_heads, num_splits)
    _qsa_int4_sparse_paged_gqa_splitk_kernel[partial_grid](
        query,
        key_data,
        value_data,
        k_scale,
        v_scale,
        indices,
        positions,
        block_table,
        token_to_req,
        partial_output,
        partial_lse,
        out,
        query.shape[2] ** -0.5,
        1.0,
        output_gate_view,
        query.stride(0),
        query.stride(1),
        key_data.stride(0),
        key_data.stride(1),
        key_data.stride(2),
        value_data.stride(0),
        value_data.stride(1),
        value_data.stride(2),
        k_scale.stride(0),
        k_scale.stride(1),
        k_scale.stride(2),
        v_scale.stride(0),
        v_scale.stride(1),
        v_scale.stride(2),
        indices.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        query.shape[0],
        key_data.shape[0],
        block_table.shape[0],
        TOPK=selection_width,
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        PAGE_SIZE=key_data.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=query.shape[2],
        NUM_QUERY_HEADS=query.shape[1],
        NUM_SPLITS=num_splits,
        NUM_TILES=num_tiles,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=partial_warps,
        num_stages=2,
        launch_pdl=use_pdl,
    )
    if num_splits == 1:
        return

    _ops_qsa._qsa_merge_splitk_kernel[(query.shape[0], query.shape[1])](
        partial_output,
        partial_lse,
        out,
        output_gate_view,
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        query.shape[0],
        HEAD_DIM=query.shape[2],
        NUM_QUERY_HEADS=query.shape[1],
        NUM_SPLITS=num_splits,
        BLOCK_SPLITS=triton.next_power_of_2(num_splits),
        num_warps=2,
        num_stages=1,
        launch_pdl=use_pdl,
    )


# --------------------------------------------------------------------------
# Backend hooks (int4 variants; stacked over Stage 2's replacements)
# --------------------------------------------------------------------------


def _backend_customize_spec_int4(cls, spec):
    """Fill ``state_content_bytes`` for INT4 per-token-head specs that left it
    unset -- and keep Stage 2's FP8-pth handling intact (this classmethod REPLACES
    Stage 2's, so both modes must be covered here).

    Each token slot carries K and V of ``head_size//2`` packed int4 bytes plus a
    float32 scale each (16 bytes of padding included), i.e. ``head_size + 32``
    bytes of cache content per token (= ``2 * cache_head_size`` with
    ``cache_head_size = head_size//2 + 16``; 288 B for head_dim 256)."""
    from dataclasses import replace

    from vllm.v1.kv_cache_interface import KVQuantMode

    if spec.state_content_bytes is not None:
        return spec
    if spec.kv_quant_mode == KVQuantMode.INT4_PER_TOKEN_HEAD:
        return replace(spec, state_content_bytes=spec.head_size + 32)
    if spec.kv_quant_mode == KVQuantMode.FP8_PER_TOKEN_HEAD:
        return replace(spec, state_content_bytes=2 * (spec.head_size + 16))
    return spec


def _int4_ops_ok() -> bool:
    """Whether upstream vLLM exposes the INT4 writer plumbing this module reuses
    (quantize+pack kernel, its launcher, and the packing factor) plus the
    ``KVQuantMode.INT4_PER_TOKEN_HEAD`` enum. False when the installed vLLM differs
    too much, so int4 stays off and the FP8-pth path is untouched."""
    try:
        from vllm.v1.attention.ops.int4_per_token_head import (
            _INT4_PACKING_FACTOR,
            _reshape_cache_int4_kernel,
            _run_reshape_kernel,
        )
        from vllm.v1.kv_cache_interface import KVQuantMode

        return (
            hasattr(KVQuantMode, "INT4_PER_TOKEN_HEAD")
            and callable(_reshape_cache_int4_kernel)
            and callable(_run_reshape_kernel)
            and _INT4_PACKING_FACTOR == 2
        )
    except Exception:
        return False
# --------------------------------------------------------------------------
# Installer (Stage 3) -- stacks on Tier 1 + Stage 2 generated sources
# --------------------------------------------------------------------------


def install_qsa_int4() -> bool:
    """Inject INT4 per-token-head KV cache support per the gating rules.

    Stacks on Tier 1 (``qsa_fp16``) AND Stage 2 (``qsa_fp8_pth``): every method
    anchor below targets Stage 2's OUTPUT text (its exec'd generated source via
    the ``__qwen4_sm75_dflashvocatrimj_plugin_source__`` stash), so both tiers
    must be installed or this returns False without injecting. Returns True when
    the end state is healthy (injected, natively supported, or not needed); any
    splice failure rolls back completely and leaves the FP8-pth path intact
    (fail-closed).

    Anchor maintenance note: the (old, new) transform tuples below are matched
    against Stage 2's generated source, NOT pristine vLLM source. If Stage 2's
    anchors or replacement texts change, these must change with them; the
    count==1 assertions in ``_splice_once``/``_derive`` make a mismatch fail
    loudly (rollback) rather than silently mis-splice."""
    global _INSTALLED
    if _INSTALLED:
        return True

    mode = _env_mode()
    if mode == "off":
        _LOG.info("%s QSA INT4-pth injection disabled via QWEN4_QSA_INT4=off", _TAG)
        return True

    # Stage 3 stacks on Tier 1 + Stage 2: its anchors are their generated sources.
    # Without both tiers those methods are stock/FP16-only and the anchors would
    # not match, so require them. (If a future vLLM supports these dtypes
    # natively, the lower tiers skip injection themselves and this tier skips
    # too -- fail-closed, SM80+ behavior unchanged.)
    try:
        from . import qsa_fp16

        if not qsa_fp16._INSTALLED:
            _LOG.info(
                "%s Tier 1 (QSA FP16) is not installed; INT4-pth needs it as a base "
                "(SM80+ keeps stock behavior); skipping",
                _TAG,
            )
            return False
        from . import qsa_fp8_pth

        if not qsa_fp8_pth._INSTALLED:
            _LOG.info(
                "%s Stage 2 (QSA FP8-pth) is not installed; INT4-pth anchors target "
                "Stage 2's generated source -- enable QWEN4_QSA_PTH=on together with "
                "QWEN4_QSA_INT4=on; skipping",
                _TAG,
            )
            return False
    except Exception as exc:
        _LOG.warning(
            "%s cannot import Tier-1/Stage-2 modules (%s); skipping INT4-pth",
            _TAG,
            exc,
        )
        return False

    # Capability gate (auto): int4-pth is only meaningful where Tier 1 injected,
    # i.e. pre-SM80. SM80+ keeps stock behavior by construction.
    if mode == "auto":
        try:
            cap = qsa_fp16._probe_min_capability()
        except Exception:
            cap = None
        if cap is None:
            _LOG.warning(
                "%s GPU capability probe failed; skipping INT4-pth. Force with "
                "QWEN4_QSA_INT4=on if this host really needs it.",
                _TAG,
            )
            return False
        if cap >= (8, 0):
            _LOG.info(
                "%s least-capable visible GPU reports compute capability %s.%s; "
                "INT4-pth not needed (SM80+ uses the stock/FP16 path)",
                _TAG,
                cap[0],
                cap[1],
            )
            return True

    # Upstream vLLM must expose the int4 writer plumbing this tier reuses plus
    # the KVQuantMode enum; otherwise int4 stays off and lower tiers untouched.
    if not _int4_ops_ok():
        _LOG.warning(
            "%s upstream int4 ops (_reshape_cache_int4_kernel / _run_reshape_kernel / "
            "_INT4_PACKING_FACTOR / KVQuantMode.INT4_PER_TOKEN_HEAD) unavailable; "
            "skipping INT4-pth (FP16/FP8-pth paths unaffected)",
            _TAG,
        )
        return False

    try:
        # Import order matters: nvidia/qsa.py and nvidia/model.py have a circular
        # import that only resolves when `model` is imported first.
        from vllm.models.qwen4_exp.nvidia import model as _qwen4_model_mod  # noqa: F401
        from vllm.models.qwen4_exp.nvidia import qsa as qsa_mod
        from vllm.model_executor.warmup import qwen4_exp_qsa_warmup as warmup_mod
        from .qsa_fp16 import (
            _replace_class_attr,
            _replace_method,
            _replace_module_function,
        )
    except Exception as exc:
        _LOG.warning(
            "%s could not import QSA modules (%s); skipping INT4-pth", _TAG, exc
        )
        return False

    # Native support probe: a newer vLLM may already accept int4 pth; then its own
    # code owns it and our anchors would be stale anyway.
    backend = qsa_mod.Qwen4ExpQSABackend
    if "int4_per_token_head" in backend.supported_kv_cache_dtypes:
        _LOG.info(
            "%s installed vLLM already supports INT4 per-token-head natively; "
            "skipping injection",
            _TAG,
        )
        return True

    rollbacks: list = []

    def _run(fn, *args, **kwargs):
        rollbacks.append(fn(*args, **kwargs))

    try:
        # --- this module's globals: selection helpers for the split-K kernel ---
        # Triton resolves kernel-body callees through the defining module's globals
        # at compile time; upstream ops/qsa.py does the same via its module-level
        # import from .qsa_indexer. Bind them here (before any launch) so the new
        # kernel can call them; removed on rollback if newly added.
        from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as _qsa_indexer_mod

        _mod_globals = globals()
        _bound_helpers = []
        for _name in ("qsa_selected_tokens", "qsa_selection_count"):
            if _name not in _mod_globals:
                _mod_globals[_name] = getattr(_qsa_indexer_mod, _name)
                _bound_helpers.append(_name)

        def _undo_helper_bindings():
            for _name in _bound_helpers:
                _mod_globals.pop(_name, None)

        rollbacks.append(_undo_helper_bindings)

        # --- qsa.py module dict: int4 writer / reader host glue ---------------
        # The exec'd method sources run in qsa.py's namespace; expose this module's
        # host functions there under plugin-prefixed names (same pattern as Stage
        # 2's _qdf_pth_attend) so late-bound name resolution works at call time.
        setattr(qsa_mod, "_qdf_int4_write", _int4_write_impl)

        def _undo_int4_write():
            delattr(qsa_mod, "_qdf_int4_write")

        rollbacks.append(_undo_int4_write)

        setattr(qsa_mod, "_qdf_int4_attend", _int4_attend)

        def _undo_int4_attend():
            delattr(qsa_mod, "_qdf_int4_attend")

        rollbacks.append(_undo_int4_attend)

        # --- backend class attributes ----------------------------------------
        # supported_kv_cache_dtypes: Stage 2 replaced it with its own list; copy
        # and append so any dtype a newer vLLM added survives (_replace_class_attr
        # stashes the pre-int4 list object for rollback -- copy first so the
        # stash stays intact). The native probe above guarantees "int4_per_token_head"
        # is absent from the current list.
        dtypes = list(backend.supported_kv_cache_dtypes)
        dtypes.append("int4_per_token_head")
        _run(
            _replace_class_attr,
            backend,
            "supported_kv_cache_dtypes",
            dtypes,
            "backend supported_kv_cache_dtypes +int4",
        )

        # customize_spec: REPLACES Stage 2's classmethod; _backend_customize_spec_int4
        # covers BOTH INT4 and FP8-per-token-head modes (rollback restores Stage 2's).
        _run(
            _replace_class_attr,
            backend,
            "customize_spec",
            classmethod(_backend_customize_spec_int4),
            "backend customize_spec int4",
        )

        # supports_per_head_quant_scales needs NO change: Stage 2 set it to True and
        # INT4 per-token-head also carries per-(token, head) float32 scales.

        # --- Impl.__init__ (stacks on Stage 2's exec'd source) ---------------
        # All anchors below match Stage 2's OUTPUT text verbatim (count==1 asserted
        # by _splice_once; a mismatch fails closed via rollback). Verified against
        # the installed vLLM source on both target machines; do not reformat them.

        # Whitelist entries + message (+int4). Base text = Stage 2's derived output.
        impl_whitelist_msg_old = (
            '"Qwen4Exp QSA requires an FP16/BF16, FP8-e4m3, FP8 per-token-head '
            'or NVFP4 main KV cache"'
        )
        impl_whitelist_msg_new = (
            '"Qwen4Exp QSA requires an FP16/BF16, FP8-e4m3, FP8 per-token-head, '
            'INT4 per-token-head or NVFP4 main KV cache"'
        )

        _run(
            _replace_method,
            qsa_mod.Qwen4ExpQSAImpl,
            "__init__",
            [
                (
                    '        "fp8_e4m3",\n        "fp8_per_token_head",\n        "nvfp4",',
                    '        "fp8_e4m3",\n        "fp8_per_token_head",\n'
                    '        "int4_per_token_head",\n        "nvfp4",',
                ),
                (impl_whitelist_msg_old, impl_whitelist_msg_new),
                # is_int4 flag + head_dim/HiSparse checks (+int4), appended after
                # Stage 2's is_pth check block (both flags stay adjacent to checks).
                (
                    '                "QSA FP8 per-token-head does not support HiSparse"\n'
                    "            )\n",
                    '                "QSA FP8 per-token-head does not support HiSparse"\n'
                    "            )\n"
                    '    self.is_int4 = kv_cache_dtype == "int4_per_token_head"\n'
                    "    if self.is_int4:\n"
                    "        if head_size != 256:\n"
                    "            raise NotImplementedError(\n"
                    '                "QSA INT4 per-token-head requires head_dim=256"\n'
                    "            )\n"
                    "        if index_group is not None:\n"
                    "            raise NotImplementedError(\n"
                    '                "QSA INT4 per-token-head does not support HiSparse"\n'
                    "            )\n",
                ),
                # cache_head_size expression (+int4): head_size//2 packed bytes + 16 B
                # scale/pad = 144 for head_dim 256 (= state_content_bytes//2).
                (
                    "        else head_size + 16\n"
                    "        if self.is_pth\n"
                    "        else head_size\n",
                    "        else head_size + 16\n"
                    "        if self.is_pth\n"
                    "        else head_size // 2 + 16\n"
                    "        if self.is_int4\n"
                    "        else head_size\n",
                ),
            ],
            "Impl.__init__ int4",
        )

        # --- Attention.__init__ (stacks on Stage 2's exec'd source) ----------
        # Same whitelist entries/message text as Impl's (both tiers derived them);
        # matched within THIS method's source where each occurs exactly once.
        storage_tuple_old = (
            'and self.kv_cache_dtype not in ("fp8", "fp8_e4m3", '
            '"fp8_per_token_head", "nvfp4")'
        )
        storage_tuple_new = (
            'and self.kv_cache_dtype not in ("fp8", "fp8_e4m3", '
            '"fp8_per_token_head", "int4_per_token_head", "nvfp4")'
        )

        # SM89 fp8-only storage gate: int4-pth is software-quantized (uint8 storage
        # by design), so exempt it alongside Stage 2's pth exemption.
        sm89_gate_old = '        and self.kv_cache_dtype != "fp8_per_token_head"\n'
        sm89_gate_new = (
            "        and self.kv_cache_dtype not in ("
            '"fp8_per_token_head", "int4_per_token_head")\n'
        )

        # Fused-pre-indexer bypass: the fused prepare path assumes a stock slot
        # layout; int4 packs two values per byte + inline scale (same reasoning as
        # Stage 2's is_pth bypass).
        fused_bypass_old = "        and not self.impl.is_pth\n"
        fused_bypass_new = (
            "        and not self.impl.is_pth\n"
            "        and not self.impl.is_int4\n"
        )

        # Append after Stage 2's flashinfer native gate: fail fast at construction if
        # upstream's int4 writer plumbing is absent (mirrors Stage 2's gate style).
        native_gate_tail_old = "            ) from _qdf_exc\n"
        int4_native_gate = (
            "\n"
            "    # [qwen4-sm75-dflashvocatrimj-plugin] INT4 per-token-head is served by the\n"
            "    # plugin's Triton split-K reader over upstream's int4 writer plumbing; fail\n"
            "    # fast at construction if that plumbing is absent.\n"
            '    if self.kv_cache_dtype == "int4_per_token_head":\n'
            "        try:\n"
            "            from vllm.v1.attention.ops.int4_per_token_head import (  # noqa: F401\n"
            "                _INT4_PACKING_FACTOR,\n"
            "                _reshape_cache_int4_kernel,\n"
            "                _run_reshape_kernel,\n"
            "            )\n"
            "\n"
            "            from vllm.v1.kv_cache_interface import KVQuantMode  # noqa: F401\n"
            "\n"
            "            assert _INT4_PACKING_FACTOR == 2\n"
            '            assert hasattr(KVQuantMode, "INT4_PER_TOKEN_HEAD")\n'
            "        except Exception as _qdi_exc:\n"
            "            raise NotImplementedError(\n"
            '                "Qwen4Exp QSA INT4 per-token-head requires upstream int4 ops "\n'
            '                f"(writer kernel + packing factor): {_qdi_exc!r}"\n'
            "            ) from _qdi_exc\n"
        )

        _run(
            _replace_method,
            qsa_mod.Qwen4ExpQSAAttention,
            "__init__",
            [
                (
                    '        "fp8_e4m3",\n        "fp8_per_token_head",\n        "nvfp4",',
                    '        "fp8_e4m3",\n        "fp8_per_token_head",\n'
                    '        "int4_per_token_head",\n        "nvfp4",',
                ),
                (impl_whitelist_msg_old, impl_whitelist_msg_new),
                (storage_tuple_old, storage_tuple_new),
                (sm89_gate_old, sm89_gate_new),
                (fused_bypass_old, fused_bypass_new),
                (native_gate_tail_old, native_gate_tail_old + int4_native_gate),
            ],
            "Attention.__init__ int4",
        )

        # --- Impl.do_kv_cache_update: int4 writer branch ----------------------
        # Inserted BEFORE Stage 2's flashinfer pth branch (dtypes are mutually
        # exclusive; order only matters for readability). Delegates to this module's
        # writer host glue via the _qdf_int4_write module-dict binding above.
        _run(
            _replace_method,
            qsa_mod.Qwen4ExpQSAImpl,
            "do_kv_cache_update",
            [
                (
                    '    """Scatter K/V using the same layout and scales as the fused writer."""\n'
                    "    if self.is_pth:\n",
                    '    """Scatter K/V using the same layout and scales as the fused writer."""\n'
                    "    if self.is_int4:\n"
                    "        _qdf_int4_write(self, key, value, kv_cache, slot_mapping)\n"
                    "        return\n"
                    "    if self.is_pth:\n",
                ),
            ],
            "do_kv_cache_update int4 writer",
        )

        # --- Impl.attend_paged: int4 reader branch ----------------------------
        # Inserted BEFORE Stage 2's pth branch and before any _attend_split_k call
        # so the int4 dtype never reaches the stock/BF16 split-K path; returns
        # unconditionally via this module's reader host glue (_qdf_int4_attend).
        _run(
            _replace_method,
            qsa_mod.Qwen4ExpQSAImpl,
            "attend_paged",
            [
                (
                    "    compress_ratio = layer.indexer.compress_ratio\n"
                    "    if self.is_pth:\n",
                    "    compress_ratio = layer.indexer.compress_ratio\n"
                    "    if self.is_int4:\n"
                    "        _qdf_int4_attend(\n"
                    "            self,\n"
                    "            layer,\n"
                    "            rows,\n"
                    "            kv_cache,\n"
                    "            block_table,\n"
                    "            compress_ratio,\n"
                    "            use_prefill_config,\n"
                    "        )\n"
                    "        return\n"
                    "    if self.is_pth:\n",
                ),
            ],
            "attend_paged int4 reader",
        )

        # --- Bind host-glue helpers into the exec'd methods' namespaces -------
        # ``_replace_method`` builds each new function's globals as a FROZEN
        # snapshot ``dict(old_fn.__globals__)``. For these two methods ``old_fn``
        # is Stage 2's *exec'd* function, whose ``__globals__`` is Stage 2's
        # snapshot -- it cannot contain names this tier setattr'd onto the live
        # ``qsa_mod`` afterwards (Stage 2 worked only because its ``old_fn`` was
        # the on-disk original whose ``__globals__`` IS the live module dict).
        # Without this, the spliced bodies raise ``NameError: _qdf_int4_write``
        # at runtime. Inject the helpers directly into each new function's
        # ``__globals__`` (a private dict per exec'd function). This dies with
        # ``new_fn`` on rollback (the undo restores Stage 2's function), so no
        # separate undo entry is needed.
        _impl_cls = qsa_mod.Qwen4ExpQSAImpl
        _impl_cls.__dict__["do_kv_cache_update"].__globals__["_qdf_int4_write"] = (
            _int4_write_impl
        )
        _impl_cls.__dict__["attend_paged"].__globals__["_qdf_int4_attend"] = (
            _int4_attend
        )

        # --- Attention.get_kv_cache_config: state_content_bytes for int4 ------
        # 2 * cache_head_size = head_size + 32 (288 B for head_dim 256), consistent
        # with _backend_customize_spec_int4's INT4 branch.
        _run(
            _replace_method,
            qsa_mod.Qwen4ExpQSAAttention,
            "get_kv_cache_config",
            [
                (
                    "2 * self.impl.cache_head_size if self.impl.is_nvfp4 or self.impl.is_pth else None",
                    "2 * self.impl.cache_head_size if self.impl.is_nvfp4 or self.impl.is_pth or self.impl.is_int4 else None",
                ),
            ],
            "get_kv_cache_config int4 state_content_bytes",
        )

        # --- caller warmup: skip the Triton sparse-attention warmup for int4 ---
        # Two reasons: (1) the packed slot layout makes the cache head size a
        # non-power-of-two, which the upstream warmup kernel cannot compile against
        # (same reasoning as Stage 2's pth skip); (2) the int4 reader is THIS
        # module's kernel, not the upstream sparse kernel the warmup compiles. The
        # int4 kernel JIT-compiles on first use. Appended after Stage 2's pth skip
        # block at the same indent level (anchor = Stage 2's generated text).
        warmup_skip_old = (
            '            "owner uses FP8 per-token-head (native path)."\n'
            "        )\n"
            "        return"
        )
        warmup_skip_new = warmup_skip_old + (
            "\n"
            "    if owner.impl.is_int4:\n"
            "        # [qwen4-sm75-dflashvocatrimj-plugin] INT4 per-token-head main attention is\n"
            "        # served by this plugin's Triton split-K reader; the upstream Triton\n"
            "        # sparse-attention warmup compiles against the stock slot layout and cannot\n"
            "        # handle the packed int4 layout (cache head size is not a power of two).\n"
            "        # Skip it; the int4 kernel JIT-compiles on first use.\n"
            "        logger.info(\n"
            '            "Skipped Qwen4Exp QSA Triton sparse-attention warmup: "\n'
            '            "owner uses INT4 per-token-head (plugin reader)."\n'
            "        )\n"
            "        return"
        )

        _run(
            _replace_module_function,
            warmup_mod,
            "qwen4_exp_qsa_triton_warmup",
            [(warmup_skip_old, warmup_skip_new)],
            "qwen4_exp_qsa_triton_warmup int4 skip",
        )

    except Exception as exc:
        for undo in reversed(rollbacks):
            try:
                undo()
            except Exception:  # best-effort; a stale attribute beats a crash
                _LOG.exception("%s rollback step failed", _TAG)
        _LOG.warning(
            "%s INT4-pth injection failed and was rolled back (%s); running the "
            "Tier-1/Stage-2 path unchanged. The installed vLLM likely differs from "
            "the version this plugin was written against.",
            _TAG,
            exc,
        )
        return False

    _INSTALLED = True
    _LOG.info("%s INT4-pth injection installed (QWEN4_QSA_INT4=%s)", _TAG, mode)
    return True