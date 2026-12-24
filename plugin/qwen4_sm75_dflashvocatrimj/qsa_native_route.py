# SPDX-License-Identifier: Apache-2.0
"""Tier 2: FlashInfer native QSA routing for Qwen4Exp QSA on pre-SM80 GPUs.

Ports the native-QSA routing from vllm#75455 into this plugin using an
in-memory monkey-patch wrapper -- no edits under ``site-packages/vllm`` and no
edits under ``site-packages/flashinfer`` (the flashinfer side was already
vendor-patched in Phase A; see the repo notes / memory).

What it does
------------
``vllm.models.qwen4_exp.nvidia.ops.qsa.qsa_sparse_paged_attention`` normally
runs vLLM's Triton split-K kernel (the path stock vLLM falls back to on devices
where ``is_flashinfer_qsa_supported`` -- which requires an SM100-family GPU --
is false). On compute capabilities in [7.5, 8.0) (Turing, e.g. RTX 2080 Ti) the
FlashInfer *native* QSA kernels are available; this module wraps that function so
eligible calls are routed to FlashInfer native QSA and everything else falls
through to the wrapped function unchanged (fail-safe).

The wrapper wraps whatever function object currently occupies the module attribute
at install time -- which is Tier 1's FP16-injected version when ``install_qsa_fp16``
ran successfully first -- so Tier 1 and Tier 2 compose cleanly and Tier 2 never needs
``inspect.getsource`` on an exec'd function (it only calls it as the fallback).

Gating ("SM80+ keeps stock behavior", constructively)
-----------------------------------------------------
The wrapper only routes to native when the call's device reports compute capability in
[7.5, 8.0). #75455 itself allows major <= 9; this plugin narrows that to major == 7 per
the "SM80+ no difference" requirement, so on SM80+ devices the wrapper always delegates
to the wrapped function and behavior is bit-identical to stock/Tier-1 vLLM by construction.
If FlashInfer's native QSA entry is unavailable (e.g. flashinfer not vendor-patched), or any
unexpected condition arises during a call, routing is disabled / falls back and behavior is unchanged.

Env gate: ``QWEN4_QSA_NATIVE`` (default ``auto``):
* ``auto`` -- install only when the least-capable visible GPU is < SM80 (mirrors
              ``QWEN4_QSA_FP16``); SM80+ hosts keep stock behavior without paying wrapper overhead.
* ``1``/``on``/``true``/``yes`` -- force-install (the per-call capability gate still applies, so SM80+
              remains unchanged even when forced).
* ``0``/``off``/``false``/``no`` -- skip entirely (pure stock/Tier-1 behavior).

Staging
-------
Stage 1a (this module): FP16 Q attention -> native routing only. Tight scope matching the current
service config (kv_cache_dtype=auto -> fp16). Stage 1b will add FP16 indexer routing; Stage 2 will add
FP8 per-token-head KV cache support (the ``k_sf``/``v_sf`` plumbing in ``_qsa_sparse_paged_attention_native``
is already forward-compatible for that).
"""
from __future__ import annotations

import functools
import inspect
import logging
import math
import os

import torch

_LOG = logging.getLogger(__name__)
_TAG = "[qwen4-sm75-dflashvocatrimj-plugin:qsa-native]"

_INSTALLED = False
_UNINSTALL: list = []  # list of (mod, attr_name, original); consumed by uninstall_qsa_native_route()

# --- Constants ported from vllm#75455 ops/qsa_native.py -------------------
_NATIVE_QSA_BLOCK_DIM = 256
_NATIVE_QSA_MAX_GROUP_SIZE = 16

# Plugin policy gate vs upstream #75455: upstream allows capability major <= 9; this plugin narrows native routing to major == 7 only so SM80+ hardware keeps bit-identical stock behavior by construction (the stated plugin requirement). Bumping this upper bound would re-enable upstream breadth but relax the no-diff guarantee on SM80+.
_NATIVE_QSA_MIN_CAPABILITY = (7, 5)
_PLUGIN_MAX_MAJOR_EXCLUSIVE = 8

# Indexer (MQA logits) native-routing constants, ported from #75455 ops/qsa_native.py.
# The indexer head_dim is 128 (vs the 256 attention head_dim); the indexer is a single
# KV head with at most this many query heads.
_NATIVE_QSA_INDEXER_HEAD_DIM = 128
_NATIVE_QSA_INDEXER_MAX_HEADS = 8
_LOW_PRECISION_DTYPES = (torch.float16, torch.bfloat16)


def _env_mode() -> str:
    val = os.environ.get("QWEN4_QSA_NATIVE", "auto").strip().lower()
    if val in ("1", "on", "true", "yes"):
        return "on"
    if val in ("0", "off", "false", "no"):
        return "off"
    if val not in ("", "auto"):
        _LOG.warning("%s unrecognized QWEN4_QSA_NATIVE=%r; treating as 'auto'", _TAG, val)
    return "auto"


@functools.cache
def has_flashinfer_qsa_native() -> bool:
    """Whether FlashInfer exposes native QSA kernels suitable for routing here.

    dev624 lacks ``vllm.utils.flashinfer.has_flashinfer_qsa_native`` (#75455 adds it there); this is the plugin-provided equivalent probe requiring both arch support and the public entry accepting per-token-head scale kwargs (#75455 ``_flashinfer_qsa_pth_signature`` analogue). Returns False when flashinfer is absent / not vendor-patched -> routing stays off -> zero behavior change."""
    try:
        from flashinfer import qsa_sparse_paged_attention as _fi_qsa

        from flashinfer.qsa_native import qsa_native_arch_supported  # noqa: F401
    except Exception:
        return False
    try:
        params = inspect.signature(_fi_qsa).parameters
    except (TypeError, ValueError):
        return False
    return "k_sf" in params and "v_sf" in params


@functools.cache
def has_flashinfer_qsa_native_indexer() -> bool:
    """Whether FlashInfer exposes the native indexer (MQA logits) entries.

    Stage 1b routing needs ``qsa_paged_mqa_logits`` (decode) and
    ``qsa_paged_mqa_prefill_logits`` (prefill). Returns False when absent -> the
    indexer keeps vLLM's Triton kernels -> zero behavior change."""
    try:
        from flashinfer import (
            qsa_paged_mqa_logits as _fi_decode,  # noqa: F401
        )
        from flashinfer import (
            qsa_paged_mqa_prefill_logits as _fi_prefill,  # noqa: F401
        )
    except Exception:
        return False
    try:
        from flashinfer.qsa_native import qsa_native_arch_supported  # noqa: F401
    except Exception:
        return False
    return True


def _resolved_device_index(device: torch.device) -> int | None:
    """Normalize a torch device to a concrete CUDA index (None if not cuda / unresolvable)."""
    if device.type != "cuda":
        return None
    idx = device.index
    if idx is None:
        try:
            idx = torch.cuda.current_device()
        except Exception:
            return None
    return int(idx)


@functools.cache
def _capability_for_index(device_index: int) -> tuple[int, int] | None:
    """Cached compute-capability query for one device index."""
    try:
        cap = torch.cuda.get_device_capability(device_index)
    except Exception:
        return None
    if cap is None:
        return None
    return (int(cap[0]), int(cap[1]))


def _native_attention_capability(device: torch.device) -> tuple[int, int] | None:
    """Capability gate for native attention routing: pre-SM80 only + flashinfer native present."""
    idx = _resolved_device_index(device)
    if idx is None:
        return None
    cap = _capability_for_index(idx)
    if cap is None:
        return None
    if not cap >= _NATIVE_QSA_MIN_CAPABILITY:
        return None
    if cap[0] >= _PLUGIN_MAX_MAJOR_EXCLUSIVE:  # plugin policy: SM80+ stays stock/triton
        return None
    if not has_flashinfer_qsa_native():
        return None
    return cap


def _native_attention_eligible(
    q: torch.Tensor, k_cache: torch.Tensor, output_gate: torch.Tensor, out_dtype: torch.dtype, *, group_size: int, head_dim: int
) -> bool:
    """Stage-1a eligibility: FP16 Q over FP16 KV with FP16 gate/output on pre-SM80 + native-capable hardware."""
    if head_dim != _NATIVE_QSA_BLOCK_DIM:
        return False
    if not 1 <= group_size <= _NATIVE_QSA_MAX_GROUP_SIZE:
        return False
    if _native_attention_capability(q.device) is None:
        return False
    fp16 = torch.float16
    if q.dtype != fp16 or k_cache.dtype != fp16:
        return False
    if out_dtype != fp16 or output_gate.dtype != fp16:
        return False
    return True


def expand_qsa_logical_indices(
    block_indices: torch.Tensor, query_positions: torch.Tensor, compress_ratio: int
) -> torch.Tensor:
    """Expand blocks into FlashInfer's ``[rows, selection_width + 1]`` layout; last column holds per-row valid selection counts."""
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import qsa_selection_width
    from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4 import expand_qsa_block_indices

    output_width = qsa_selection_width(block_indices.shape[1], compress_ratio)
    logical_indices = torch.empty(
        (block_indices.shape[0], output_width + 1), dtype=torch.int32, device=block_indices.device
    )
    expand_qsa_block_indices(
        block_indices, query_positions, compress_ratio, logical_indices[:, :-1], valid_counts_out=logical_indices[:, -1]
    )
    return logical_indices




def _qsa_sparse_paged_attention_native(bound_args: dict) -> torch.Tensor:
    """FlashInfer native dispatch for eligible FP16 calls (ported from vllm#75455).

    Expands block-level ``indices`` into the token-level ``logical_indices`` layout that
    ``flashinfer.qsa_native.qsa_sparse_paged_attention`` expects and calls that entry
    directly -- it runs on SM75 for float16 (bfloat16 needs SM80+, so BF16 calls are never
    routed here; see ``_native_attention_eligible``). Scale folding follows #75455:
    ``k_scale = softmax_scale * sqrt(head_dim)`` and ``v_scale = output_scale``; for FP16
    both fold to 1.0 because the kernel applies the standard 1/sqrt(head_dim) attention
    scale internally (the folding only extracts a quantization dequant scale otherwise).
    Raises on any problem; the wrapper catches it and falls back to the wrapped function."""
    from flashinfer.qsa_native import qsa_sparse_paged_attention as _fi_native

    q = bound_args["q"]
    k_cache = bound_args["k_cache"]
    v_cache = bound_args["v_cache"]
    output_gate = bound_args["output_gate"]
    head_dim = q.shape[2]
    # FP16 (Stage 1a): non-fp8 branch of the wrapped function -> softmax_scale =
    # head_dim**-0.5 and output_scale = 1.0; fold into native k/v scales per #75455.
    softmax_scale = head_dim**-0.5
    output_scale = 1.0
    k_scale = softmax_scale * math.sqrt(head_dim)
    v_scale = output_scale
    logical_indices = expand_qsa_logical_indices(
        bound_args["indices"], bound_args["positions"], bound_args["compress_ratio"]
    )
    output_gate_view = output_gate.view_as(q)
    return _fi_native(
        q,
        k_cache,
        v_cache,
        logical_indices,
        bound_args["block_table"],
        bound_args["token_to_req"],
        bound_args["use_prefill_config"],
        bound_args.get("out"),
        k_scale,
        v_scale,
        output_gate=output_gate_view,
    )


def _native_indexer_eligible(q: torch.Tensor, k_cache: torch.Tensor) -> bool:
    """Stage-1b indexer eligibility: MQA indexer with head_dim 128, a single KV head and
    at most 8 query heads, over an FP16 cache on pre-SM80 + native-capable hardware.

    Mirrors #75455 ``native_qsa_indexer_routed`` narrowed to this plugin's SM75-only policy:
    BF16 indexer caches need SM80+, so on SM75 only FP16 is eligible (BF16 falls through to
    vLLM's Triton indexer kernels)."""
    if q.ndim != 3 or k_cache.ndim != 4:
        return False
    head_dim = q.shape[2]
    if head_dim != _NATIVE_QSA_INDEXER_HEAD_DIM or k_cache.shape[3] != head_dim:
        return False
    if k_cache.shape[2] != 1 or not (1 <= q.shape[1] <= _NATIVE_QSA_INDEXER_MAX_HEADS):
        return False
    if k_cache.dtype not in _LOW_PRECISION_DTYPES or q.dtype != k_cache.dtype:
        return False
    idx = _resolved_device_index(q.device)
    if idx is None:
        return False
    cap = _capability_for_index(idx)
    if cap is None or not cap >= _NATIVE_QSA_MIN_CAPABILITY:
        return False
    if cap[0] >= _PLUGIN_MAX_MAJOR_EXCLUSIVE:  # plugin policy: SM80+ stays triton
        return False
    if not has_flashinfer_qsa_native_indexer():
        return False
    if k_cache.dtype == torch.bfloat16:  # BF16 indexer needs SM80+
        return False
    return True


def _prefill_logits_native(bound_args: dict) -> torch.Tensor:
    """Native dispatch for the prefill indexer logits (ported from vllm#75455).

    Reproduces the wrapped function's input asserts and workspace slicing, then fills the
    logits view with FlashInfer's native ``qsa_paged_mqa_prefill_logits`` instead of the
    Triton kernel. Raises on any problem; the wrapper falls back to the wrapped function."""
    from flashinfer import qsa_paged_mqa_prefill_logits

    q = bound_args["q"]
    k_cache = bound_args["k_cache"]
    page_table = bound_args["page_table"]
    query_start_loc = bound_args["query_start_loc"]
    visible_blocks = bound_args["visible_blocks"]
    logits_workspace = bound_args["logits_workspace"]
    max_query_len = bound_args["max_query_len"]
    logits_width = bound_args["logits_width"]
    query_offset = bound_args["query_offset"]
    num_queries = bound_args["num_queries"]
    # Same contract asserts as the wrapped function.
    assert query_start_loc.shape == (page_table.shape[0] + 1,)
    assert visible_blocks.shape == (q.shape[0],)
    assert 0 <= query_offset <= query_offset + num_queries <= q.shape[0]
    assert 0 < logits_width <= page_table.shape[1] * k_cache.shape[1]
    assert logits_workspace.is_contiguous()
    assert logits_workspace.numel() >= num_queries * logits_width
    logits = logits_workspace[: num_queries * logits_width].view(num_queries, logits_width)
    qsa_paged_mqa_prefill_logits(
        q,
        k_cache,
        page_table,
        query_start_loc,
        visible_blocks,
        logits,
        max_query_len,
        query_offset,
        num_queries,
    )
    return logits


def _qsa_select_paged_decode_native(bound_args: dict, mod) -> None:
    """Native dispatch for the decode indexer selection (ported from vllm#75455).

    Fills the logits buffer with FlashInfer's native ``qsa_paged_mqa_logits`` and then runs
    the module's own ``_topk`` unchanged (the native entry only replaces the logits kernel).
    Raises on any problem; the wrapper falls back to the wrapped function."""
    from flashinfer import qsa_paged_mqa_logits

    q = bound_args["q"]
    k_cache = bound_args["k_cache"]
    page_table = bound_args["page_table"]
    visible_blocks = bound_args["visible_blocks"]
    token_topk = bound_args["token_topk"]
    compress_ratio = bound_args["compress_ratio"]
    decode_query_len = bound_args["decode_query_len"]
    block_indices = bound_args["block_indices"]
    topk_backend = bound_args["topk_backend"]
    # Same contract asserts as the wrapped function.
    assert token_topk % compress_ratio == 0
    assert block_indices.shape == (q.shape[0], token_topk // compress_ratio)
    assert decode_query_len > 0 and q.shape[0] % decode_query_len == 0
    assert q.dtype == k_cache.dtype, "Q and the compressed K cache must match"
    num_requests = q.shape[0] // decode_query_len
    assert page_table.shape[0] == num_requests
    assert visible_blocks.shape == (q.shape[0],)
    columns = page_table.shape[1] * k_cache.shape[1]
    logits = torch.empty((q.shape[0], columns), dtype=torch.float32, device=q.device)
    qsa_paged_mqa_logits(q, k_cache, page_table, visible_blocks, logits, decode_query_len)
    mod._topk(
        logits,
        visible_blocks,
        token_topk,
        compress_ratio,
        block_indices,
        torch.empty((mod._TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=q.device),
        topk_backend,
        prefill=False,
    )


def _install_indexer_routes() -> list:
    """Install the Stage-1b native indexer wrappers (prefill logits + decode selection).

    Each wrapper is fail-safe and independent: a failure on one leaves the other (and the
    attention wrapper) untouched. Returns the list of installed ``(mod, attr, original)``
    patches so the caller can track them for uninstall."""
    patches: list = []
    try:
        import vllm.models.qwen4_exp.nvidia.ops.qsa_indexer as idx_mod
    except Exception as exc:
        _LOG.warning("%s indexer module import failed (%r); indexer routing skipped", _TAG, exc)
        return patches

    # --- prefill logits: swap the Triton kernel for native qsa_paged_mqa_prefill_logits ---
    try:
        original = idx_mod._prefill_logits
        _sig = inspect.signature(original)

        # bind original/_sig as default args: closures capture variables, not values,
        # so the later decode block reassigning them would corrupt this wrapper
        def _prefill_wrapper(*args, _orig=original, _sig=_sig, **kwargs):
            try:
                bound = _sig.bind(*args, **kwargs)
                bound.apply_defaults()
                d = bound.arguments
                if _native_indexer_eligible(d["q"], d["k_cache"]):
                    try:
                        return _prefill_logits_native(d)
                    except Exception:
                        _LOG.debug("%s native prefill routing failed; falling back", _TAG, exc_info=True)
                return _orig(*args, **kwargs)
            except Exception:
                _LOG.debug("%s prefill wrapper binding failed; delegating", _TAG, exc_info=True)
                return _orig(*args, **kwargs)

        idx_mod._prefill_logits = _prefill_wrapper
        patches.append((idx_mod, "_prefill_logits", original))
    except Exception as exc:
        _LOG.warning("%s prefill_logits routing install failed (%r); skipping", _TAG, exc)

    # --- decode selection: native qsa_paged_mqa_logits, then the module's own _topk ---
    try:
        original = idx_mod.qsa_select_paged_decode
        _sig = inspect.signature(original)

        def _decode_wrapper(*args, _orig=original, _sig=_sig, **kwargs):
            try:
                bound = _sig.bind(*args, **kwargs)
                bound.apply_defaults()
                d = bound.arguments
                if _native_indexer_eligible(d["q"], d["k_cache"]):
                    try:
                        return _qsa_select_paged_decode_native(d, idx_mod)
                    except Exception:
                        _LOG.debug("%s native decode routing failed; falling back", _TAG, exc_info=True)
                return _orig(*args, **kwargs)
            except Exception:
                _LOG.debug("%s decode wrapper binding failed; delegating", _TAG, exc_info=True)
                return _orig(*args, **kwargs)

        idx_mod.qsa_select_paged_decode = _decode_wrapper
        patches.append((idx_mod, "qsa_select_paged_decode", original))
    except Exception as exc:
        _LOG.warning("%s decode routing install failed (%r); skipping", _TAG, exc)

    return patches


def install_qsa_native_route() -> bool:
    """Install the native-routing wrappers (attention + indexer); never raises."""
    global _INSTALLED, _UNINSTALL
    if _INSTALLED:
        return True
    mode = _env_mode()
    if mode == "off":
        _LOG.info("%s QWEN4_QSA_NATIVE=off; native routing skipped", _TAG)
        return False
    if mode == "auto":
        # Mirror QWEN4_QSA_FP16: skip only when the least-capable visible GPU is confidently
        # SM80+; SM80+ hosts keep stock behavior without wrapper overhead (the per-call gate
        # would keep them unchanged even if installed). Probe failure -> install anyway so a
        # transient nvidia-smi issue cannot silently disable native routing on an SM75 host;
        # correctness on SM80+ is still guaranteed by the per-call capability gate."""
        try:
            from .qsa_fp16 import _probe_min_capability

            cap = _probe_min_capability()
        except Exception:
            cap = None
        if cap is not None and cap[0] >= _PLUGIN_MAX_MAJOR_EXCLUSIVE:
            _LOG.info(
                "%s auto gate: least-capable visible GPU %s is SM80+; native routing not needed",
                _TAG,
                cap,
            )
            return False

    patches: list = []

    # --- Stage 1a: attention routing on qsa_sparse_paged_attention ---
    try:
        import vllm.models.qwen4_exp.nvidia.ops.qsa as _qsa_mod

        original = _qsa_mod.qsa_sparse_paged_attention
        _sig = inspect.signature(original)

        def _wrapper(*args, **kwargs):
            try:
                bound = _sig.bind(*args, **kwargs)
                bound.apply_defaults()
                d = bound.arguments
                q = d["q"]
                k_cache = d["k_cache"]
                out = d.get("out")
                out_dtype = out.dtype if out is not None else q.dtype
                group_size = q.shape[1] // k_cache.shape[2]
                if _native_attention_eligible(
                    q, k_cache, d["output_gate"], out_dtype, group_size=group_size, head_dim=q.shape[2]
                ):
                    try:
                        return _qsa_sparse_paged_attention_native(d)
                    except Exception:
                        _LOG.debug("%s native routing failed; falling back", _TAG, exc_info=True)
                return original(*args, **kwargs)
            except Exception:
                _LOG.debug(
                    "%s wrapper binding failed; delegating to wrapped function", _TAG, exc_info=True
                )
                return original(*args, **kwargs)

        _qsa_mod.qsa_sparse_paged_attention = _wrapper
        patches.append((_qsa_mod, "qsa_sparse_paged_attention", original))
    except Exception as exc:
        _LOG.warning("%s attention routing install failed (%r); behavior unchanged", _TAG, exc)

    # --- Stage 1b: indexer routing (prefill logits + decode selection) ---
    patches.extend(_install_indexer_routes())

    if not patches:
        _LOG.warning("%s no native routing patches installed; behavior unchanged", _TAG)
        return False
    _UNINSTALL = patches
    _INSTALLED = True
    _LOG.info(
        "%s native QSA routing installed (QWEN4_QSA_NATIVE=%s, %d patch(es))", _TAG, mode, len(patches)
    )
    return True


def uninstall_qsa_native_route() -> bool:
    """Remove the native-routing wrappers; restores every previously-wrapped function."""
    global _INSTALLED, _UNINSTALL
    if not _UNINSTALL:
        return False
    for mod, attr_name, original in _UNINSTALL:
        try:
            setattr(mod, attr_name, original)
        except Exception:
            _LOG.debug(
                "%s failed to restore %s.%s", _TAG, getattr(mod, "__name__", mod), attr_name, exc_info=True
            )
    _UNINSTALL = []
    _INSTALLED = False
    _LOG.info("%s native QSA routing uninstalled", _TAG)
    return True