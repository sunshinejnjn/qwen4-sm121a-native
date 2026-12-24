# SPDX-License-Identifier: Apache-2.0
"""Tier 2 Stage 2: FP8 per-token-head (pth) KV cache for Qwen4Exp QSA on pre-SM80 GPUs.

Ports the ``fp8_per_token_head`` path from vllm#75455 into this plugin via in-memory
splicing -- no site-packages edits. It stacks on top of Tier 1 (``qsa_fp16``): the two
methods Tier 1 already exec-replaced (``Qwen4ExpQSAImpl.__init__`` and
``Qwen4ExpQSAAttention.__init__``) are re-spliced through the generated-source fallback
in ``_replace_method``; the remaining methods (``do_kv_cache_update``, ``attend_paged``,
``get_kv_cache_config``) are untouched by Tier 1 and spliced from their pristine source.

What it adds (every branch gated at runtime; SM80+ never reaches here because Tier 1's
auto-gate skips injection on SM80+ and this module requires Tier 1 to be installed):

- ``backend.supported_kv_cache_dtypes`` gains ``"fp8_per_token_head"``.
- ``backend.supports_per_head_quant_scales()`` -> True; ``backend.customize_spec()`` fills
  ``state_content_bytes`` for pth specs (the core calls it at worker/utils.py).
- ``Impl.__init__``: accepts pth in the cache whitelist; sets ``is_pth``; ``cache_head_size``
  = ``head_size + 16``; head_dim==256 and no-HiSparse checks.
- ``Attention.__init__``: cache whitelist + storage check accept pth; the SM89+ gate is
  exempted for pth (FlashInfer's native writer/reader run on SM75); pth requires FlashInfer
  native QSA.
- ``do_kv_cache_update``: pth branch writes via FlashInfer's per-token-head quantize+append.
- ``attend_paged``: pth branch reads via FlashInfer native QSA with ``k_sf``/``v_sf``.
- ``get_kv_cache_config``: ``state_content_bytes`` set for pth.
- ``ops.qsa`` gains ``fp8_per_token_head_cache_views`` (pure layout helper).

Env gate: ``QWEN4_QSA_PTH`` (default ``auto``): ``auto`` installs only when Tier 1 is
installed, the least-capable visible GPU is < SM80, and FlashInfer exposes both the pth
writer and the native ``k_sf``/``v_sf`` attention entry; ``on``/``off`` force/skip like the
other gates. SM80+ stays stock by construction (Tier 1 gate), so forcing ``on`` cannot change
SM80+ behavior unless Tier 1 also injected there.
"""
from __future__ import annotations

import logging
import os

_LOG = logging.getLogger(__name__)
_TAG = "[qwen4-sm75-dflashvocatrimj-plugin:qsa-pth]"

_INSTALLED = False

# Pure layout helper injected into vllm...nvidia.ops.qsa (verbatim from vllm#75455).
# References ``torch``, which ops/qsa.py already imports at module scope.
_FP8_PTH_CACHE_VIEWS_SRC = '''
def fp8_per_token_head_cache_views(
    kv_cache: torch.Tensor,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split a logical `[B, H, N, 2 * (D + 16)]` inline FP8 cache into NHD views.

    Each slot is `[e4m3 data (D bytes) | float32 scale (4 bytes) | 12 B pad]`.
    Returns `(key_slot, value_slot, k_sf, v_sf)`: uint8 NHD slots
    `[B, N, H, D + 16]` and float32 scale views `[B, N, H]`.
    """
    slot_bytes = head_dim + 16
    if (
        kv_cache.ndim != 4
        or kv_cache.dtype != torch.uint8
        or head_dim <= 0
        or head_dim % 16
        or kv_cache.shape[-1] != 2 * slot_bytes
    ):
        raise ValueError("QSA per-token-head FP8 cache has an invalid layout")
    key_slot, value_slot = kv_cache.transpose(1, 2).split(slot_bytes, dim=-1)
    k_sf = key_slot[..., head_dim : head_dim + 4].view(torch.float32).squeeze(-1)
    v_sf = value_slot[..., head_dim : head_dim + 4].view(torch.float32).squeeze(-1)
    return key_slot, value_slot, k_sf, v_sf
'''


def _env_mode() -> str:
    val = os.environ.get("QWEN4_QSA_PTH", "auto").strip().lower()
    if val in ("1", "on", "true", "yes"):
        return "on"
    if val in ("0", "off", "false", "no"):
        return "off"
    if val not in ("", "auto"):
        _LOG.warning("%s unrecognized QWEN4_QSA_PTH=%r; treating as 'auto'", _TAG, val)
    return "auto"


def _derive(anchor: str, old_sub: str, new_sub: str, label: str) -> str:
    """Replace ``old_sub`` in ``anchor`` exactly once; fail loudly otherwise.

    Used to build Stage-2 replacements from Tier-1's imported anchor constants so the
    replacements inherit Tier-1's current text (drift-proof) while each modification is
    still asserted to hit exactly one site."""
    n = anchor.count(old_sub)
    if n != 1:
        raise RuntimeError(
            f"{_TAG} {label}: derive target found {n} occurrences (expected 1): "
            f"{old_sub!r}"
        )
    return anchor.replace(old_sub, new_sub, 1)


# --- pth reader orchestration (called from the spliced attend_paged branch) --------


def _pth_flashinfer_ok() -> bool:
    """Whether FlashInfer exposes BOTH the per-token-head KV writer and a native
    QSA attention entry accepting ``k_sf``/``v_sf``. Both are required: the writer
    fills the pth cache, the native reader attends it. Returns False when flashinfer
    is absent / not vendor-patched, so pth stays off and the fp16 path is untouched."""
    try:
        import inspect

        import flashinfer  # noqa: F401
        from flashinfer import (  # noqa: F401
            fp8_token_head_quantize_append_paged_kv_cache_with_slot_mapping,
        )
        from flashinfer.qsa_native import qsa_sparse_paged_attention as _native

        params = inspect.signature(_native).parameters
        return "k_sf" in params and "v_sf" in params
    except Exception:
        return False


def pth_attend(
    impl,
    layer: torch.nn.Module,
    rows,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    compress_ratio: int,
    use_prefill_config: bool,
) -> None:
    """Attend ``rows`` over a per-token-head FP8 KV cache via FlashInfer native QSA.

    Called from the spliced ``attend_paged`` pth branch. Splits the logical
    ``[B, H, N, 2*(D+16)]`` uint8 cache into e4m3 data views + float32 per-token-head
    scales, expands the block-level ``rows.block_indices`` into the native
    ``logical_indices`` layout, and runs the native kernel once for the whole batch.
    ``use_prefill_config`` is forwarded for signature parity only -- the native entry
    documents it as "does not change the result", so decode and prefill rows share one
    call. ``k_scale``/``v_scale`` fold to 1.0 (the per-token-head scales carry the
    quantization); the kernel applies the standard 1/sqrt(head_dim) internally.
    """
    import torch

    from flashinfer.qsa_native import qsa_sparse_paged_attention as _fi_native
    from vllm.models.qwen4_exp.nvidia.ops.qsa import (
        fp8_per_token_head_cache_views,
    )

    from .qsa_native_route import expand_qsa_logical_indices

    head_size = impl.head_size
    key_slot, value_slot, k_sf, v_sf = fp8_per_token_head_cache_views(
        kv_cache, head_size
    )
    key_cache = key_slot[..., :head_size].view(torch.float8_e4m3fn)
    value_cache = value_slot[..., :head_size].view(torch.float8_e4m3fn)
    query = rows.query
    if query.dtype != layer.q_dtype or query.dtype not in (
        torch.float16,
        torch.bfloat16,
    ):
        raise NotImplementedError(
            "Qwen4Exp QSA FP8 per-token-head requires FP16/BF16 Q"
        )
    logical_indices = expand_qsa_logical_indices(
        rows.block_indices, rows.positions, compress_ratio
    )
    _fi_native(
        query,
        key_cache,
        value_cache,
        logical_indices,
        block_table,
        rows.token_to_req,
        use_prefill_config,
        rows.output,
        1.0,
        1.0,
        output_gate=rows.output_gate.view_as(query),
        k_sf=k_sf,
        v_sf=v_sf,
    )


# --- backend hooks (ported from vllm#75455 Qwen4ExpQSABackend) ----------------


def _backend_supports_per_head_quant_scales(cls) -> bool:
    """The QSA backend serves per-token-head scale caches (pth); the core uses
    this to validate ``--kv-cache-dtype fp8_per_token_head`` specs."""
    return True


def _backend_customize_spec(cls, spec):
    """Fill ``state_content_bytes`` for FP8 per-token-head specs that left it unset.

    Each token slot carries K and V of ``head_size`` e4m3 bytes plus a float32
    scale each (16 bytes of padding included in the +16), i.e. ``2*(head_size+16)``
    bytes of cache content per token. Mirrors vllm#75455's ``customize_spec``."""
    from dataclasses import replace

    from vllm.v1.kv_cache_interface import KVQuantMode

    if (
        spec.kv_quant_mode == KVQuantMode.FP8_PER_TOKEN_HEAD
        and spec.state_content_bytes is None
    ):
        return replace(spec, state_content_bytes=2 * (spec.head_size + 16))
    return spec


# --------------------------------------------------------------------------
# Installer
# --------------------------------------------------------------------------


def install_qsa_fp8_pth() -> bool:
    """Inject FP8 per-token-head (pth) KV cache support per the gating rules.

    Stacks on Tier 1 (``qsa_fp16``): returns False (no injection) when Tier 1 is
    not installed, because Stage 2 re-splices Tier 1's exec'd ``Impl.__init__`` /
    ``Attention.__init__`` through the generated-source fallback. Returns True when
    the end state is healthy (injected, natively supported, or not needed).
    """
    global _INSTALLED
    if _INSTALLED:
        return True

    mode = _env_mode()
    if mode == "off":
        _LOG.info("%s QSA FP8-pth injection disabled via QWEN4_QSA_PTH=off", _TAG)
        return True

    # Stage 2 stacks on Tier 1: its Impl.__init__ / Attention.__init__ anchors are
    # Tier 1's generated source. Without Tier 1 those methods are stock and the
    # anchors would not match, so require it.
    try:
        from . import qsa_fp16

        if not qsa_fp16._INSTALLED:
            _LOG.info(
                "%s Tier 1 (QSA FP16) is not installed; FP8-pth needs it as a base "
                "(SM80+ keeps stock behavior); skipping",
                _TAG,
            )
            return False
    except Exception as exc:
        _LOG.warning("%s cannot import qsa_fp16 (%s); skipping FP8-pth", _TAG, exc)
        return False

    # Capability gate (auto): pth is only meaningful where Tier 1 injected, i.e.
    # pre-SM80. SM80+ keeps stock behavior by construction.
    if mode == "auto":
        try:
            cap = qsa_fp16._probe_min_capability()
        except Exception:
            cap = None
        if cap is None:
            _LOG.warning(
                "%s GPU capability probe failed; skipping FP8-pth. Force with "
                "QWEN4_QSA_PTH=on if this host really needs it.",
                _TAG,
            )
            return False
        if cap >= (8, 0):
            _LOG.info(
                "%s least-capable visible GPU reports compute capability %s.%s; "
                "FP8-pth not needed (SM80+ uses the stock/FP16 path)",
                _TAG,
                cap[0],
                cap[1],
            )
            return True

    # FlashInfer must expose both the pth writer and the native k_sf/v_sf reader.
    if not _pth_flashinfer_ok():
        _LOG.warning(
            "%s FlashInfer FP8-pth writer / native k_sf/v_sf unavailable; skipping "
            "FP8-pth (fp16 path unaffected)",
            _TAG,
        )
        return False

    try:
        # Import order matters: nvidia/qsa.py and nvidia/model.py have a circular
        # import that only resolves when `model` is imported first.
        from vllm.models.qwen4_exp.nvidia import model as _qwen4_model_mod  # noqa: F401
        from vllm.models.qwen4_exp.nvidia import qsa as qsa_mod
        from vllm.models.qwen4_exp.nvidia.ops import qsa as ops_qsa_mod
        from vllm.model_executor.warmup import qwen4_exp_qsa_warmup as warmup_mod
        from .qsa_fp16 import (
            _replace_class_attr,
            _replace_method,
            _replace_module_function,
        )
    except Exception as exc:
        _LOG.warning(
            "%s could not import QSA modules (%s); skipping FP8-pth", _TAG, exc
        )
        return False

    # Native support probe: a newer vLLM may already accept pth; then its own code
    # owns it and our anchors would be stale anyway.
    backend = qsa_mod.Qwen4ExpQSABackend
    if "fp8_per_token_head" in backend.supported_kv_cache_dtypes:
        _LOG.info(
            "%s installed vLLM already supports FP8 per-token-head natively; "
            "skipping injection",
            _TAG,
        )
        return True

    rollbacks: list = []

    def _run(fn, *args, **kwargs):
        rollbacks.append(fn(*args, **kwargs))

    try:
        # --- ops/qsa.py: cache-views helper (pure layout function) ---
        if not hasattr(ops_qsa_mod, "fp8_per_token_head_cache_views"):
            exec(_FP8_PTH_CACHE_VIEWS_SRC, ops_qsa_mod.__dict__)

            def _undo_views():
                delattr(ops_qsa_mod, "fp8_per_token_head_cache_views")

            rollbacks.append(_undo_views)

        # --- qsa.py module dict: pth reader helper (referenced by attend_paged) ---
        setattr(qsa_mod, "_qdf_pth_attend", pth_attend)

        def _undo_pth_attend():
            delattr(qsa_mod, "_qdf_pth_attend")

        rollbacks.append(_undo_pth_attend)

        # --- backend class attributes ---
        _run(
            _replace_class_attr,
            backend,
            "supported_kv_cache_dtypes",
            [
                "auto",
                "float16",
                "bfloat16",
                "fp8",
                "fp8_e4m3",
                "fp8_per_token_head",
                "nvfp4",
            ],
            "backend supported_kv_cache_dtypes +pth",
        )
        _run(
            _replace_class_attr,
            backend,
            "supports_per_head_quant_scales",
            classmethod(_backend_supports_per_head_quant_scales),
            "backend supports_per_head_quant_scales",
        )
        _run(
            _replace_class_attr,
            backend,
            "customize_spec",
            classmethod(_backend_customize_spec),
            "backend customize_spec",
        )

        # --- Impl.__init__ (stacks on Tier 1's exec'd source) ---
        impl_whitelist_new = _derive(
            qsa_fp16._IMPL_WHITELIST_NEW,
            '        "fp8_e4m3",\n        "nvfp4",',
            '        "fp8_e4m3",\n        "fp8_per_token_head",\n        "nvfp4",',
            "Impl whitelist +pth",
        )
        impl_whitelist_new = _derive(
            impl_whitelist_new,
            "FP8-e4m3 or NVFP4 main KV cache",
            "FP8-e4m3, FP8 per-token-head or NVFP4 main KV cache",
            "Impl whitelist message",
        )
        _run(
            _replace_method,
            qsa_mod.Qwen4ExpQSAImpl,
            "__init__",
            [
                (qsa_fp16._IMPL_WHITELIST_NEW, impl_whitelist_new),
                (
                    '    self.is_nvfp4 = kv_cache_dtype == "nvfp4"\n',
                    '    self.is_nvfp4 = kv_cache_dtype == "nvfp4"\n'
                    '    self.is_pth = kv_cache_dtype == "fp8_per_token_head"\n'
                    "    if self.is_pth:\n"
                    "        if head_size != 256:\n"
                    "            raise NotImplementedError(\n"
                    '                "QSA FP8 per-token-head requires head_dim=256"\n'
                    "            )\n"
                    "        if index_group is not None:\n"
                    "            raise NotImplementedError(\n"
                    '                "QSA FP8 per-token-head does not support HiSparse"\n'
                    "            )\n",
                ),
                (
                    "    self.cache_head_size = (\n"
                    "        nvfp4_kv_cache_full_dim(head_size) if self.is_nvfp4 else head_size\n"
                    "    )\n",
                    "    self.cache_head_size = (\n"
                    "        nvfp4_kv_cache_full_dim(head_size)\n"
                    "        if self.is_nvfp4\n"
                    "        else head_size + 16\n"
                    "        if self.is_pth\n"
                    "        else head_size\n"
                    "    )\n",
                ),
            ],
            "Impl.__init__ pth",
        )

        # --- Attention.__init__ (stacks on Tier 1's exec'd source) ---
        attn_whitelist_new = _derive(
            qsa_fp16._ATTN_CACHE_WHITELIST_NEW,
            '        "fp8_e4m3",\n        "nvfp4",',
            '        "fp8_e4m3",\n        "fp8_per_token_head",\n        "nvfp4",',
            "Attn whitelist +pth",
        )
        attn_whitelist_new = _derive(
            attn_whitelist_new,
            "FP8-e4m3 or NVFP4 main KV cache",
            "FP8-e4m3, FP8 per-token-head or NVFP4 main KV cache",
            "Attn whitelist message",
        )
        storage_new = _derive(
            qsa_fp16._STORAGE_CHECK_NEW,
            'and self.kv_cache_dtype not in ("fp8", "fp8_e4m3", "nvfp4")',
            'and self.kv_cache_dtype not in ('
            '"fp8", "fp8_e4m3", "fp8_per_token_head", "nvfp4")',
            "storage uint8 tuple +pth",
        )
        storage_new = _derive(
            storage_new,
            "    if self.kv_cache_torch_dtype == torch.uint8 and not (\n"
            "        current_platform.supports_fp8()\n"
            "    ):",
            "    if (\n"
            "        self.kv_cache_torch_dtype == torch.uint8\n"
            '        and self.kv_cache_dtype != "fp8_per_token_head"\n'
            "        and not (current_platform.supports_fp8())\n"
            "    ):",
            "storage SM89 gate pth exempt",
        )
        native_gate = (
            "\n"
            "    # [qwen4-sm75-dflashvocatrimj-plugin] FP8 per-token-head is served only by the\n"
            "    # FlashInfer native QSA path; fail fast at construction if absent.\n"
            '    if self.kv_cache_dtype == "fp8_per_token_head":\n'
            "        try:\n"
            "            import inspect as _qdf_inspect\n"
            "\n"
            "            import flashinfer  # noqa: F401\n"
            "            from flashinfer import (  # noqa: F401\n"
            "                fp8_token_head_quantize_append_paged_kv_cache_with_slot_mapping,\n"
            "            )\n"
            "            from flashinfer.qsa_native import (\n"
            "                qsa_sparse_paged_attention as _qdf_native,\n"
            "            )\n"
            "            _qdf_params = _qdf_inspect.signature(_qdf_native).parameters\n"
            '            assert "k_sf" in _qdf_params and "v_sf" in _qdf_params\n'
            "        except Exception as _qdf_exc:\n"
            "            raise NotImplementedError(\n"
            '                "Qwen4Exp QSA FP8 per-token-head requires FlashInfer "\n'
            '                f"native QSA (writer + k_sf/v_sf): {_qdf_exc!r}"\n'
            "            ) from _qdf_exc\n"
        )
        _run(
            _replace_method,
            qsa_mod.Qwen4ExpQSAAttention,
            "__init__",
            [
                (qsa_fp16._ATTN_CACHE_WHITELIST_NEW, attn_whitelist_new),
                (qsa_fp16._STORAGE_CHECK_NEW, storage_new),
                (qsa_fp16._Q_DTYPE_NEW, qsa_fp16._Q_DTYPE_NEW + native_gate),
                (
                    "        and self.indexer.use_fused_pre_indexer\n"
                    "        and (\n"
                    '            self.kv_cache_dtype not in ("fp8", "fp8_e4m3")',
                    "        and self.indexer.use_fused_pre_indexer\n"
                    "        and not self.impl.is_pth\n"
                    "        and (\n"
                    '            self.kv_cache_dtype not in ("fp8", "fp8_e4m3")',
                ),
            ],
            "Attention.__init__ pth",
        )

        # --- Impl.do_kv_cache_update: pth writer branch ---
        _run(
            _replace_method,
            qsa_mod.Qwen4ExpQSAImpl,
            "do_kv_cache_update",
            [
                (
                    '    """Scatter K/V using the same layout and scales as the fused writer."""\n'
                    "    cache_head_size = self.cache_head_size\n",
                    '    """Scatter K/V using the same layout and scales as the fused writer."""\n'
                    "    if self.is_pth:\n"
                    "        from flashinfer import (\n"
                    "            fp8_token_head_quantize_append_paged_kv_cache_with_slot_mapping,\n"
                    "        )\n"
                    "\n"
                    "        from .ops.qsa import fp8_per_token_head_cache_views\n"
                    "\n"
                    "        key_slot, value_slot, k_sf, v_sf = fp8_per_token_head_cache_views(\n"
                    "            kv_cache, self.head_size\n"
                    "        )\n"
                    "        fp8_token_head_quantize_append_paged_kv_cache_with_slot_mapping(\n"
                    "            key,\n"
                    "            value,\n"
                    "            slot_mapping,\n"
                    "            (key_slot, value_slot),\n"
                    "            (k_sf, v_sf),\n"
                    '            kv_layout="NHD",\n'
                    '            kv_data_type="e4m3",\n'
                    "        )\n"
                    "        return\n"
                    "    cache_head_size = self.cache_head_size\n",
                ),
            ],
            "do_kv_cache_update pth writer",
        )

        # --- Impl.attend_paged: pth reader branch ---
        _run(
            _replace_method,
            qsa_mod.Qwen4ExpQSAImpl,
            "attend_paged",
            [
                (
                    "    compress_ratio = layer.indexer.compress_ratio\n"
                    "    if self.is_nvfp4:\n",
                    "    compress_ratio = layer.indexer.compress_ratio\n"
                    "    if self.is_pth:\n"
                    "        _qdf_pth_attend(\n"
                    "            self,\n"
                    "            layer,\n"
                    "            rows,\n"
                    "            kv_cache,\n"
                    "            block_table,\n"
                    "            compress_ratio,\n"
                    "            use_prefill_config,\n"
                    "        )\n"
                    "        return\n"
                    "    if self.is_nvfp4:\n",
                ),
            ],
            "attend_paged pth reader",
        )

        # --- Attention.get_kv_cache_config: state_content_bytes for pth ---
        _run(
            _replace_method,
            qsa_mod.Qwen4ExpQSAAttention,
            "get_kv_cache_config",
            [
                (
                    "2 * self.impl.cache_head_size if self.impl.is_nvfp4 else None",
                    "2 * self.impl.cache_head_size"
                    " if self.impl.is_nvfp4 or self.impl.is_pth else None",
                ),
            ],
            "get_kv_cache_config pth state_content_bytes",
        )

        # --- caller warmup: skip the Triton sparse-attention warmup for pth ---
        # The pth slot layout carries inline per-token-head FP32 scales, so the
        # cache head size is not a power of two and the Triton kernel cannot
        # compile against it (tl.arange). pth attention is native-only; the
        # native kernels JIT on first use (nvcc must be on PATH).
        _run(
            _replace_module_function,
            warmup_mod,
            "qwen4_exp_qsa_triton_warmup",
            [
                (
                    "    owner = owners.get(False)\n"
                    "    if owner is None:\n"
                    "        return",
                    "    owner = owners.get(False)\n"
                    "    if owner is None:\n"
                    "        return\n"
                    "    if owner.impl.is_pth:\n"
                    "        # [qwen4-sm75-dflashvocatrimj-plugin] FP8 per-token-head main attention is\n"
                    "        # served by FlashInfer native kernels; the Triton sparse-attention\n"
                    "        # warmup cannot compile against the pth slot layout (inline\n"
                    "        # per-token-head scales make the cache head size a non-power-of-\n"
                    "        # two). Skip it; native kernels JIT on first use.\n"
                    "        logger.info(\n"
                    "            \"Skipped Qwen4Exp QSA Triton sparse-attention warmup: \"\n"
                    "            \"owner uses FP8 per-token-head (native path).\"\n"
                    "        )\n"
                    "        return",
                ),
            ],
            "qwen4_exp_qsa_triton_warmup pth skip",
        )

    except Exception as exc:
        for undo in reversed(rollbacks):
            try:
                undo()
            except Exception:  # best-effort; a stale attribute beats a crash
                _LOG.exception("%s rollback step failed", _TAG)
        _LOG.warning(
            "%s FP8-pth injection failed and was rolled back (%s); running the "
            "Tier-1 FP16 path. The installed vLLM likely differs from the version this plugin was written against.",
            _TAG,
            exc,
        )
        return False

    _INSTALLED = True
    _LOG.info("%s FP8-pth injection installed (QWEN4_QSA_PTH=%s)", _TAG, mode)
    return True
