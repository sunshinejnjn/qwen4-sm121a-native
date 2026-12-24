# SPDX-License-Identifier: Apache-2.0
"""FP16 QSA support injection for pre-SM80 GPUs (e.g. Turing sm_75 / 2080 Ti).

Upstream vLLM's Qwen4Exp QSA path hard-requires BF16 model weights, so on
Turing-class GPUs (no BF16) the model cannot run at all: dtype auto-fallback
picks FP16, then QSA raises ``"Qwen4Exp QSA currently requires BF16"``.

This module injects FP16 support into the *installed* vLLM in memory (same
mechanism as ``target.py``: anchor splices + compile checks + exec, nothing
under ``site-packages`` is modified). It mirrors the Tier-1 subset of upstream
PR vllm-project/vllm#75455 (FP16/BF16 support verified by its author on
2x2080Ti), minus the per-token-head / FlashInfer-native / NVFP4-KV regions
that need the ``qsa_prepare`` generalization (deferred to a later tier).

What is injected (all-or-nothing, rolled back on any failure):

* ``qsa.py``: ``Qwen4ExpQSABackend.supported_dtypes`` gains ``float16`` and
  ``supported_kv_cache_dtypes`` gains ``"float16"``; the BF16 gates in
  ``Qwen4ExpQSAAttention.__init__`` / ``QSAIndexer.__init__`` accept FP16;
  cache-dtype whitelists accept ``"float16"``; two fail-closed raises report
  (a) FP8/NVFP4 cache on pre-SM89 hardware and (b) non-FP8 cache dtype not
  matching the model dtype; ``q_dtype`` becomes ``e4m3`` only when the cache
  is FP8 *and* the hardware supports FP8, else the model activation dtype;
  ``_attend_split_k`` accepts FP16 Q/cache.
* ``qsa_indexer.py``: indexer ``bf16`` mode and the raw key cache follow the
  model activation dtype instead of hard-coded BF16.
* ``model.py`` / ``mtp.py``: hyper-connection ``params_dtype`` follows the
  (draft) model config dtype instead of hard-coded BF16.
* ``ops/qsa.py``: ``is_fp8`` excludes FP16 caches; the byte-cache dequant
  folding moves after the dispatch point and distinguishes FP8-bytes Q from
  FP16/BF16 Q; the output buffer follows the gate dtype with a consistency
  assert set; ``_select_config`` clamps ``BLOCK_N`` to 32 on devices whose
  opt-in shared memory is below 96 KB (Turing); ``warmup_*`` gains an
  ``out_dtype`` parameter and warms the activation dtype. A new module-level
  ``has_small_shared_memory()`` helper is added.
* ``ops/qsa_indexer.py``: ``_prefill_logits`` shrinks ``TILE_R``/``BLOCK_N``
  from 32/64 to 16/32 on devices whose opt-in shared memory is below 96 KB
  (Turing): there the stock tiles need 96 KB of shared memory and the kernel
  fails to launch with ``triton.runtime.errors.OutOfResources``. Every SM80+
  device reports at least 96 KB opt-in shared memory, so its tile selection
  is unchanged.
* ``model_executor/warmup/qwen4_exp_qsa_warmup.py``: passes ``out_dtype`` (the
  model dtype) to the two sparse-attention warmup call sites.

Activation / gating (env ``QWEN4_QSA_FP16``, default ``auto``):

* ``auto`` - inject only when the least-capable visible GPU reports compute
  capability < 8.0 (probed via ``nvidia-smi``, no CUDA context created;
  honors ``CUDA_VISIBLE_DEVICES``). SM80+ therefore keeps stock vLLM behavior
  by construction: zero difference on newer hardware. Probe failure or an
  unmappable ``CUDA_VISIBLE_DEVICES`` entry warns and skips injection.
* ``1``/``on``/``true``/``yes`` - force injection (opt-in testing on SM80+).
* ``0``/``off``/``false``/``no`` - skip (stock vLLM).

If the installed vLLM already supports FP16 QSA natively (content probe on
``Qwen4ExpQSABackend.supported_dtypes``), injection is skipped. Every splice
verifies its anchor appears exactly once in the target function's source and
that the result compiles; any mismatch rolls back all changes and warns, so a
vLLM update can never crash plugin loading or the engine mid-decode.

Not injected yet (later tiers): ``qsa_prepare`` activation-dtype
generalization (enables FP8 cache below SM89), FlashInfer ``qsa_native``
routing (flashinfer PR #11017), and the Triton kernel's mixed-dtype dequant
line (``@triton.jit`` functions cannot be re-spliced via in-memory exec; they
need an on-disk source file).
"""
from __future__ import annotations

import ast
import inspect
import logging
import os
import subprocess
import textwrap

_log = logging.getLogger(__name__)
_TAG = "[qwen4-sm75-dflashvocatrimj-plugin]"

_INSTALLED = False

# --------------------------------------------------------------------------
# Gate helpers
# --------------------------------------------------------------------------


def _env_mode() -> str:
    val = os.environ.get("QWEN4_QSA_FP16", "auto").strip().lower()
    if val in ("1", "on", "true", "yes"):
        return "on"
    if val in ("0", "off", "false", "no"):
        return "off"
    if val not in ("", "auto"):
        _log.warning("%s unrecognized QWEN4_QSA_FP16=%r; treating as 'auto'", _TAG, val)
    return "auto"


def _parse_compute_cap(text: str) -> tuple[int, int] | None:
    major, _, minor = text.strip().partition(".")
    try:
        return int(major), int(minor or "0")
    except ValueError:
        return None


def _probe_min_capability() -> tuple[int, int] | None:
    """Compute capability of the least-capable visible GPU, or None.

    Uses ``nvidia-smi`` so no CUDA context is created in the API-server /
    engine-core process. Honors ``CUDA_VISIBLE_DEVICES``; an entry that is not
    a numeric index (e.g. a GPU UUID) makes the probe inconclusive (None).
    """
    env = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if env.strip():
        indices: list[int] = []
        for part in env.split(","):
            part = part.strip()
            if not part.isdigit():
                return None
            indices.append(int(part))
        if not indices:
            return None
    else:
        indices = [0]
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,compute_cap", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=20,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    caps: dict[int, tuple[int, int]] = {}
    for line in proc.stdout.splitlines():
        fields = [f.strip() for f in line.split(",")]
        if len(fields) != 2:
            continue
        try:
            idx = int(fields[0])
        except ValueError:
            continue
        cap = _parse_compute_cap(fields[1])
        if cap is not None:
            caps[idx] = cap
    result: tuple[int, int] | None = None
    for idx in indices:
        cap = caps.get(idx)
        if cap is None:
            return None  # a visible GPU is missing from the probe output
        result = cap if result is None else min(result, cap)
    return result


# --------------------------------------------------------------------------
# Splice machinery (same contract as target.py, plus rollback bookkeeping)
# --------------------------------------------------------------------------


def _splice_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"{_TAG} anchor check failed for {label}: "
            f"expected 1 occurrence, found {count}. The installed vLLM "
            "differs from the version this plugin was written against; "
            "update the plugin anchors."
        )
    return source.replace(old, new, 1)


def _compile_check(source: str, label: str) -> None:
    try:
        compile(source, f"<qwen4-sm75-dflashvocatrimj-plugin:qsa_fp16:{label}>", "exec")
    except SyntaxError as exc:
        raise RuntimeError(
            f"{_TAG} generated {label} does not compile: {exc}"
        ) from exc


def _require_arg(src: str, name: str, label: str) -> None:
    """AST-check that the spliced function takes ``name`` as an argument."""
    tree = ast.parse(src)
    func = tree.body[0] if len(tree.body) == 1 else None
    if not isinstance(func, ast.FunctionDef):
        raise RuntimeError(f"{_TAG} {label}: expected a single function definition")
    args = {a.arg for a in list(func.args.args) + list(func.args.kwonlyargs)}
    if name not in args:
        raise RuntimeError(
            f"{_TAG} {label}: required scope variable {name!r} is not an "
            "argument of the target function"
        )


# Namespace key under which _replace_method binds the real owner class object so
# rewritten zero-arg super() calls resolve to it at call time.
_SUPER_OWNER_VAR = "_qdf_plugin_super_owner"


def _rewrite_bare_super(src: str, label: str) -> str:
    """Rewrite bare ``super()`` calls to ``super(<owner>, <first_arg>)``.

    Why: exec'd method source loses the ``__class__`` closure cell that the
    compiler injects into methods defined inside a class body; zero-arg
    ``super()`` reads that cell at call time and otherwise raises
    ``RuntimeError: super(): __class__ cell not found`` (traceback shows
    ``File "<string>"``). Rewriting to the explicit two-arg form bound to the
    real owner class object yields identical MRO resolution (the method is
    required to live in ``cls.__dict__``, so ``__class__`` == ``cls``).

    Returns ``src`` unchanged when no bare ``super()`` is present (common).
    Fails closed (raises -> caller rolls back) when a bare ``super()`` cannot
    be rewritten safely: source is not exactly one function def, the method
    has no positional arg to use as self/cls, or an offset-span check does not
    match ``super()`` exactly (guards against col_offset ambiguity on non-ASCII
    source). Only real ``super()`` Call-node spans are replaced -- never text
    inside strings/comments/docstrings.
    """
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        raise RuntimeError(
            f"{_TAG} {label}: cannot analyze source for super() rewrite: {exc}"
        ) from exc

    def _is_bare_super(node):
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "super"
            and not node.args
            and not node.keywords
        )

    sup_nodes = [n for n in ast.walk(tree) if _is_bare_super(n)]
    if not sup_nodes:
        return src

    funcs = [
        n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    if len(funcs) != 1:
        raise RuntimeError(
            f"{_TAG} {label}: bare super() present but expected exactly one "
            f"function def for owner binding; got {len(funcs)}"
        )
    pos = list(funcs[0].args.posonlyargs) + list(funcs[0].args.args)
    if not pos:
        raise RuntimeError(
            f"{_TAG} {label}: bare super() present but method has no positional "
            "arg to bind as self/cls"
        )
    first_arg = pos[0].arg
    if first_arg not in ("self", "cls"):
        raise RuntimeError(
            f"{_TAG} {label}: bare super() rewrite requires first arg "
            f"self/cls; got {first_arg!r} (unexpected method shape -- e.g. "
            "a staticmethod); failing closed instead of injecting wrong code"
        )

    # Offsets computed in UTF-8 bytes; every span verified to equal b"super()"
    # so any col_offset ambiguity fails closed rather than corrupting source.
    data = src.encode("utf-8")
    line_starts = [0]
    for line in data.split(b"\n"):
        line_starts.append(line_starts[-1] + len(line) + 1)
    repl = f"super({_SUPER_OWNER_VAR}, {first_arg})".encode("utf-8")
    spans = []
    for n in sup_nodes:
        start = line_starts[n.lineno - 1] + n.col_offset
        end = line_starts[n.end_lineno - 1] + n.end_col_offset
        if data[start:end] != b"super()":
            raise RuntimeError(
                f"{_TAG} {label}: super() span verification failed at line "
                f"{n.lineno}"
            )
        spans.append((start, end))
    out = data
    for start, end in sorted(spans, reverse=True):
        out = out[:start] + repl + out[end:]
    return out.decode("utf-8")


def _replace_method(cls, method_name: str, transforms, label: str, scope_check=None):
    """Splice ``transforms`` into a method's source; replace it on the class.

    Returns an undo callable. Fails loudly (anchor count / compile / scope) so
    the caller can roll back.
    """
    if method_name not in cls.__dict__:
        raise RuntimeError(
            f"{_TAG} {label}: {cls.__name__}.{method_name} is not defined on "
            f"{cls.__name__} itself"
        )
    old_fn = cls.__dict__[method_name]
    try:
        src = textwrap.dedent(inspect.getsource(old_fn))
    except (OSError, TypeError):
        # exec'd function (e.g. the output of a previous plugin tier): there is
        # no on-disk source for inspect.getsource to read. Fall back to the
        # generated source that _replace_method stashed on the function object
        # so a later tier can splice on top of an earlier tier's result.
        gen = getattr(old_fn, "__qwen4_sm75_dflashvocatrimj_plugin_source__", None)
        if gen is None:
            raise RuntimeError(
                f"{_TAG} {label}: {cls.__name__}.{method_name} has no "
                "inspectable source and no stashed generated source; cannot "
                "splice on top of a previously exec'd method"
            ) from None
        src = gen
    for old, new in transforms:
        src = _splice_once(src, old, new, label)
    if scope_check is not None:
        scope_check(src, label)
    src = _rewrite_bare_super(src, label)
    _compile_check(src, label)
    namespace = dict(old_fn.__globals__)
    namespace[_SUPER_OWNER_VAR] = cls
    exec(src, namespace)
    new_fn = namespace[method_name]
    # Keep the generated source on the function object: exec'd functions have
    # no on-disk source for inspect.getsource, and this also lets anyone dump
    # what was injected when debugging.
    new_fn.__qwen4_sm75_dflashvocatrimj_plugin_source__ = src
    setattr(cls, method_name, new_fn)

    def undo():
        setattr(cls, method_name, old_fn)

    return undo


def _replace_module_function(module, func_name: str, transforms, label: str):
    """Splice ``transforms`` into a module-level function's source and re-exec
    it into the module dict (late-bound cross-references keep resolving).

    Returns an undo callable. Triton-decorated kernels are *not* spliced this
    way (the decorator needs an on-disk source file); only plain functions are
    targeted here.
    """
    if not hasattr(module, func_name):
        raise RuntimeError(f"{_TAG} {label}: {module.__name__}.{func_name} not found")
    old_fn = getattr(module, func_name)
    try:
        src = textwrap.dedent(inspect.getsource(old_fn))
    except (OSError, TypeError):
        # Same fallback as _replace_method: an exec'd function (e.g. the output
        # of a previous plugin tier) has no on-disk source; use the generated
        # source stashed on the function object so later tiers can splice on top.
        gen = getattr(old_fn, "__qwen4_sm75_dflashvocatrimj_plugin_source__", None)
        if gen is None:
            raise RuntimeError(
                f"{_TAG} {label}: {module.__name__}.{func_name} has no "
                "inspectable source and no stashed generated source; cannot "
                "splice on top of a previously exec'd function"
            ) from None
        src = gen
    for old, new in transforms:
        src = _splice_once(src, old, new, label)
    _compile_check(src, label)
    exec(src, module.__dict__)
    new_fn = getattr(module, func_name)
    # See _replace_method: exec'd functions have no on-disk source.
    new_fn.__qwen4_sm75_dflashvocatrimj_plugin_source__ = src

    def undo():
        setattr(module, func_name, old_fn)

    return undo


def _replace_class_attr(cls, attr: str, new_value, label: str):
    old = cls.__dict__.get(attr, _MISSING_SENTINEL)
    setattr(cls, attr, new_value)

    def undo():
        if old is _MISSING_SENTINEL:
            delattr(cls, attr)
        else:
            setattr(cls, attr, old)

    return undo


class _Missing:
    __slots__ = ()


_MISSING_SENTINEL = _Missing()


# --------------------------------------------------------------------------
# Anchor / replacement texts. Method sources are dedented (body at 4 spaces);
# module-level function bodies are also at 4 spaces. All anchors were verified
# against the installed vLLM source (dev617/dev624 line numbers agree).
# --------------------------------------------------------------------------

# --- qsa.py: Qwen4ExpQSAImpl.__init__ cache whitelist ---------------------

_IMPL_WHITELIST_OLD = """    if kv_cache_dtype not in ("auto", "bfloat16", "fp8", "fp8_e4m3", "nvfp4"):
        raise NotImplementedError(
            "Qwen4Exp QSA requires a BF16, FP8-e4m3 or NVFP4 main KV cache"
        )"""

_IMPL_WHITELIST_NEW = """    if kv_cache_dtype not in (
        "auto",
        "float16",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "nvfp4",
    ):
        raise NotImplementedError(
            "Qwen4Exp QSA requires an FP16/BF16, FP8-e4m3 or NVFP4 main KV cache"
        )"""

# --- qsa.py / qsa_indexer.py: BF16 model-dtype gates -----------------------

_DTYPE_GATE_OLD = """    if model_config.dtype != torch.bfloat16:
        raise NotImplementedError("Qwen4Exp QSA currently requires BF16")"""

_DTYPE_GATE_NEW = """    if model_config.dtype not in (torch.bfloat16, torch.float16):
        raise NotImplementedError("Qwen4Exp QSA currently requires BF16 or FP16")"""

_INDEXER_DTYPE_GATE_OLD = """    if vllm_config.model_config.dtype != torch.bfloat16:
        raise NotImplementedError("Qwen4Exp QSA currently requires BF16")"""

_INDEXER_DTYPE_GATE_NEW = """    if vllm_config.model_config.dtype not in (torch.bfloat16, torch.float16):
        raise NotImplementedError("Qwen4Exp QSA currently requires BF16 or FP16")"""

# --- qsa.py: Qwen4ExpQSAAttention.__init__ cache-dtype whitelist ------------

_ATTN_CACHE_WHITELIST_OLD = """    if cache_config.cache_dtype not in (
        "auto",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "nvfp4",
    ):
        raise NotImplementedError(
            "Qwen4Exp QSA requires a BF16, FP8-e4m3 or NVFP4 main KV cache"
        )"""

_ATTN_CACHE_WHITELIST_NEW = """    if cache_config.cache_dtype not in (
        "auto",
        "float16",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "nvfp4",
    ):
        raise NotImplementedError(
            "Qwen4Exp QSA requires an FP16/BF16, FP8-e4m3 or NVFP4 main KV cache"
        )"""

# --- qsa.py: cache storage check + two fail-closed raises --------------------

_STORAGE_CHECK_OLD = """    if self.kv_cache_torch_dtype not in (torch.bfloat16, torch.uint8) or (
        self.kv_cache_torch_dtype == torch.uint8
        and self.kv_cache_dtype not in ("fp8", "fp8_e4m3", "nvfp4")
    ):
        raise NotImplementedError(
            "Qwen4Exp QSA requires BF16, FP8-e4m3, or NVFP4 (uint8) cache storage"
        )"""

_STORAGE_CHECK_NEW = """    if self.kv_cache_torch_dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.uint8,
    ) or (
        self.kv_cache_torch_dtype == torch.uint8
        and self.kv_cache_dtype not in ("fp8", "fp8_e4m3", "nvfp4")
    ):
        raise NotImplementedError(
            "Qwen4Exp QSA requires FP16/BF16, FP8-e4m3, or NVFP4 (uint8) "
            "cache storage"
        )
    # [qwen4-sm75-dflashvocatrimj-plugin] FP8/NVFP4 cache storage cannot pair with FP8 Q on
    # QSA's Triton path below SM89 yet (the cache-write path assumes the
    # activation dtype there); fail early with an actionable message instead of
    # a cryptic kernel dtype mismatch later.
    if self.kv_cache_torch_dtype == torch.uint8 and not (
        current_platform.supports_fp8()
    ):
        raise NotImplementedError(
            "Qwen4Exp QSA (FP16 plugin): FP8/NVFP4 KV cache requires SM89+; "
            "use --kv-cache-dtype auto or float16 on this GPU"
        )
    # [qwen4-sm75-dflashvocatrimj-plugin] A non-FP8 cache must match the model activation
    # dtype (the QSA kernel dots Q against the cache dtype directly).
    if self.kv_cache_torch_dtype in (torch.float16, torch.bfloat16) and (
        self.kv_cache_torch_dtype != model_config.dtype
    ):
        raise NotImplementedError(
            "Qwen4Exp QSA KV cache dtype is incompatible with the model dtype"
        )"""

# --- qsa.py: layer q_dtype ----------------------------------------------------

_Q_DTYPE_OLD = """    # An FP8 cache takes FP8 Q with unit scale; BF16 and NVFP4 keep BF16 Q.
    self.q_dtype = (
        torch.float8_e4m3fn
        if self.kv_cache_dtype in ("fp8", "fp8_e4m3")
        else torch.bfloat16
    )"""

_Q_DTYPE_NEW = """    # An FP8 cache takes FP8 Q with unit scale only on FP8 hardware; other
    # hardware, FP16/BF16 caches and NVFP4 keep the model activation dtype.
    # [qwen4-sm75-dflashvocatrimj-plugin]
    self.q_dtype = (
        torch.float8_e4m3fn
        if self.kv_cache_dtype in ("fp8", "fp8_e4m3")
        and current_platform.supports_fp8()
        else model_config.dtype
    )"""

# --- qsa.py: _attend_split_k query/cache dtype check -------------------------

_ATTEND_CHECK_OLD = """    if rows.query.dtype != layer.q_dtype or key_cache.dtype not in (
        torch.bfloat16,
        torch.float8_e4m3fn,
        torch.uint8,
    ):
        raise NotImplementedError(
            "Qwen4Exp QSA requires BF16 Q and K/V, or FP8-e4m3 Q and K/V"
        )"""

_ATTEND_CHECK_NEW = """    if rows.query.dtype != layer.q_dtype or key_cache.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float8_e4m3fn,
        torch.uint8,
    ):
        raise NotImplementedError(
            "Qwen4Exp QSA requires FP16/BF16 Q with FP16/BF16 or FP8 K/V, "
            "or FP8-e4m3 Q with FP8 K/V"
        )"""

# --- qsa_indexer.py: indexer activation dtype + raw key cache -----------------

_INDEXER_KV_DTYPE_OLD = """    elif self.indexer_kv_dtype == "bf16":
        indexer_dtype = torch.bfloat16"""

_INDEXER_KV_DTYPE_NEW = """    elif self.indexer_kv_dtype == "bf16":
        # Keep the compressed cache in the model's native activation dtype so
        # the indexer Triton dots stay native there. [qwen4-sm75-dflashvocatrimj-plugin]
        indexer_dtype = vllm_config.model_config.dtype"""

_RAW_KEY_CACHE_OLD = """    self.raw_key_cache = QSARawKeyCache(
        head_size=self.index_head_dim,
        dtype=torch.bfloat16,"""

_RAW_KEY_CACHE_NEW = """    self.raw_key_cache = QSARawKeyCache(
        head_size=self.index_head_dim,
        dtype=vllm_config.model_config.dtype,"""

# --- model.py / mtp.py: hyper-connection params_dtype -------------------------

_PARAMS_DTYPE_DECODER_OLD = """        params_dtype=torch.bfloat16,"""

_PARAMS_DTYPE_REPLACEMENT_MODEL = """        params_dtype=vllm_config.model_config.dtype,"""

_PARAMS_DTYPE_MTP_OLD = """        params_dtype=torch.bfloat16,"""

_PARAMS_DTYPE_REPLACEMENT_MTP = """        params_dtype=draft_vllm_config.model_config.dtype,"""


def _require_draft_config_before_use(src: str, label: str) -> None:
    """mtp.py scope check: ``draft_vllm_config`` must be assigned before use."""
    assign = "draft_vllm_config = _make_draft_vllm_config("
    use = _PARAMS_DTYPE_REPLACEMENT_MTP.strip()
    if assign not in src or src.index(assign) > src.index(use):
        raise RuntimeError(
            f"{_TAG} {label}: draft_vllm_config assignment missing or ordered "
            "after its use; refusing to inject"
        )


# --- ops/qsa.py: dequant folding head ----------------------------------------

_FOLDING_HEAD_OLD = """    is_fp8 = k_cache.dtype != torch.bfloat16
    if is_fp8:
        assert k_scale is not None and v_scale is not None
        # Host pre-multiply: fold the K dequant scale into the attention scale
        # and pass V's dequant scale as the kernel's output scale.
        softmax_scale = (head_dim**-0.5) * float(k_scale)
        output_scale = float(v_scale)
        if k_cache.dtype == torch.uint8:
            # Below sm_89 Triton lacks fp8e4nv pointers, so Q goes as raw bytes
            # too. _maybe_dequant yields x * 2^-8 for Q, K and V: fold 2^16
            # into the scores and 2^8 into the output.
            assert q.dtype == torch.float8_e4m3fn
            q = q.view(torch.uint8)
            softmax_scale *= 256.0 * 256.0
            output_scale *= 256.0
        else:
            assert k_cache.dtype == torch.float8_e4m3fn
            assert q.dtype == torch.float8_e4m3fn
    else:
        assert q.dtype == torch.bfloat16
        softmax_scale = head_dim**-0.5
        output_scale = 1.0"""

_FOLDING_HEAD_NEW = """    # [qwen4-sm75-dflashvocatrimj-plugin] FP16 caches are not FP8; only uint8/e4m3 caches
    # take the dequant-scale path. The byte-cache folding itself moved below
    # (after the early-return / dispatch point) so FP16/BF16 Q can share byte
    # K/V caches.
    is_fp8 = k_cache.dtype not in (torch.bfloat16, torch.float16)
    if is_fp8:
        assert k_scale is not None and v_scale is not None
        # Host pre-multiply: fold the K dequant scale into the attention scale
        # and pass V's dequant scale as the kernel's output scale.
        softmax_scale = (head_dim**-0.5) * float(k_scale)
        output_scale = float(v_scale)
    else:
        assert q.dtype in (torch.bfloat16, torch.float16)
        softmax_scale = head_dim**-0.5
        output_scale = 1.0"""

# --- ops/qsa.py: output buffer allocation + consistency asserts ---------------

_OUT_BUFFER_OLD = """    if out is None:
        out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    if out.shape != q.shape:
        raise ValueError("QSA sparse output must match its query")
    assert out.dtype == torch.bfloat16 and out.device == q.device
    assert out.stride(2) == 1"""

_OUT_BUFFER_NEW = """    if out is None:
        # [qwen4-sm75-dflashvocatrimj-plugin] Fall back to the gate's dtype (the model
        # activation dtype); callers normally pass their own output buffer.
        out = torch.empty(q.shape, dtype=output_gate.dtype, device=q.device)
    if out.shape != q.shape:
        raise ValueError("QSA sparse output must match its query")
    assert out.dtype in (torch.bfloat16, torch.float16) and out.device == q.device
    assert out.dtype == output_gate.dtype
    # [qwen4-sm75-dflashvocatrimj-plugin] Q, cache, output and gate must agree on at most one
    # low-precision activation dtype (FP8 caches/Q carry their own scales and
    # are excluded here).
    low_precision = {
        dtype
        for dtype in (q.dtype, k_cache.dtype, out.dtype, output_gate.dtype)
        if dtype in (torch.bfloat16, torch.float16)
    }
    assert len(low_precision) <= 1, (
        "QSA sparse attention received an unsupported dtype combination"
    )
    assert out.stride(2) == 1"""

# --- ops/qsa.py: byte-cache folding tail (inserted before fp8-decode dispatch) --

_FOLDING_TAIL_OLD = """    if not q.shape[0]:
        return out

    if qsa_fp8.use_fp8_decode_kernel(q.shape[0] * k_cache.shape[2], k_cache.dtype):"""

_FOLDING_TAIL_NEW = """    if not q.shape[0]:
        return out

    # [qwen4-sm75-dflashvocatrimj-plugin] Byte-cache dequant folding. When Triton lacks
    # fp8e4nv pointers, _maybe_dequant yields x * 2^-8 for raw-byte K and V:
    # fold 2^8 into both scales. FP8 Q stored as raw bytes adds another 2^8 to
    # the scores; FP16/BF16 Q (real values, not bytes) does not.
    if is_fp8 and k_cache.dtype == torch.uint8:
        if q.dtype == torch.float8_e4m3fn:
            q = q.view(torch.uint8)
            softmax_scale *= 256.0 * 256.0
        else:
            assert q.dtype in (torch.bfloat16, torch.float16)
            softmax_scale *= 256.0
        output_scale *= 256.0
    elif is_fp8:
        assert k_cache.dtype == torch.float8_e4m3fn
        assert q.dtype == torch.float8_e4m3fn

    if qsa_fp8.use_fp8_decode_kernel(q.shape[0] * k_cache.shape[2], k_cache.dtype):"""

# --- ops/qsa.py: split-K is_fp8 --------------------------------------------------

_SPLITK_IS_FP8_OLD = """    is_fp8 = k_cache.dtype != torch.bfloat16"""

_SPLITK_IS_FP8_NEW = """    is_fp8 = k_cache.dtype not in (torch.bfloat16, torch.float16)"""

# --- ops/qsa.py: _select_config small-shared-memory clamp -----------------------

_SELECT_CONFIG_OLD = """    if is_fp8 and _is_sm80():
        # Wider tiles measured faster for the byte-decode path on A100;
        # unmeasured on sm_86, which keeps the table's tiles.
        BLOCK_N, num_warps = 128, 4
    num_tiles = triton.cdiv(num_columns, BLOCK_N)"""

_SELECT_CONFIG_NEW = """    if is_fp8 and _is_sm80():
        # Wider tiles measured faster for the byte-decode path on A100;
        # unmeasured on sm_86, which keeps the table's tiles.
        BLOCK_N, num_warps = 128, 4
    # [qwen4-sm75-dflashvocatrimj-plugin] Pre-Hopper GPUs (e.g. Turing sm_75, 64 KB of shared
    # memory) cannot hold the BLOCK_N=64 tiles above; clamp to 32 so the kernel
    # fits. Every SM80+ device reports >= 96 KB opt-in shared memory and is
    # never clamped here.
    if has_small_shared_memory() and BLOCK_N > 32:
        BLOCK_N = 32
    num_tiles = triton.cdiv(num_columns, BLOCK_N)"""

# --- ops/qsa_indexer.py: _prefill_logits small-shared-memory clamp ----------------

_PREFILL_LOGITS_OLD = """    if current_platform.is_device_capability_family(100):
        # tuned on GB300
        if k_cache.dtype == torch.float8_e4m3fn:
            TILE_R, STAGES, num_warps = 32, 2, 8
        else:
            TILE_R, STAGES, num_warps = 64, 2, 4
    else:
        # safe default for non-SM100 GPUs (fits in 99 KiB smem without spills)
        TILE_R, STAGES, num_warps = 32, 2, 8
    BLOCK_N = 64
    K_TILES = 16"""

_PREFILL_LOGITS_NEW = """    if current_platform.is_device_capability_family(100):
        # tuned on GB300
        if k_cache.dtype == torch.float8_e4m3fn:
            TILE_R, STAGES, num_warps = 32, 2, 8
        else:
            TILE_R, STAGES, num_warps = 64, 2, 4
    else:
        # safe default for non-SM100 GPUs (fits in 99 KiB smem without spills)
        TILE_R, STAGES, num_warps = 32, 2, 8
    BLOCK_N = 64
    K_TILES = 16
    # [qwen4-sm75-dflashvocatrimj-plugin] Pre-Hopper GPUs (e.g. Turing sm_75) have 64 KB of
    # shared memory per block; the tiles above need 96 KB there and the kernel
    # fails to launch (triton OutOfResources). Shrink both tile dimensions so
    # the kernel needs ~40 KB instead. The probe below is False on every SM80+
    # device (all report >= 96 KB opt-in shared memory), so tile selection on
    # newer hardware is unchanged.
    from vllm.models.qwen4_exp.nvidia.ops.qsa import has_small_shared_memory

    if has_small_shared_memory():
        TILE_R, BLOCK_N = 16, 32"""

# --- ops/qsa.py: warmup signature + dtype generalization --------------------------

_WARMUP_SIG_OLD = """    compress_ratio: int,
) -> tuple[tuple[int | str, ...], ...]:"""

_WARMUP_SIG_NEW = """    compress_ratio: int,
    out_dtype: torch.dtype | None = None,  # [qwen4-sm75-dflashvocatrimj-plugin] model dtype
) -> tuple[tuple[int | str, ...], ...]:"""

_WARMUP_BACKFILL_OLD = """    cache_dtype = fp8_dtype if is_fp8 else key_cache.dtype"""

_WARMUP_BACKFILL_NEW = """    cache_dtype = fp8_dtype if is_fp8 else key_cache.dtype
    # [qwen4-sm75-dflashvocatrimj-plugin] Warm the activation dtype callers use for Q and the
    # output buffer (the model dtype on FP16 runs). Default BF16 keeps the
    # pre-plugin specialization when no dtype is supplied; e4m3 matches the
    # layer q_dtype rule for FP8 caches on FP8 hardware.
    if out_dtype is None:
        out_dtype = torch.bfloat16
    q_warm_dtype = (
        torch.float8_e4m3fn
        if is_fp8 and current_platform.supports_fp8()
        else out_dtype
    )"""

_WARMUP_Q_PTR_OLD = """    q_ptr = TritonWarmupTensor(
        cache_dtype if is_fp8 else torch.bfloat16,
        shape=(num_rows, num_query_heads, head_dim),
    )"""

_WARMUP_Q_PTR_NEW = """    q_ptr = TritonWarmupTensor(
        q_warm_dtype,  # [qwen4-sm75-dflashvocatrimj-plugin] layer q_dtype equivalent
        shape=(num_rows, num_query_heads, head_dim),
    )"""

_WARMUP_OUT_PTR_OLD = """    output_ptr = TritonWarmupTensor(
        torch.bfloat16, shape=(num_rows, num_query_heads, head_dim)
    )
    # The output gate is mandatory at runtime; warm the gated specialization.
    output_gate_ptr = TritonWarmupTensor(
        torch.bfloat16, shape=(num_rows, num_query_heads, head_dim)
    )"""

_WARMUP_OUT_PTR_NEW = """    output_ptr = TritonWarmupTensor(  # [qwen4-sm75-dflashvocatrimj-plugin] activation dtype
        out_dtype, shape=(num_rows, num_query_heads, head_dim)
    )
    # The output gate is mandatory at runtime; warm the gated specialization.
    output_gate_ptr = TritonWarmupTensor(  # [qwen4-sm75-dflashvocatrimj-plugin] activation dtype
        out_dtype, shape=(num_rows, num_query_heads, head_dim)
    )"""

# --- ops/qsa.py: new module-level helper -------------------------------------------

_HAS_SMALL_SHARED_MEMORY_SRC = """

def has_small_shared_memory() -> bool:
    \"\"\"[qwen4-sm75-dflashvocatrimj-plugin] True when the current device's opt-in shared-
    memory-per-block budget is below the 96 KB Hopper baseline.

    Turing-class GPUs (sm_75) report 64 KB, which cannot hold the BLOCK_N=64
    QSA decode tiles; ``_select_config`` clamps them to BLOCK_N=32 there.
    Every SM80+ device reports at least 99 KB opt-in shared memory, so tile
    selection on newer hardware is never changed. Probing failures fall back
    to False (keep current tile selection).
    \"\"\"
    try:
        import torch

        from vllm.utils.mem_utils import get_max_shared_memory_bytes

        return get_max_shared_memory_bytes(torch.cuda.current_device()) < 96 * 1024
    except Exception:
        return False

"""

# --- caller: model_executor/warmup/qwen4_exp_qsa_warmup.py --------------------------

_CALLER_RUNNER_OLD = """    runner = worker.model_runner"""

_CALLER_RUNNER_NEW = """    runner = worker.model_runner
    # [qwen4-sm75-dflashvocatrimj-plugin] FP16 runs must warm the FP16 specializations; the
    # warmup function and its call sites are injected atomically with this.
    out_dtype = worker.vllm_config.model_config.dtype"""

_CALLER_SITE1_OLD = """        block_topk=indexer.block_topk,
        compress_ratio=indexer.compress_ratio,
    )"""

_CALLER_SITE1_NEW = """        block_topk=indexer.block_topk,
        compress_ratio=indexer.compress_ratio,
        out_dtype=out_dtype,  # [qwen4-sm75-dflashvocatrimj-plugin]
    )"""

_CALLER_SITE2_OLD = """            *hisparse_decode_paged_cache(owner),
            num_query_heads=owner.num_heads,
            block_topk=indexer.block_topk,
            compress_ratio=indexer.compress_ratio,
        )"""

_CALLER_SITE2_NEW = """            *hisparse_decode_paged_cache(owner),
            num_query_heads=owner.num_heads,
            block_topk=indexer.block_topk,
            compress_ratio=indexer.compress_ratio,
            out_dtype=out_dtype,  # [qwen4-sm75-dflashvocatrimj-plugin]
        )"""


# --------------------------------------------------------------------------
# Installer
# --------------------------------------------------------------------------


def install_qsa_fp16() -> bool:
    """Inject FP16 QSA support per the gating rules. Returns True when the end
    state is healthy (injected, natively supported, or not needed), False when
    injection was attempted but failed (everything rolled back; stock vLLM)."""
    global _INSTALLED
    if _INSTALLED:
        return True

    mode = _env_mode()
    if mode == "off":
        _log.info("%s QSA FP16 injection disabled via QWEN4_QSA_FP16=off", _TAG)
        return True

    # Preconditions: everything the injected code references must exist.
    try:
        from vllm.platforms import current_platform

        if not hasattr(current_platform, "supports_fp8"):
            raise RuntimeError(
                "current_platform.supports_fp8() not available on this platform"
            )
        from vllm.utils.mem_utils import get_max_shared_memory_bytes  # noqa: F401
    except Exception as exc:
        _log.warning(
            "%s QSA FP16 injection preconditions not met (%s); skipping "
            "(stock vLLM behavior)", _TAG, exc)
        return False

    try:
        import torch

        # Import order matters: nvidia/qsa.py and nvidia/model.py have a
        # circular import that only resolves when `model` is imported first.
        from vllm.model_executor.warmup import qwen4_exp_qsa_warmup as warmup_mod
        from vllm.models.qwen4_exp.nvidia import model as qwen4_model_mod
        from vllm.models.qwen4_exp.nvidia import mtp as qwen4_mtp_mod
        from vllm.models.qwen4_exp.nvidia import qsa as qsa_mod
        from vllm.models.qwen4_exp.nvidia import qsa_indexer as indexer_mod
        from vllm.models.qwen4_exp.nvidia.ops import qsa as ops_qsa_mod
        from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as ops_qsa_indexer_mod
    except Exception as exc:
        _log.warning(
            "%s could not import QSA modules (%s); skipping FP16 injection "
            "(stock vLLM behavior)", _TAG, exc)
        return False

    # Native support probe: a newer vLLM may already accept FP16 QSA; its own
    # code then owns these dtypes and our anchors would be stale anyway.
    backend = qsa_mod.Qwen4ExpQSABackend
    if torch.float16 in backend.supported_dtypes:
        _log.info(
            "%s installed vLLM already supports FP16 QSA natively; skipping "
            "injection", _TAG)
        return True

    # Capability gate for auto mode: only inject where stock vLLM cannot run.
    if mode == "auto":
        cap = _probe_min_capability()
        if cap is None:
            _log.warning(
                "%s GPU capability probe failed (nvidia-smi/CUDA_VISIBLE_DEVICES); "
                "skipping FP16 QSA injection. If this host really needs it "
                "(pre-SM80 GPU), force with QWEN4_QSA_FP16=on.", _TAG)
            return False
        if cap >= (8, 0):
            _log.info(
                "%s least-capable visible GPU reports compute capability "
                "%s.%s; FP16 QSA injection not needed (SM80+ keeps stock "
                "vLLM behavior)", _TAG, cap[0], cap[1])
            return True

    rollbacks: list = []

    def _run(fn, *args, **kwargs):
        rollbacks.append(fn(*args, **kwargs))

    try:
        # --- qsa.py backend class attributes ---
        _run(_replace_class_attr, backend, "supported_dtypes", [torch.bfloat16, torch.float16], "backend supported_dtypes")
        _run(_replace_class_attr, backend, "supported_kv_cache_dtypes", ["auto", "float16", "bfloat16", "fp8", "fp8_e4m3", "nvfp4"], "backend supported_kv_cache_dtypes")

        # --- qsa.py methods ---
        _run(_replace_method, qsa_mod.Qwen4ExpQSAImpl, "__init__", [(_IMPL_WHITELIST_OLD, _IMPL_WHITELIST_NEW)], "Impl.__init__ cache whitelist")
        _run(_replace_method, qsa_mod.Qwen4ExpQSAImpl, "_attend_split_k", [(_ATTEND_CHECK_OLD, _ATTEND_CHECK_NEW)], "_attend_split_k dtype check")
        _run(_replace_method, qsa_mod.Qwen4ExpQSAAttention, "__init__", [(_DTYPE_GATE_OLD, _DTYPE_GATE_NEW), (_ATTN_CACHE_WHITELIST_OLD, _ATTN_CACHE_WHITELIST_NEW), (_STORAGE_CHECK_OLD, _STORAGE_CHECK_NEW), (_Q_DTYPE_OLD, _Q_DTYPE_NEW)], "Attention.__init__ dtype/cache gates")

        # --- qsa_indexer.py ---
        _run(_replace_method, indexer_mod.QSAIndexer, "__init__", [(_INDEXER_DTYPE_GATE_OLD, _INDEXER_DTYPE_GATE_NEW), (_INDEXER_KV_DTYPE_OLD, _INDEXER_KV_DTYPE_NEW), (_RAW_KEY_CACHE_OLD, _RAW_KEY_CACHE_NEW)], "QSAIndexer.__init__ dtype gates")

        # --- model.py / mtp.py params_dtype ---
        decoder_layer = qwen4_model_mod.Qwen4ExpDecoderLayer
        _run(_replace_method, decoder_layer, "__init__", [(_PARAMS_DTYPE_DECODER_OLD, _PARAMS_DTYPE_REPLACEMENT_MODEL)], "DecoderLayer.__init__ params_dtype", scope_check=lambda src, label: _require_arg(src, "vllm_config", label))
        qwen4_model_cls = qwen4_model_mod.Qwen4ExpModel
        _run(_replace_method, qwen4_model_cls, "__init__", [(_PARAMS_DTYPE_DECODER_OLD.replace("        params", "            params"), _PARAMS_DTYPE_REPLACEMENT_MODEL.replace("        params", "            params"))], "Qwen4ExpModel.__init__ params_dtype", scope_check=lambda src, label: _require_arg(src, "vllm_config", label))

        mtp_cls = qwen4_mtp_mod.Qwen4ExpMultiTokenPredictor
        _run(_replace_method, mtp_cls, "__init__", [(_PARAMS_DTYPE_MTP_OLD, _PARAMS_DTYPE_REPLACEMENT_MTP)], "MTP.__init__ params_dtype", scope_check=_require_draft_config_before_use)

        # --- ops/qsa.py helper + module-level functions ---
        if not hasattr(ops_qsa_mod, "has_small_shared_memory"):
            exec(_HAS_SMALL_SHARED_MEMORY_SRC, ops_qsa_mod.__dict__)

            def _undo_helper():
                delattr(ops_qsa_mod, "has_small_shared_memory")

            rollbacks.append(_undo_helper)

        _run(_replace_module_function, ops_qsa_mod, "_select_config", [(_SELECT_CONFIG_OLD, _SELECT_CONFIG_NEW)], "_select_config smem clamp")
        _run(_replace_module_function, ops_qsa_mod, "qsa_sparse_paged_attention", [(_FOLDING_HEAD_OLD, _FOLDING_HEAD_NEW), (_OUT_BUFFER_OLD, _OUT_BUFFER_NEW), (_FOLDING_TAIL_OLD, _FOLDING_TAIL_NEW)], "qsa_sparse_paged_attention dtype folding")
        _run(_replace_module_function, ops_qsa_mod, "_qsa_sparse_paged_splitk", [(_SPLITK_IS_FP8_OLD, _SPLITK_IS_FP8_NEW)], "_qsa_sparse_paged_splitk is_fp8")
        _run(_replace_module_function, ops_qsa_mod, "warmup_qsa_sparse_paged_attention", [(_WARMUP_SIG_OLD, _WARMUP_SIG_NEW), (_WARMUP_BACKFILL_OLD, _WARMUP_BACKFILL_NEW), (_WARMUP_Q_PTR_OLD, _WARMUP_Q_PTR_NEW), (_WARMUP_OUT_PTR_OLD, _WARMUP_OUT_PTR_NEW)], "warmup out_dtype generalization")

        # --- ops/qsa_indexer.py: prefill logits smem clamp ---
        _run(_replace_module_function, ops_qsa_indexer_mod, "_prefill_logits", [(_PREFILL_LOGITS_OLD, _PREFILL_LOGITS_NEW)], "_prefill_logits smem clamp")

        # --- caller warmup ---
        _run(_replace_module_function, warmup_mod, "qwen4_exp_qsa_triton_warmup", [(_CALLER_RUNNER_OLD, _CALLER_RUNNER_NEW), (_CALLER_SITE1_OLD, _CALLER_SITE1_NEW), (_CALLER_SITE2_OLD, _CALLER_SITE2_NEW)], "qwen4_exp_qsa_triton_warmup out_dtype wiring")

    except Exception as exc:
        for undo in reversed(rollbacks):
            try:
                undo()
            except Exception:  # best-effort; a stale attribute beats a crash
                _log.exception("%s rollback step failed", _TAG)
        _log.warning(
            "%s FP16 QSA injection failed and was rolled back (%s); running "
            "stock vLLM behavior. The installed vLLM likely differs from the "
            "version this plugin was written against.", _TAG, exc)
        return False

    _INSTALLED = True
    _log.info("%s FP16 QSA injection installed (QWEN4_QSA_FP16=%s)", _TAG, mode)
    return True
