"""Test scenarios for qwen4_sm75_dflashvocatrimj.qsa_fp16 injection (run per-process)."""
import os
import sys

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), detail))
    print(("PASS " if cond else "FAIL ") + name + ((" | " + detail) if detail and not cond else ""))


def _import_qsa_modules():
    """Import order matters: nvidia/qsa.py <-> nvidia/model.py circular import
    resolves only when `model` is imported first."""
    from vllm.models.qwen4_exp.nvidia import model as model_mod  # must be first
    from vllm.models.qwen4_exp.nvidia import mtp as mtp_mod
    from vllm.models.qwen4_exp.nvidia import qsa as qsa_mod
    from vllm.models.qwen4_exp.nvidia import qsa_indexer as indexer_mod
    from vllm.models.qwen4_exp.nvidia.ops import qsa as ops_qsa
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as ops_qsa_indexer
    from vllm.model_executor.warmup import qwen4_exp_qsa_warmup as warmup_mod

    return model_mod, mtp_mod, qsa_mod, indexer_mod, ops_qsa, ops_qsa_indexer, warmup_mod


def _fn_source(fn):
    """Source of fn: injected functions carry their generated source as an
    attribute (exec'd code has no on-disk source); others use inspect."""
    import inspect
    import textwrap

    src = getattr(fn, "__qwen4_sm75_dflashvocatrimj_plugin_source__", None)
    if src is None:
        src = inspect.getsource(fn)
    return textwrap.dedent(src)


def scenario_auto_noop():
    """auto mode on SM80+ hardware (GB10, cc 12.1): no-op, zero mutation."""
    import torch

    _, _, qsa_mod, _, ops_qsa, ops_qsa_indexer, _ = _import_qsa_modules()

    before_dtypes = qsa_mod.Qwen4ExpQSABackend.supported_dtypes
    before_cache = qsa_mod.Qwen4ExpQSABackend.supported_kv_cache_dtypes
    before_impl_init = qsa_mod.Qwen4ExpQSAImpl.__dict__["__init__"]
    before_prefill = ops_qsa_indexer._prefill_logits

    from qwen4_sm75_dflashvocatrimj.qsa_fp16 import install_qsa_fp16

    rc = install_qsa_fp16()
    check("auto: returns True", rc is True)
    check("auto: supported_dtypes untouched", qsa_mod.Qwen4ExpQSABackend.supported_dtypes is before_dtypes)
    check("auto: dtypes content unchanged", before_dtypes == [torch.bfloat16])
    check("auto: cache dtypes unchanged", before_cache == ["auto", "bfloat16", "fp8", "fp8_e4m3", "nvfp4"])
    check("auto: Impl.__init__ identity unchanged", qsa_mod.Qwen4ExpQSAImpl.__dict__["__init__"] is before_impl_init)
    check("auto: _prefill_logits identity unchanged", ops_qsa_indexer._prefill_logits is before_prefill)
    check("auto: no helper injected", not hasattr(ops_qsa, "has_small_shared_memory"))


def scenario_off():
    from qwen4_sm75_dflashvocatrimj.qsa_fp16 import install_qsa_fp16

    rc = install_qsa_fp16()
    check("off: returns True", rc is True)


def scenario_force_install():
    """QWEN4_QSA_FP16=on: full injection on this machine; verify every edit."""
    import inspect
    import textwrap

    import torch

    model_mod, mtp_mod, qsa_mod, indexer_mod, ops_qsa, ops_qsa_indexer, warmup_mod = _import_qsa_modules()

    rc = None
    import qwen4_sm75_dflashvocatrimj

    try:
        qwen4_sm75_dflashvocatrimj.register()  # full plugin load path incl. DFlash taps
        rc = "register-ok"
    except Exception as exc:  # noqa: BLE001
        rc = f"register-exception: {exc!r}"
    check("force: register() end-to-end no exception", rc == "register-ok", str(rc))

    backend = qsa_mod.Qwen4ExpQSABackend
    check("force: supported_dtypes has fp16", torch.float16 in backend.supported_dtypes)
    check("force: supported_kv_cache_dtypes has float16", "float16" in backend.supported_kv_cache_dtypes)

    impl_src = _fn_source(qsa_mod.Qwen4ExpQSAImpl.__init__)
    check("force: Impl whitelist has float16", '"float16",' in impl_src)
    attn_src = _fn_source(qsa_mod.Qwen4ExpQSAAttention.__init__)
    check("force: Attention gate accepts fp16", "requires BF16 or FP16" in attn_src)
    check("force: Attention whitelist has float16", '"float16",' in attn_src)
    check("force: plugin raise (fp8 cache pre-SM89)", "FP8/NVFP4 KV cache requires SM89+" in attn_src)
    check("force: plugin raise (cache/model mismatch)", "KV cache dtype is incompatible with the model dtype" in attn_src)
    check("force: q_dtype uses supports_fp8 + model dtype", "and current_platform.supports_fp8()\n        else model_config.dtype" in attn_src)
    attend_src = _fn_source(qsa_mod.Qwen4ExpQSAImpl._attend_split_k)
    check("force: _attend_split_k accepts fp16", "torch.float16,\n        torch.bfloat16," in attend_src)

    idx_src = _fn_source(indexer_mod.QSAIndexer.__init__)
    check("force: indexer gate accepts fp16", "requires BF16 or FP16" in idx_src)
    check("force: indexer_dtype follows model dtype", "indexer_dtype = vllm_config.model_config.dtype" in idx_src)
    check("force: raw_key_cache follows model dtype", "dtype=vllm_config.model_config.dtype," in idx_src)

    dec_src = _fn_source(model_mod.Qwen4ExpDecoderLayer.__init__)
    check("force: DecoderLayer params_dtype", "params_dtype=vllm_config.model_config.dtype," in dec_src)
    em_src = _fn_source(model_mod.Qwen4ExpModel.__init__)
    check("force: Qwen4ExpModel params_dtype", "params_dtype=vllm_config.model_config.dtype," in em_src)
    mtp_src = _fn_source(mtp_mod.Qwen4ExpMultiTokenPredictor.__init__)
    check("force: MTP params_dtype", "params_dtype=draft_vllm_config.model_config.dtype," in mtp_src)

    check("force: helper installed", hasattr(ops_qsa, "has_small_shared_memory"))
    check("force: helper False on GB10 (99KB>=96KB)", ops_qsa.has_small_shared_memory() is False)
    sel_src = _fn_source(ops_qsa._select_config)
    check("force: smem clamp in _select_config", "if has_small_shared_memory() and BLOCK_N > 32:" in sel_src)
    attn_op_src = _fn_source(ops_qsa.qsa_sparse_paged_attention)
    check("force: folding head generalized", "is_fp8 = k_cache.dtype not in (torch.bfloat16, torch.float16)" in attn_op_src)
    check("force: out buffer follows gate dtype", "dtype=output_gate.dtype" in attn_op_src)
    check("force: low_precision assert set", "unsupported dtype combination" in attn_op_src)
    check("force: byte-fold tail branch", "softmax_scale *= 256.0\n        output_scale *= 256.0" in attn_op_src)
    splitk_src = _fn_source(ops_qsa._qsa_sparse_paged_splitk)
    check("force: splitk is_fp8 generalized", "is_fp8 = k_cache.dtype not in (torch.bfloat16, torch.float16)" in splitk_src)
    prefill_src = _fn_source(ops_qsa_indexer._prefill_logits)
    check("force: prefill logits smem clamp", "if has_small_shared_memory():" in prefill_src and "TILE_R, BLOCK_N = 16, 32" in prefill_src)
    warm_src = _fn_source(ops_qsa.warmup_qsa_sparse_paged_attention)
    check("force: warmup out_dtype param", "out_dtype: torch.dtype | None = None" in warm_src)
    check("force: warmup q_warm_dtype", "q_warm_dtype =" in warm_src)
    caller_src = _fn_source(warmup_mod.qwen4_exp_qsa_triton_warmup)
    check("force: caller passes out_dtype x2", caller_src.count("out_dtype=out_dtype,") == 2)
    check("force: caller out_dtype source line", "out_dtype = worker.vllm_config.model_config.dtype" in caller_src)

    # structural smoke: every replaced method is a plain function carrying
    # its generated source (registry resolution needs a model_config at call
    # time in dev617; class objects themselves are untouched by injection)
    import types

    replaced = (
        model_mod.Qwen4ExpDecoderLayer.__dict__.get("__init__"),
        model_mod.Qwen4ExpModel.__dict__.get("__init__"),
        mtp_mod.Qwen4ExpMultiTokenPredictor.__dict__.get("__init__"),
        qsa_mod.Qwen4ExpQSAAttention.__dict__.get("__init__"),
        qsa_mod.Qwen4ExpQSAImpl.__dict__.get("__init__"),
        qsa_mod.Qwen4ExpQSAImpl.__dict__.get("_attend_split_k"),
        indexer_mod.QSAIndexer.__dict__.get("__init__"),
        ops_qsa.__dict__.get("qsa_sparse_paged_attention"),
        ops_qsa_indexer.__dict__.get("_prefill_logits"),
        ops_qsa.__dict__.get("warmup_qsa_sparse_paged_attention"),
        warmup_mod.__dict__.get("qwen4_exp_qsa_triton_warmup"),
    )
    check(
        "force: all replaced callables intact + source attached",
        all(isinstance(fn, types.FunctionType) and hasattr(fn, "__qwen4_sm75_dflashvocatrimj_plugin_source__") for fn in replaced),
    )


def scenario_idempotent():
    import torch

    _, _, qsa_mod, _, ops_qsa, ops_qsa_indexer, _ = _import_qsa_modules()
    from qwen4_sm75_dflashvocatrimj.qsa_fp16 import install_qsa_fp16

    fn_before = qsa_mod.Qwen4ExpQSAImpl.__dict__["__init__"]
    op_before = ops_qsa.qsa_sparse_paged_attention
    prefill_before = ops_qsa_indexer._prefill_logits

    rc1 = install_qsa_fp16()
    fn_mid = qsa_mod.Qwen4ExpQSAImpl.__dict__["__init__"]
    op_mid = ops_qsa.qsa_sparse_paged_attention
    prefill_mid = ops_qsa_indexer._prefill_logits
    rc2 = install_qsa_fp16()
    check("idempotent: both calls True", rc1 is True and rc2 is True)
    check("idempotent: functions stable across second call", fn_mid is qsa_mod.Qwen4ExpQSAImpl.__dict__["__init__"] and op_mid is ops_qsa.qsa_sparse_paged_attention and prefill_mid is ops_qsa_indexer._prefill_logits)
    check("idempotent: no double-injection of dtypes", qsa_mod.Qwen4ExpQSABackend.supported_dtypes == [torch.bfloat16, torch.float16])


def scenario_rollback():
    """Corrupt one anchor constant -> install must fail, roll back fully."""
    _, _, qsa_mod, _, ops_qsa, ops_qsa_indexer, _ = _import_qsa_modules()
    import qwen4_sm75_dflashvocatrimj.qsa_fp16 as qf

    backend = qsa_mod.Qwen4ExpQSABackend
    before_dtypes = backend.supported_dtypes
    before_cache = backend.supported_kv_cache_dtypes
    before_impl_init = qsa_mod.Qwen4ExpQSAImpl.__dict__["__init__"]
    before_attn = qsa_mod.Qwen4ExpQSAAttention.__dict__["__init__"]
    before_select = ops_qsa._select_config
    before_prefill = ops_qsa_indexer._prefill_logits
    had_helper = hasattr(ops_qsa, "has_small_shared_memory")

    qf._IMPL_WHITELIST_OLD = "___definitely_not_present___"
    rc = qf.install_qsa_fp16()
    check("rollback: returns False", rc is False)
    check("rollback: supported_dtypes restored (identity)", backend.supported_dtypes is before_dtypes)
    check("rollback: cache dtypes restored (identity)", backend.supported_kv_cache_dtypes is before_cache)
    check("rollback: Impl.__init__ restored (identity)", qsa_mod.Qwen4ExpQSAImpl.__dict__["__init__"] is before_impl_init)
    check("rollback: Attention.__init__ restored (identity)", qsa_mod.Qwen4ExpQSAAttention.__dict__["__init__"] is before_attn)
    check("rollback: _select_config restored (identity)", ops_qsa._select_config is before_select)
    check("rollback: _prefill_logits restored (identity)", ops_qsa_indexer._prefill_logits is before_prefill)
    check("rollback: helper absent again", hasattr(ops_qsa, "has_small_shared_memory") == had_helper)
    check("rollback: _INSTALLED not set", qf._INSTALLED is False)


def scenario_native_probe():
    """Pretend the installed vLLM already supports FP16 -> skip injection."""
    import torch

    _, _, qsa_mod, _, ops_qsa, ops_qsa_indexer, _ = _import_qsa_modules()
    from qwen4_sm75_dflashvocatrimj.qsa_fp16 import install_qsa_fp16

    backend = qsa_mod.Qwen4ExpQSABackend
    backend.supported_dtypes = [torch.bfloat16, torch.float16]  # fake native support
    before_cache = backend.supported_kv_cache_dtypes
    before_impl_init = qsa_mod.Qwen4ExpQSAImpl.__dict__["__init__"]
    before_prefill = ops_qsa_indexer._prefill_logits

    rc = install_qsa_fp16()
    check("native: returns True (skip)", rc is True)
    check("native: cache dtypes untouched", backend.supported_kv_cache_dtypes is before_cache)
    check("native: methods untouched", qsa_mod.Qwen4ExpQSAImpl.__dict__["__init__"] is before_impl_init)
    check("native: _prefill_logits untouched", ops_qsa_indexer._prefill_logits is before_prefill)
    check("native: no helper", not hasattr(ops_qsa, "has_small_shared_memory"))


SCENARIOS = {
    "auto_noop": scenario_auto_noop,
    "off": scenario_off,
    "force": scenario_force_install,
    "idempotent": scenario_idempotent,
    "rollback": scenario_rollback,
    "native": scenario_native_probe,
}

if __name__ == "__main__":
    name = sys.argv[1]
    if name == "off":
        os.environ["QWEN4_QSA_FP16"] = "off"
    elif name == "auto_noop":
        os.environ.pop("QWEN4_QSA_FP16", None)
    else:
        os.environ.setdefault("QWEN4_QSA_FP16", "on")
    SCENARIOS[name]()
    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\n== {name}: {len(RESULTS) - len(failed)}/{len(RESULTS)} passed ==")
    sys.exit(1 if failed else 0)
