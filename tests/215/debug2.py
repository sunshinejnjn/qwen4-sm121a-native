import os, ast, textwrap
os.environ["QWEN4_QSA_FP16"] = "on"
os.environ["QWEN4_QSA_NATIVE"] = "on"
os.environ["QWEN4_QSA_PTH"] = "off"
import qwen4_sm75_dflashvocatrimj.qsa_fp16 as fp16mod
fp16mod.install_qsa_fp16()
from vllm.models.qwen4_exp.nvidia import qsa as qsa_mod
import qwen4_sm75_dflashvocatrimj.qsa_fp8_pth as pthmod

fn = qsa_mod.Qwen4ExpQSAAttention.__dict__["__init__"]
src = fn.__qwen4_sm75_dflashvocatrimj_plugin_source__

# replicate install's Attention.__init__ transforms
attn_whitelist_new = pthmod._derive(
    fp16mod._ATTN_CACHE_WHITELIST_NEW,
    '        "fp8_e4m3",\n        "nvfp4",',
    '        "fp8_e4m3",\n        "fp8_per_token_head",\n        "nvfp4",',
    "w1")
attn_whitelist_new = pthmod._derive(
    attn_whitelist_new,
    "FP8-e4m3 or NVFP4 main KV cache",
    "FP8-e4m3, FP8 per-token-head or NVFP4 main KV cache",
    "w2")
storage_new = pthmod._derive(
    fp16mod._STORAGE_CHECK_NEW,
    'and self.kv_cache_dtype not in ("fp8", "fp8_e4m3", "nvfp4")',
    'and self.kv_cache_dtype not in ('
    '"fp8", "fp8_e4m3", "fp8_per_token_head", "nvfp4")',
    "s1")
storage_new = pthmod._derive(
    storage_new,
    "    if self.kv_cache_torch_dtype == torch.uint8 and not (\n"
    "        current_platform.supports_fp8()\n"
    "    ):",
    "    if self.kv_cache_torch_dtype == torch.uint8\n"
    '    and self.kv_cache_dtype != "fp8_per_token_head"\n'
    "    and not (current_platform.supports_fp8()):",
    "s2")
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
transforms = [
    (fp16mod._ATTN_CACHE_WHITELIST_NEW, attn_whitelist_new),
    (fp16mod._STORAGE_CHECK_NEW, storage_new),
    (fp16mod._Q_DTYPE_NEW, fp16mod._Q_DTYPE_NEW + native_gate),
    (
        "        and self.indexer.use_fused_pre_indexer\n"
        "        and (\n"
        '            self.kv_cache_dtype not in ("fp8", "fp8_e4m3")',
        "        and self.indexer.use_fused_pre_indexer\n"
        "        and not self.impl.is_pth\n"
        "        and (\n"
        '            self.kv_cache_dtype not in ("fp8", "fp8_e4m3")',
    ),
]
cur = src
for i, (old, new) in enumerate(transforms):
    n = cur.count(old)
    print(f"transform {i}: occurrences={n}")
    if n != 1:
        print("  !! anchor count != 1, skipping splice for this debug step")
        continue
    cur = cur.replace(old, new, 1)
    try:
        ast.parse(cur)
        print(f"  after transform {i}: PARSE OK")
    except SyntaxError as e:
        print(f"  after transform {i}: SYNTAX ERROR: {e}")
        lines = cur.splitlines()
        lo = max(0, e.lineno - 4)
        for j in range(lo, min(len(lines), e.lineno + 3)):
            print(f"  {j+1:4d}| {lines[j]}")
