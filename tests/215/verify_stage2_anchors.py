# Verify every Stage-2 anchor appears exactly once in the live dev624 method
# source. Method sources are dedented -> body indent is 4 spaces (Tier 1 convention).
import inspect, textwrap, sys

FAIL = []
def chk(label, src, old, want=1):
    n = src.count(old)
    status = "OK " if n == want else "BAD"
    if n != want:
        FAIL.append(f"{label}: expected {want}, found {n}")
    print(f"[{status}] {label}: count={n}")

from vllm.models.qwen4_exp.nvidia import model as _qwen4_model_mod  # noqa: F401
from vllm.models.qwen4_exp.nvidia import qsa as qsa_mod

Impl = qsa_mod.Qwen4ExpQSAImpl
Attn = qsa_mod.Qwen4ExpQSAAttention
Backend = qsa_mod.Qwen4ExpQSABackend

def msrc(cls, name):
    return textwrap.dedent(inspect.getsource(cls.__dict__[name]))

# --- do_kv_cache_update ---
s = msrc(Impl, "do_kv_cache_update")
chk("do_kv_update docstring+split", s,
    '    """Scatter K/V using the same layout and scales as the fused writer."""\n'
    '    cache_head_size = self.cache_head_size\n')

# --- attend_paged ---
s = msrc(Impl, "attend_paged")
chk("attend_paged compress+nvfp4", s,
    '    compress_ratio = layer.indexer.compress_ratio\n'
    '    if self.is_nvfp4:\n')

# --- get_kv_cache_config (single-line fragment, indent-independent) ---
s = msrc(Attn, "get_kv_cache_config")
chk("get_kv_cfg state_content_bytes", s,
    '2 * self.impl.cache_head_size if self.impl.is_nvfp4 else None')

# --- Impl.__init__ ---
s = msrc(Impl, "__init__")
chk("Impl is_nvfp4 assign", s, '    self.is_nvfp4 = kv_cache_dtype == "nvfp4"\n')
chk("Impl cache_head_size", s,
    '    self.cache_head_size = (\n'
    '        nvfp4_kv_cache_full_dim(head_size) if self.is_nvfp4 else head_size\n'
    '    )\n')

# --- backend: are the hooks overridden on QSA itself, or just inherited? ---
print("backend.supported_kv_cache_dtypes =", Backend.supported_kv_cache_dtypes)
print("QSA.__dict__ has supports_per_head_quant_scales:",
      "supports_per_head_quant_scales" in Backend.__dict__)
print("QSA.__dict__ has customize_spec:", "customize_spec" in Backend.__dict__)
print("base supports_per_head_quant_scales():", Backend.supports_per_head_quant_scales())

# --- ops/qsa cache views ---
from vllm.models.qwen4_exp.nvidia.ops import qsa as ops_qsa
print("ops.qsa has fp8_per_token_head_cache_views:", hasattr(ops_qsa, "fp8_per_token_head_cache_views"))

# --- flashinfer ---
import flashinfer, inspect as I
print("pth writer present:", hasattr(flashinfer, "fp8_token_head_quantize_append_paged_kv_cache_with_slot_mapping"))
from flashinfer.qsa_native import qsa_sparse_paged_attention as fin
p = I.signature(fin).parameters
print("native has k_sf/v_sf:", "k_sf" in p and "v_sf" in p)

from vllm.v1.kv_cache_interface import KVQuantMode, get_kv_quant_mode
print("FP8_PER_TOKEN_HEAD:", int(KVQuantMode.FP8_PER_TOKEN_HEAD))

print()
if FAIL:
    print("ANCHOR FAILURES:")
    for f in FAIL: print("  -", f)
    sys.exit(1)
print("ALL STAGE-2 ANCHORS UNIQUE")
