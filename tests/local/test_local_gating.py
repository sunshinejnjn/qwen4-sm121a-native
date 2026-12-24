# Local (SM121a / GB10) gating test: the QSA plugin + flashinfer vendor patch
# must be a no-op on SM80+ hardware. Exit 0 = all pass.
import os
import sys

# Default env (auto gates) -- exactly what a stock service process gets.
for v in ("QWEN4_QSA_FP16", "QWEN4_QSA_NATIVE", "QWEN4_QSA_PTH"):
    os.environ.pop(v, None)

import torch  # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    if not cond:
        FAILURES.append(name)
    print(f"[{status}] {name}" + (f" :: {detail}" if detail else ""))


cap = torch.cuda.get_device_capability(0)
check("device is SM121a-class (major >= 8)", cap[0] >= 8, f"cap={cap} {torch.cuda.get_device_name(0)}")

# --- flashinfer vendor patch: import + arch gates ----------------------------
import flashinfer  # noqa: E402
from flashinfer.jit.qsa_native import qsa_native_arch_supported  # noqa: E402

check("flashinfer imports OK", True, f"ver={flashinfer.__version__}")
check("native arch supported (7,5)", qsa_native_arch_supported(7, 5) is True)
check("native arch supported (8,9)", qsa_native_arch_supported(8, 9) is True)
check("native arch NOT supported on this device", qsa_native_arch_supported(*cap) is False,
      f"cap={cap}")
import inspect  # noqa: E402
from flashinfer import sparse as _sparse  # noqa: E402

check("dispatch stats present (module-level)",
      isinstance(getattr(_sparse, "qsa_sparse_paged_attention_dispatch_stats", None), dict))

# native eligibility on THIS device must be False for fp16 forms (arch gate)
_q = torch.randn(4, 16, 256, dtype=torch.float16, device="cuda")
_kc = torch.zeros(2, 4, 64, 256, dtype=torch.float16, device="cuda")
_gate = torch.randn(4, 16, 256, dtype=torch.float16, device="cuda")
check("_qsa_native_eligible False on SM121a (fp16)",
      _sparse._qsa_native_eligible(_q, _kc, _gate) is False)

# --- plugin gating: auto must NOT inject on SM80+ ----------------------------
from vllm.models.qwen4_exp.nvidia import model as _m  # noqa: F401,E402
from vllm.models.qwen4_exp.nvidia import qsa as qsa_mod  # noqa: E402
import qwen4_sm75_dflashvocatrimj.qsa_fp16 as fp16mod  # noqa: E402
import qwen4_sm75_dflashvocatrimj.qsa_native_route as nrmod  # noqa: E402
import qwen4_sm75_dflashvocatrimj.qsa_fp8_pth as pthmod  # noqa: E402

r1 = fp16mod.install_qsa_fp16()
check("fp16 auto install -> True (healthy; no injection needed)", r1 is True and not fp16mod._INSTALLED)
r2 = nrmod.install_qsa_native_route()
check("native_route auto install -> False (no injection)", r2 is False and not nrmod._INSTALLED)
r3 = pthmod.install_qsa_fp8_pth()
check("fp8_pth auto install -> False (Tier1 absent)", r3 is False and not pthmod._INSTALLED)

# stock classes must carry no plugin markers
src_attn = inspect.getsource(qsa_mod.Qwen4ExpQSAAttention)
src_impl = inspect.getsource(qsa_mod.Qwen4ExpQSAImpl)
check("Attention source has no plugin marker", "[qwen4-sm75-dflashvocatrimj-plugin]" not in src_attn)
check("Impl source has no plugin marker", "[qwen4-sm75-dflashvocatrimj-plugin]" not in src_impl)
check("supported_dtypes unchanged (bf16 only)",
      torch.bfloat16 in qsa_mod.Qwen4ExpQSABackend.supported_dtypes
      and torch.float16 not in qsa_mod.Qwen4ExpQSABackend.supported_dtypes,
      str(qsa_mod.Qwen4ExpQSABackend.supported_dtypes))
check("backend dtype list has no pth",
      "fp8_per_token_head" not in qsa_mod.Qwen4ExpQSABackend.supported_kv_cache_dtypes)

# idempotence: second call still no-op
check("fp16 install idempotent no-op", fp16mod.install_qsa_fp16() is True and not fp16mod._INSTALLED)

print("\n" + "=" * 60)
if FAILURES:
    print(f"LOCAL GATING TEST: {len(FAILURES)} FAILURE(S): {FAILURES}")
    sys.exit(1)
print("LOCAL GATING TEST: ALL PASS (no injection on SM121a)")
sys.exit(0)
