"""Verify qsa_fp16 anchors against the vLLM installed on THIS host (dev624/215).

Runs the real installer with QWEN4_QSA_FP16=on (skips the capability probe);
rc=True + the source attribute on an injected function proves every anchor
matched and everything compiled; rc=False means fail-closed rollback with a
named label. Also reports whether the host's vLLM already supports FP16 QSA
natively (in which case injection is correctly skipped).
"""
import importlib.util
import os
import sys

os.environ["QWEN4_QSA_FP16"] = "on"

MODULE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qsa_fp16_verify.py")
spec = importlib.util.spec_from_file_location("qsa_fp16_verify", MODULE_PATH)
qf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qf)

# Import order matters: nvidia/qsa.py <-> nvidia/model.py circular import
# resolves only when `model` is imported first.
from vllm.models.qwen4_exp.nvidia import model as _model_mod  # noqa: F401
from vllm.models.qwen4_exp.nvidia import qsa as qsa_mod
from vllm.models.qwen4_exp.nvidia.ops import qsa as ops_qsa
from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as ops_qsa_indexer

import torch

before_dtypes = list(qsa_mod.Qwen4ExpQSABackend.supported_dtypes)
native = torch.float16 in before_dtypes

rc = qf.install_qsa_fp16()
injected = hasattr(ops_qsa.qsa_sparse_paged_attention, "__qwen4_sm75_dflashvocatrimj_plugin_source__")
prefill_src = getattr(ops_qsa_indexer._prefill_logits, "__qwen4_sm75_dflashvocatrimj_plugin_source__", "")
prefill_clamped = "if has_small_shared_memory():" in prefill_src
after_dtypes = list(qsa_mod.Qwen4ExpQSABackend.supported_dtypes)

print(f"RESULT rc={rc} injected={injected} native_fp16_before={native}")
print(f"RESULT supported_dtypes before={before_dtypes} after={after_dtypes}")
print(f"RESULT prefill_logits_clamp_injected={prefill_clamped}")
if rc and not injected and not native:
    print("RESULT ANOMALY: rc=True but nothing injected and not native")
    sys.exit(2)
if rc and injected and not native and not prefill_clamped:
    print("RESULT ANOMALY: injection ran but _prefill_logits clamp missing")
    sys.exit(3)
sys.exit(0 if (rc and (injected or native)) else 1)
