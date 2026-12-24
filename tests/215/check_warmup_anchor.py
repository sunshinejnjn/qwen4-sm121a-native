import os
os.environ["QWEN4_QSA_FP16"] = "on"
os.environ["QWEN4_QSA_NATIVE"] = "on"
os.environ["QWEN4_QSA_PTH"] = "off"
import qwen4_sm75_dflashvocatrimj.qsa_fp16 as fp16mod
fp16mod.install_qsa_fp16()
from vllm.model_executor.warmup import qwen4_exp_qsa_warmup as wm
import inspect
fn = wm.qwen4_exp_qsa_triton_warmup
# can we getsource? (exec'd by Tier 1?)
try:
    s = inspect.getsource(fn)
    print("getsource OK (on-disk?)")
except (OSError, TypeError) as e:
    print("getsource FAILED:", type(e).__name__, e)
    gen = getattr(fn, "__qwen4_sm75_dflashvocatrimj_plugin_source__", None)
    print("stash present:", gen is not None, "len:", len(gen) if gen else 0)
    s = gen
anchor = "    owner = owners.get(False)\n    if owner is None:\n        return"
print("anchor count:", s.count(anchor))
# also check is_pth attr availability
from vllm.models.qwen4_exp.nvidia import qsa as qm
print("Impl has is_pth attr in __init__ source:", "is_pth" in inspect.getsource(qm.Qwen4ExpQSAImpl.__init__) if hasattr(qm.Qwen4ExpQSAImpl.__init__, '__code__') else "?")
