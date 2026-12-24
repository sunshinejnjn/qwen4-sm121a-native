import os
os.environ["QWEN4_QSA_FP16"] = "on"
os.environ["QWEN4_QSA_NATIVE"] = "on"
os.environ["QWEN4_QSA_PTH"] = "off"
import qwen4_sm75_dflashvocatrimj.qsa_fp16 as fp16mod
fp16mod.install_qsa_fp16()
from vllm.models.qwen4_exp.nvidia import qsa as qsa_mod
fn = qsa_mod.Qwen4ExpQSAAttention.__dict__["__init__"]
src = fn.__qwen4_sm75_dflashvocatrimj_plugin_source__
print("stash present:", src is not None, "len:", len(src) if src else 0)
import ast
try:
    ast.parse(src)
    print("TIER1 STASH PARSES OK")
except SyntaxError as e:
    print("TIER1 STASH SYNTAX ERROR:", e)
    lines = src.splitlines()
    lo = max(0, e.lineno - 6)
    for i in range(lo, min(len(lines), e.lineno + 4)):
        print(f"{i+1:4d}| {lines[i]}")
