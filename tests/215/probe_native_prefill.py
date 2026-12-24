# Probe: does flashinfer native qsa_sparse_paged_attention honor use_prefill_config,
# and can it attend a mixed/long-query (prefill-style) batch correctly?
import os
os.environ.setdefault("QWEN4_QSA_FP16", "on")
import inspect
import torch
torch.manual_seed(0)
dev = "cuda"
cap = torch.cuda.get_device_capability(0)
print("cap:", cap)
from flashinfer.qsa_native import qsa_sparse_paged_attention as fi_native
print("SIG:", inspect.signature(fi_native))
doc = (fi_native.__doc__ or "").strip()
print("DOC:", doc[:800] if doc else "(no docstring)")
