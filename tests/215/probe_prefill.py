"""On-device probe for the _prefill_logits smem clamp (QSA FP16 injection).

Run ON the target host, once per GPU type (needs a real GPU + the vllm venv):

    CUDA_VISIBLE_DEVICES=<2080Ti idx> /home/jnjn/vllm-new/bin/python3 probe_prefill.py
    CUDA_VISIBLE_DEVICES=<SM80+ idx>  /home/jnjn/vllm-new/bin/python3 probe_prefill.py

What it does:
1. Forces the FP16 QSA injection (QWEN4_QSA_FP16=on) into the installed vLLM.
2. Checks the clamp is present in the injected _prefill_logits source.
3. Reports has_small_shared_memory() for the visible device.
4. Launches the patched _prefill_logits with synthetic fp16 tensors on the
   real GPU (real indexer geometry: 4 heads x head_dim 128): catches triton
   OutOfResources if the tiles still do not fit, and compares the logits
   against a torch fp32 reference for numerical sanity.
5. Runs qsa_select_paged_prefill end-to-end (also exercises persistent_topk,
   which is the topk backend on pre-SM100 GPUs).

Exit code 0 = all good on this device.
"""
import os
import sys

os.environ["QWEN4_QSA_FP16"] = "on"

FAILS = []
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(name)
    if not cond:
        FAILS.append(name)
    print(("PASS " if cond else "FAIL ") + name + ((" | " + detail) if detail and not cond else ""))


# Import order matters: nvidia/qsa.py <-> nvidia/model.py circular import
# resolves only when `model` is imported first.
from vllm.models.qwen4_exp.nvidia import model as _model_mod  # noqa: F401
from vllm.models.qwen4_exp.nvidia.ops import qsa as ops_qsa
from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as ops_qsa_indexer

import torch

from qwen4_sm75_dflashvocatrimj.qsa_fp16 import install_qsa_fp16

rc = install_qsa_fp16()
check("injection installed (rc=True)", rc is True)

src = getattr(ops_qsa_indexer._prefill_logits, "__qwen4_sm75_dflashvocatrimj_plugin_source__", "")
check(
    "clamp present in injected _prefill_logits source",
    "if has_small_shared_memory():" in src and "TILE_R, BLOCK_N = 16, 32" in src,
)

dev = torch.cuda.current_device()
cap = torch.cuda.get_device_capability(dev)
gpu_name = torch.cuda.get_device_name(dev)
small_smem = ops_qsa.has_small_shared_memory()
print(f"INFO device={gpu_name} cc={cap[0]}.{cap[1]} has_small_shared_memory={small_smem}")

# --- synthetic tensors with the real indexer geometry -----------------------
torch.manual_seed(0)
HEADS, HEAD_DIM = 4, 128          # indexer_n_heads / indexer_head_dim
PAGE_SIZE = 64
MAX_PAGES = 64                    # num_columns = 4096
ROWS, NUM_REQS = 32, 2
LOGITS_WIDTH = 512                # <= num_columns; visible_blocks set to this
TOKEN_TOPK, COMPRESS_RATIO = 2048, 4
BLOCK_TOPK = TOKEN_TOPK // COMPRESS_RATIO  # 512

dtype = torch.float16             # matches --dtype float16 + auto KV cache
q = torch.randn(ROWS, HEADS, HEAD_DIM, dtype=dtype, device="cuda")
k_cache = torch.randn(MAX_PAGES, PAGE_SIZE, 1, HEAD_DIM, dtype=dtype, device="cuda")
page_table = torch.arange(MAX_PAGES, dtype=torch.int32, device="cuda").repeat(NUM_REQS, 1)
query_start_loc = torch.tensor([0, ROWS // 2, ROWS], dtype=torch.int32, device="cuda")
# visible == LOGITS_WIDTH so stored columns stay inside the [ROWS, LOGITS_WIDTH]
# view for BOTH tile configs (stock BLOCK_N=64 and clamped BLOCK_N=32).
visible_blocks = torch.full((ROWS,), LOGITS_WIDTH, dtype=torch.int32, device="cuda")
logits_workspace = torch.zeros(ROWS * LOGITS_WIDTH + 64, dtype=torch.float32, device="cuda")

# --- 1. patched _prefill_logits launches and is numerically correct ---------
try:
    logits = ops_qsa_indexer._prefill_logits(
        q,
        k_cache,
        page_table,
        query_start_loc,
        visible_blocks,
        logits_workspace,
        max_query_len=ROWS,
        logits_width=LOGITS_WIDTH,
        query_offset=0,
        num_queries=ROWS,
    )
    check("_prefill_logits launched (no OutOfResources)", True)
except Exception as exc:  # noqa: BLE001
    logits = None
    check("_prefill_logits launched (no OutOfResources)", False, repr(exc))

if logits is not None:
    K = k_cache.reshape(-1, HEAD_DIM)[:LOGITS_WIDTH].float()   # column c -> K[c]
    Qf = q.float()                                             # [ROWS, HEADS, DIM]
    # kernel: score[r, c] = sum_h max(0, sum_d K[c, d] * q[r, h, d])
    ref = torch.einsum("cd,rhd->rhc", K, Qf).clamp_min(0.0).sum(1)  # [ROWS, WIDTH]
    ok_finite = bool(torch.isfinite(logits).all())
    ok_close = bool(torch.allclose(logits.float(), ref, atol=1e-2, rtol=1e-2))
    check("logits all finite", ok_finite)
    check("logits match fp32 reference", ok_close,
          f"max_abs_err={(logits.float() - ref).abs().max().item():.3e}")

# --- 2. end-to-end qsa_select_paged_prefill (covers persistent_topk) ---------
block_indices = torch.full((ROWS, BLOCK_TOPK), -7, dtype=torch.int32, device="cuda")
try:
    ops_qsa_indexer.qsa_select_paged_prefill(
        q,
        k_cache,
        page_table,
        query_start_loc,
        visible_blocks,
        TOKEN_TOPK,
        COMPRESS_RATIO,
        ROWS,
        block_indices,
        2048,               # max_seq_len -> logits width 512 <= 4096 columns
        "auto",             # topk backend -> persistent_topk on pre-SM100
    )
    check("qsa_select_paged_prefill end-to-end (persistent_topk)", True)
    vals = block_indices.long()
    in_range = bool(((vals >= 0) & (vals < LOGITS_WIDTH)).all())
    # visible == block_topk here: every row should select all visible blocks
    full_cov = all(
        sorted(vals[r].tolist()) == list(range(LOGITS_WIDTH)) for r in range(ROWS)
    )
    check("selected block ids in range", in_range, f"min={vals.min().item()} max={vals.max().item()}")
    check("selection covers all visible blocks per row", full_cov,
          f"row0 sample={vals[0][:8].tolist()}")
except Exception as exc:  # noqa: BLE001
    check("qsa_select_paged_prefill end-to-end (persistent_topk)", False, repr(exc))

print(f"\n== probe on {gpu_name} (cc {cap[0]}.{cap[1]}, small_smem={small_smem}): "
      f"{len(RESULTS) - len(FAILS)}/{len(RESULTS)} passed ==")
sys.exit(1 if FAILS else 0)