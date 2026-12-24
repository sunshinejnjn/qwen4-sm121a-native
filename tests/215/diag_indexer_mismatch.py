# SPDX-License-Identifier: Apache-2.0
"""Diagnose decode block_indices mismatch: compare triton vs native logits directly."""

import os

os.environ.setdefault("QWEN4_QSA_FP16", "on")
os.environ.setdefault("QWEN4_QSA_NATIVE", "on")

import torch

dev = "cuda"
import vllm.models.qwen4_exp.nvidia.ops.qsa_indexer as idx_mod
import qwen4_sm75_dflashvocatrimj.qsa_fp16 as t1
import qwen4_sm75_dflashvocatrimj.qsa_native_route as nr

assert t1.install_qsa_fp16()
decode_triton = idx_mod.qsa_select_paged_decode

HEADS, HEAD_DIM, PAGE_SIZE, TABLE_WIDTH, NUM_BLOCKS = 4, 128, 64, 16, 128
CR, TOKEN_TOPK, NUM_REQ = 4, 2048, 2
COLUMNS = TABLE_WIDTH * PAGE_SIZE

torch.manual_seed(0)
rows = NUM_REQ
q = torch.randn(rows, HEADS, HEAD_DIM, dtype=torch.float16, device=dev)
k = torch.randn(NUM_BLOCKS, PAGE_SIZE, 1, HEAD_DIM, dtype=torch.float16, device=dev)
pt = torch.randint(0, NUM_BLOCKS, (NUM_REQ, TABLE_WIDTH), dtype=torch.int32, device=dev)
vis = torch.full((rows,), COLUMNS, dtype=torch.int32, device=dev)

# --- capture triton logits by wrapping _topk ---
captured = {}
orig_topk = idx_mod._topk


def _capture_topk(logits, *a, **kw):
    captured["logits"] = logits.clone()
    return orig_topk(logits, *a, **kw)


bi_tri = torch.full((rows, TOKEN_TOPK // CR), -1, dtype=torch.int32, device=dev)
idx_mod._topk = _capture_topk
decode_triton(q, k, pt, vis, TOKEN_TOPK, CR, 1, bi_tri)
idx_mod._topk = orig_topk
logits_tri = captured["logits"]

# --- native logits directly ---
from flashinfer import qsa_paged_mqa_logits

logits_nat = torch.empty((rows, COLUMNS), dtype=torch.float32, device=dev)
qsa_paged_mqa_logits(q, k, pt, vis, logits_nat, 1)

d = (logits_nat - logits_tri).abs()
print(f"logits max|nat-tri| = {d.max().item():.8f}")
print(f"logits mean|nat-tri| = {d.mean().item():.8f}")
print(f"logits tri range = [{logits_tri.min().item():.4f}, {logits_tri.max().item():.4f}]")
print(f"nonzero tri logits = {(logits_tri != 0).sum().item()} / {logits_tri.numel()}")

# --- selected sets ---
bi_nat = torch.full((rows, TOKEN_TOPK // CR), -1, dtype=torch.int32, device=dev)
# call native path directly (bypass wrapper to be sure)
columns = COLUMNS
logits_buf = torch.empty((rows, columns), dtype=torch.float32, device=dev)
qsa_paged_mqa_logits(q, k, pt, vis, logits_buf, 1)
idx_mod._topk(
    logits_buf, vis, TOKEN_TOPK, CR, bi_nat,
    torch.empty((idx_mod._TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=dev),
    "auto", prefill=False,
)
for r in range(rows):
    s_tri = set(bi_tri[r].tolist())
    s_nat = set(bi_nat[r].tolist())
    inter = len(s_tri & s_nat)
    print(f"row {r}: |tri|={len(s_tri)} |nat|={len(s_nat)} intersect={inter} "
          f"order_equal={torch.equal(bi_tri[r], bi_nat[r])}")
    # boundary tie analysis: sort tri logits desc, look at values around k=512
    vals, _ = torch.sort(logits_tri[r], descending=True)
    kk = TOKEN_TOPK // CR
    print(f"  tri logits around k boundary: [{vals[kk-3].item():.6f} .. {vals[kk+2].item():.6f}]")
    n_at_boundary = (vals == vals[kk]).sum().item()
    print(f"  ties at boundary value {vals[kk].item():.6f}: {n_at_boundary}")