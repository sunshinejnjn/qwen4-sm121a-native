# SPDX-License-Identifier: Apache-2.0
"""Decisive check: native vs triton block_indices select the same token SET after
expansion (attention is permutation-invariant over selected tokens), so the order
difference is harmless."""

import os

os.environ.setdefault("QWEN4_QSA_FP16", "on")
os.environ.setdefault("QWEN4_QSA_NATIVE", "on")

import torch

dev = "cuda"
import vllm.models.qwen4_exp.nvidia.ops.qsa_indexer as idx_mod
import qwen4_sm75_dflashvocatrimj.qsa_fp16 as t1
import qwen4_sm75_dflashvocatrimj.qsa_native_route as nr
from flashinfer import qsa_paged_mqa_logits

assert t1.install_qsa_fp16()
decode_triton = idx_mod.qsa_select_paged_decode

HEADS, HEAD_DIM, PAGE_SIZE, TABLE_WIDTH, NUM_BLOCKS = 4, 128, 64, 16, 128
CR, TOKEN_TOPK, NUM_REQ = 4, 2048, 2
COLUMNS = TABLE_WIDTH * PAGE_SIZE

all_sets_match = True
for seed in range(5):
    torch.manual_seed(seed)
    rows = NUM_REQ
    q = torch.randn(rows, HEADS, HEAD_DIM, dtype=torch.float16, device=dev)
    k = torch.randn(NUM_BLOCKS, PAGE_SIZE, 1, HEAD_DIM, dtype=torch.float16, device=dev)
    pt = torch.randint(0, NUM_BLOCKS, (NUM_REQ, TABLE_WIDTH), dtype=torch.int32, device=dev)
    vis = torch.full((rows,), COLUMNS, dtype=torch.int32, device=dev)
    bi_tri = torch.full((rows, TOKEN_TOPK // CR), -1, dtype=torch.int32, device=dev)
    bi_nat = torch.full((rows, TOKEN_TOPK // CR), -1, dtype=torch.int32, device=dev)
    decode_triton(q, k, pt, vis, TOKEN_TOPK, CR, 1, bi_tri)
    lb = torch.empty((rows, COLUMNS), dtype=torch.float32, device=dev)
    qsa_paged_mqa_logits(q, k, pt, vis, lb, 1)
    idx_mod._topk(
        lb, vis, TOKEN_TOPK, CR, bi_nat,
        torch.empty((idx_mod._TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=dev),
        "auto", prefill=False,
    )
    # block-set equality (order-independent)
    for r in range(rows):
        s_tri = set(bi_tri[r].tolist())
        s_nat = set(bi_nat[r].tolist())
        if s_tri != s_nat:
            all_sets_match = False
            print(f"seed {seed} row {r}: SET MISMATCH |diff|={len(s_tri ^ s_nat)}")
    # expanded token-set equality (what attention actually consumes)
    positions = torch.full((rows,), COLUMNS * CR - 1, dtype=torch.int64, device=dev)
    exp_tri = nr.expand_qsa_logical_indices(bi_tri, positions, CR)
    exp_nat = nr.expand_qsa_logical_indices(bi_nat, positions, CR)
    for r in range(rows):
        vc = int(exp_tri[r, -1].item())
        t_tri = sorted(exp_tri[r, :vc].tolist())
        t_nat = sorted(exp_nat[r, : int(exp_nat[r, -1].item())].tolist())
        if t_tri != t_nat:
            all_sets_match = False
            print(f"seed {seed} row {r}: EXPANDED TOKEN SET MISMATCH")

print("block/expanded token sets identical across 5 seeds:", all_sets_match)
assert all_sets_match, "native and triton must select the same token set"
print("ORDER-INVARIANCE CONFIRMED: decode routing is numerically correct")