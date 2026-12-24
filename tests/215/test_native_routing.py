# SPDX-License-Identifier: Apache-2.0
"""Numerical check: Stage-1a native routing vs Tier-1 triton path on identical input.

Runs on an SM75 GPU (cc7.5): Tier 1 (QWEN4_QSA_FP16=on) makes the triton path accept
fp16; the native wrapper (QWEN4_QSA_NATIVE=on) routes eligible fp16 calls to
flashinfer.qsa_native. Both must attend the same logical tokens -> outputs match.
Also checks: bf16 calls bypass native (capability gate), wrapper==direct native,
and logical_indices layout matches the documented [rows, width+1] + valid-count form.
"""

import math
import os

os.environ.setdefault("QWEN4_QSA_FP16", "on")
os.environ.setdefault("QWEN4_QSA_NATIVE", "on")

import torch

torch.manual_seed(0)

# --- scenario: 4 decode rows, 1 request, compress_ratio=4, BLOCK_TOPK=2 ---------
ROWS, Q_HEADS, KV_HEADS, HEAD_DIM = 4, 16, 2, 256
CR, BLOCK_TOPK = 4, 2
PAGE_SIZE = 64
N_PAGES = 4

dev = "cuda"
cap = torch.cuda.get_device_capability(0)
print(f"device cap: {cap} ({torch.cuda.get_device_name(0)})")
assert cap[0] == 7, "test expects an SM75 device for native routing"

q = torch.randn(ROWS, Q_HEADS, HEAD_DIM, dtype=torch.float16, device=dev)
k_cache = torch.randn(N_PAGES, PAGE_SIZE, KV_HEADS, HEAD_DIM, dtype=torch.float16, device=dev)
v_cache = torch.randn(N_PAGES, PAGE_SIZE, KV_HEADS, HEAD_DIM, dtype=torch.float16, device=dev)
output_gate = torch.randn(ROWS, Q_HEADS, HEAD_DIM, dtype=torch.float16, device=dev) * 0.5

# every row selects compressed blocks [0, 1] -> logical tokens 0..7 (no tail at pos 7)
indices = torch.tensor([[0, 1]] * ROWS, dtype=torch.int32, device=dev)
# one request; page 0 holds physical page 0..; width padded with -1
block_table = torch.tensor([[0, 1, 2, 3, -1, -1, -1, -1]], dtype=torch.int32, device=dev)
token_to_req = torch.zeros(ROWS, dtype=torch.int32, device=dev)
positions = torch.full((ROWS,), 7, dtype=torch.int64, device=dev)
out = torch.empty(ROWS, Q_HEADS, HEAD_DIM, dtype=torch.float16, device=dev)

import vllm.models.qwen4_exp.nvidia.ops.qsa as ops_qsa
import qwen4_sm75_dflashvocatrimj.qsa_fp16 as t1
import qwen4_sm75_dflashvocatrimj.qsa_native_route as nr

assert t1.install_qsa_fp16(), "Tier 1 fp16 injection failed"
triton_ref = ops_qsa.qsa_sparse_paged_attention  # pre-native-injection function object

# --- 1. triton reference (Tier 1 fp16 path) --------------------------------------
out_t = out.clone()
triton_ref(
    q, k_cache, v_cache, indices, block_table, token_to_req, False, out_t,
    output_gate=output_gate, positions=positions, compress_ratio=CR,
)

# --- 2. direct native call --------------------------------------------------------
from flashinfer.qsa_native import qsa_sparse_paged_attention as fi_native

logical = nr.expand_qsa_logical_indices(indices, positions, CR)
print("logical_indices:", logical.tolist())
# expected: row = [0,1,2,3, 4,5,6,7, tail(-?)] width=BLOCK_TOPK*CR+CR-1=11, +1 count col
assert logical.shape == (ROWS, BLOCK_TOPK * CR + CR), logical.shape
assert logical.dtype == torch.int32
assert (logical[:, -1] == BLOCK_TOPK * CR).all(), "valid counts must be 8"
assert (logical[:, :8] == torch.arange(8, device=dev, dtype=torch.int32)).all()

head_dim = HEAD_DIM
softmax_scale = head_dim**-0.5
out_n = torch.empty_like(out)
fi_native(
    q, k_cache, v_cache, logical, block_table, token_to_req, False, out_n,
    softmax_scale * math.sqrt(head_dim), 1.0,
    output_gate=output_gate.view_as(q),
)

# --- 3. wrapper end-to-end (installed on top of Tier 1) ---------------------------
assert nr.install_qsa_native_route(), "native routing install failed"
wrapped = ops_qsa.qsa_sparse_paged_attention
assert wrapped is not triton_ref

out_w = torch.empty_like(out)
wrapped(
    q, k_cache, v_cache, indices, block_table, token_to_req, False, out_w,
    output_gate=output_gate, positions=positions, compress_ratio=CR,
)

d_wt = (out_w.float() - out_t.float()).abs().max().item()
d_wn = (out_w.float() - out_n.float()).abs().max().item()
d_nt = (out_n.float() - out_t.float()).abs().max().item()
print(f"max|wrapper-triton|   = {d_wt:.6f}")
print(f"max|wrapper-native|   = {d_wn:.6f}")
print(f"max|native-triton|    = {d_nt:.6f}")
scale = out_t.float().abs().max().item()
print(f"output scale ref      = {scale:.4f}")
assert d_wn < 1e-3, "wrapper must equal direct native"
assert d_nt < 2e-2 * max(scale, 1e-6) + 1e-3, "native must match triton numerically"

# --- 4. bf16 call must bypass native (capability gate) ----------------------------
qb = q.to(torch.bfloat16)
kb = k_cache.to(torch.bfloat16)
vb = v_cache.to(torch.bfloat16)
gb = output_gate.to(torch.bfloat16)
ob = torch.empty_like(qb)
wrapped(
    qb, kb, vb, indices, block_table, token_to_req, False, ob,
    output_gate=gb, positions=positions, compress_ratio=CR,
)
ob_ref = torch.empty_like(qb)
triton_ref(
    qb, kb, vb, indices, block_table, token_to_req, False, ob_ref,
    output_gate=gb, positions=positions, compress_ratio=CR,
)
d_b = (ob.float() - ob_ref.float()).abs().max().item()
print(f"max|wrapper(bf16)-triton(bf16)| = {d_b:.6f} (expect ~0: no native routing)")
assert d_b == 0.0 or d_b < 1e-3, "bf16 must take the triton path"

# --- 5. uninstall restores original ------------------------------------------------
assert nr.uninstall_qsa_native_route()
assert ops_qsa.qsa_sparse_paged_attention is triton_ref

print("ALL NATIVE ROUTING CHECKS PASSED")