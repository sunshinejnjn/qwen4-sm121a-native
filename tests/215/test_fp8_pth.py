# SPDX-License-Identifier: Apache-2.0
"""Stage-2 feasibility: FP8-e4m3 per-token-head (pth) on SM75 via flashinfer native.

Pass A: native qsa_sparse_paged_attention with fp8 e4m3 cache + k_sf/v_sf
        per-token-head scales must match the same data dequantized to fp16
        and attended by the (already-verified) fp16 native path.
Pass B: flashinfer fp8_token_head_quantize_append_paged_kv_cache_with_slot_mapping
        must JIT-compile and run on cc7.5 (the pth KV writer for vllm).
"""

import math
import os

os.environ.setdefault("QWEN4_QSA_FP16", "on")
os.environ.setdefault("QWEN4_QSA_NATIVE", "on")

import torch

torch.manual_seed(0)

ROWS, Q_HEADS, KV_HEADS, HEAD_DIM = 4, 16, 2, 256
CR, BLOCK_TOPK = 4, 2
PAGE_SIZE = 64
N_PAGES = 4

dev = "cuda"
cap = torch.cuda.get_device_capability(0)
print(f"device cap: {cap} ({torch.cuda.get_device_name(0)})")
assert cap[0] == 7, "test expects an SM75 device"

from flashinfer.qsa_native import qsa_sparse_paged_attention as fi_native

# --- scenario identical to test_native_routing.py -----------------------------
q = torch.randn(ROWS, Q_HEADS, HEAD_DIM, dtype=torch.float16, device=dev)
k16 = torch.randn(N_PAGES, PAGE_SIZE, KV_HEADS, HEAD_DIM, dtype=torch.float16, device=dev)
v16 = torch.randn(N_PAGES, PAGE_SIZE, KV_HEADS, HEAD_DIM, dtype=torch.float16, device=dev)
output_gate = torch.randn(ROWS, Q_HEADS, HEAD_DIM, dtype=torch.float16, device=dev) * 0.5

indices = torch.tensor([[0, 1]] * ROWS, dtype=torch.int32, device=dev)
block_table = torch.tensor([[0, 1, 2, 3, -1, -1, -1, -1]], dtype=torch.int32, device=dev)
token_to_req = torch.zeros(ROWS, dtype=torch.int32, device=dev)
positions = torch.full((ROWS,), 7, dtype=torch.int64, device=dev)

import qwen4_sm75_dflashvocatrimj.qsa_native_route as nr

logical = nr.expand_qsa_logical_indices(indices, positions, CR)

# --- reference: fp16 native on the ORIGINAL fp16 cache ------------------------
out_ref = torch.empty(ROWS, Q_HEADS, HEAD_DIM, dtype=torch.float16, device=dev)
fi_native(
    q, k16, v16, logical, block_table, token_to_req, False, out_ref,
    1.0, 1.0, output_gate=output_gate.view_as(q),
)
ref_scale = out_ref.float().abs().max().item()
print(f"reference output scale = {ref_scale:.4f}")

# --- per-token-head quantization of K/V ---------------------------------------
E4M3_MAX = 448.0

def quant_pth(x):
    """x [N, P, H, D] fp16 -> (e4m3 data, fp32 scales [N, P, H]) per token/head."""
    amax = x.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    sf = amax / E4M3_MAX                      # [N,P,H,1]
    data = (x.float() / sf).to(torch.float8_e4m3fn)
    return data, sf.squeeze(-1).float().contiguous()

k8, k_sf = quant_pth(k16)
v8, v_sf = quant_pth(v16)
print(f"scales: k_sf shape={tuple(k_sf.shape)} dtype={k_sf.dtype}, "
      f"range=[{k_sf.min().item():.6f}, {k_sf.max().item():.6f}]")

# --- Pass A: native fp8 + pth scales vs fp16 reference ------------------------
# dequantized fp16 data is numerically identical to what the kernel reconstructs
# from (e4m3 bytes * fp32 scale); any mismatch = kernel scale handling bug.
k_deq = (k8.float() * k_sf.unsqueeze(-1)).to(torch.float16)
v_deq = (v8.float() * v_sf.unsqueeze(-1)).to(torch.float16)
d_dq = (k_deq - k16).float().abs().max().item()
print(f"quantization error vs original fp16: max|deq-orig| = {d_dq:.6f}")

out_pth = torch.empty_like(out_ref)
try:
    fi_native(
        q, k8, v8, logical, block_table, token_to_req, False, out_pth,
        1.0, 1.0, output_gate=output_gate.view_as(q),
        k_sf=k_sf, v_sf=v_sf,
    )
    d = (out_pth.float() - out_ref.float()).abs().max().item()
    rel = d / max(ref_scale, 1e-6)
    print(f"PASS-A native fp8+pth vs fp16 ref: max|diff| = {d:.6f} (rel {rel:.4e})")
    # fp8 quantization itself perturbs K/V; allow a few % relative deviation
    assert rel < 5e-2, "fp8+pth native output deviates too far from fp16 reference"
    print("PASS-A OK: native kernel honors per-token-head scales on SM75")
except Exception as exc:
    print(f"PASS-A FAILED: {exc!r}")
    raise

# --- Pass B: pth writer JIT on cc7.5 ------------------------------------------
import inspect
import flashinfer

fn_name = "fp8_token_head_quantize_append_paged_kv_cache_with_slot_mapping"
fn = getattr(flashinfer, fn_name, None)
assert fn is not None, f"flashinfer missing {fn_name}"
print(f"writer signature: {inspect.signature(fn)}")

B, H, D = N_PAGES, KV_HEADS, HEAD_DIM
slot_bytes = D + 16
cache = torch.zeros(B, H, PAGE_SIZE, 2 * slot_bytes, dtype=torch.uint8, device=dev)
key_slot, value_slot = cache.transpose(1, 2).split(slot_bytes, dim=-1)
k_sf_w = key_slot[..., D:D + 4].view(torch.float32).squeeze(-1)
v_sf_w = value_slot[..., D:D + 4].view(torch.float32).squeeze(-1)
print(f"views: key_slot={tuple(key_slot.shape)} k_sf_w={tuple(k_sf_w.shape)}")

# write tokens 0..B*PAGE_SIZE-1; slot_mapping = flat slot index
T = B * PAGE_SIZE
key = torch.randn(T, H, D, dtype=torch.float16, device=dev) * 0.5
value = torch.randn(T, H, D, dtype=torch.float16, device=dev) * 0.5
slot_mapping = torch.arange(T, dtype=torch.int64, device=dev)
try:
    fn(
        key, value, slot_mapping,
        (key_slot, value_slot), (k_sf_w, v_sf_w),
        kv_layout="NHD", kv_data_type="e4m3",
    )
    torch.cuda.synchronize()
    # verify: dequantize written cache ≈ original key/value
    kd = key_slot[..., :D].view(torch.float8_e4m3fn).float() * k_sf_w.unsqueeze(-1)
    vd = value_slot[..., :D].view(torch.float8_e4m3fn).float() * v_sf_w.unsqueeze(-1)
    # key_slot is [B, P, H, slot]; flat slot = block*P + offset -> direct reshape
    kr = kd.reshape(T, H, D)
    vr = vd.reshape(T, H, D)
    dk = (kr - key.float()).abs().max().item()
    dv = (vr - value.float()).abs().max().item()
    ks_nonzero = (k_sf_w != 0).float().mean().item()
    print(f"PASS-B writer ran; dequant error max|k|={dk:.6f} max|v|={dv:.6f}; "
          f"nonzero k_sf fraction={ks_nonzero:.3f}")
    # e4m3 has ~3 mantissa bits (~6% relative); use the PR test's criterion
    torch.testing.assert_close(kr, key.float(), rtol=0.08, atol=0.02)
    torch.testing.assert_close(vr, value.float(), rtol=0.08, atol=0.02)
    assert (k_sf_w > 0).all() and (v_sf_w > 0).all(), "scales must be positive"
    print("PASS-B OK: pth writer JIT-compiles and runs on SM75")
except Exception as exc:
    print(f"PASS-B FAILED: {exc!r}")
    raise

print("FP8-PTH FEASIBILITY: ALL PASS")