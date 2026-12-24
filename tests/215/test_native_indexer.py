# SPDX-License-Identifier: Apache-2.0
"""Numerical check: Stage-1b native indexer routing vs Triton indexer on SM75.

Verifies:
  1. decode: wrapped qsa_select_paged_decode (native) == original (triton) block_indices
  2. routing actually fired (native entry invoked, not a silent fallback)
  3. bf16 cache bypasses native (capability/dtype gate)
  4. prefill: wrapped _prefill_logits (native) == original (triton) logits
"""

import os

os.environ.setdefault("QWEN4_QSA_FP16", "on")
os.environ.setdefault("QWEN4_QSA_NATIVE", "on")

import torch

torch.manual_seed(1)
dev = "cuda"
cap = torch.cuda.get_device_capability(0)
print(f"device cap: {cap} ({torch.cuda.get_device_name(0)})")
assert cap[0] == 7, "test expects an SM75 device"

import vllm.models.qwen4_exp.nvidia.ops.qsa_indexer as idx_mod
import qwen4_sm75_dflashvocatrimj.qsa_fp16 as t1
import qwen4_sm75_dflashvocatrimj.qsa_native_route as nr

assert t1.install_qsa_fp16(), "Tier 1 fp16 injection failed"
decode_triton = idx_mod.qsa_select_paged_decode  # pre-native function object
prefill_triton = idx_mod._prefill_logits

assert nr.install_qsa_native_route(), "native routing install failed"
# confirm indexer wrappers are among the installed patches
patched_attrs = {attr for (_m, attr, _o) in nr._UNINSTALL}
print("patched attrs:", sorted(patched_attrs))
assert "_prefill_logits" in patched_attrs and "qsa_select_paged_decode" in patched_attrs

# ---- routing instrumentation: count native entry calls -------------------------
import flashinfer

_calls = {"decode": 0, "prefill": 0}
_orig_decode_entry = flashinfer.qsa_paged_mqa_logits
_orig_prefill_entry = flashinfer.qsa_paged_mqa_prefill_logits


def _count_decode(*a, **k):
    _calls["decode"] += 1
    return _orig_decode_entry(*a, **k)


def _count_prefill(*a, **k):
    _calls["prefill"] += 1
    return _orig_prefill_entry(*a, **k)


flashinfer.qsa_paged_mqa_logits = _count_decode
flashinfer.qsa_paged_mqa_prefill_logits = _count_prefill

# ---- shared indexer shapes (match the real model: indexer_budget 2048 / CR 4 ->
# block_topk 512; persistent_topk only supports k=512/1024/2048) ---------------
HEADS, HEAD_DIM, PAGE_SIZE, TABLE_WIDTH, NUM_BLOCKS = 4, 128, 64, 16, 128
CR = 4
TOKEN_TOPK = 2048  # block_topk = 512
NUM_REQ = 2
COLUMNS = TABLE_WIDTH * PAGE_SIZE  # 1024 candidate compressed blocks


def _make_decode_inputs(seed):
    torch.manual_seed(seed)
    rows = NUM_REQ * 1  # decode_query_len = 1
    q = torch.randn(rows, HEADS, HEAD_DIM, dtype=torch.float16, device=dev)
    k = torch.randn(NUM_BLOCKS, PAGE_SIZE, 1, HEAD_DIM, dtype=torch.float16, device=dev)
    pt = torch.randint(0, NUM_BLOCKS, (NUM_REQ, TABLE_WIDTH), dtype=torch.int32, device=dev)
    vis = torch.full((rows,), COLUMNS, dtype=torch.int32, device=dev)
    return q, k, pt, vis


# ---- 1+2. decode block_indices equivalence + routing fired ----------------------
mismatches = 0
for seed in range(5):
    q, k, pt, vis = _make_decode_inputs(seed)
    bi_tri = torch.full((q.shape[0], TOKEN_TOPK // CR), -1, dtype=torch.int32, device=dev)
    bi_nat = torch.full((q.shape[0], TOKEN_TOPK // CR), -1, dtype=torch.int32, device=dev)
    decode_triton(q, k, pt, vis, TOKEN_TOPK, CR, 1, bi_tri)
    idx_mod.qsa_select_paged_decode(q, k, pt, vis, TOKEN_TOPK, CR, 1, bi_nat)
    # order-invariant equivalence: attention is invariant to the permutation of
    # selected blocks, so compare per-row selected-block SETS (diag proved order
    # differs between native and triton while sets match 512/512)
    set_ok = True
    for r in range(bi_tri.shape[0]):
        s_tri = set(bi_tri[r][bi_tri[r] >= 0].tolist())
        s_nat = set(bi_nat[r][bi_nat[r] >= 0].tolist())
        if s_tri != s_nat:
            set_ok = False
            print(f"  seed {seed} row {r}: set MISMATCH |tri|={len(s_tri)} |nat|={len(s_nat)} symdiff={len(s_tri ^ s_nat)}")
    if not set_ok:
        mismatches += 1
print(f"decode block_indices mismatches over 5 seeds: {mismatches}")
print(f"native decode entry calls: {_calls['decode']} (expect >0)")
assert _calls["decode"] > 0, "native decode routing did not fire"
assert mismatches == 0, "decode block_indices must match triton"

# ---- 3. bf16 cache bypasses native ----------------------------------------------
q_b = torch.randn(NUM_REQ, HEADS, HEAD_DIM, dtype=torch.bfloat16, device=dev)
k_b = torch.randn(NUM_BLOCKS, PAGE_SIZE, 1, HEAD_DIM, dtype=torch.bfloat16, device=dev)
pt_b = torch.randint(0, NUM_BLOCKS, (NUM_REQ, TABLE_WIDTH), dtype=torch.int32, device=dev)
vis_b = torch.full((NUM_REQ,), COLUMNS, dtype=torch.int32, device=dev)
assert nr._native_indexer_eligible(q_b, k_b) is False, "bf16 indexer must NOT be eligible on SM75"
bi_b1 = torch.full((NUM_REQ, TOKEN_TOPK // CR), -1, dtype=torch.int32, device=dev)
bi_b2 = torch.full((NUM_REQ, TOKEN_TOPK // CR), -1, dtype=torch.int32, device=dev)
calls_before = _calls["decode"]
idx_mod.qsa_select_paged_decode(q_b, k_b, pt_b, vis_b, TOKEN_TOPK, CR, 1, bi_b1)
assert _calls["decode"] == calls_before, "bf16 decode must bypass native"
decode_triton(q_b, k_b, pt_b, vis_b, TOKEN_TOPK, CR, 1, bi_b2)
# triton itself is order-nondeterministic across identical calls (verified:
# sets equal, order differs), so compare selected-block sets here too
assert set(bi_b1[0].tolist()) == set(bi_b2[0].tolist()), "bf16 wrapped==triton (no native)"
assert set(bi_b1[1].tolist()) == set(bi_b2[1].tolist()), "bf16 wrapped==triton (no native)"
print("bf16 decode correctly bypasses native")

# restore real entries only at the very end (instrumentation must stay live so the
# prefill routing check below can observe the native entry being invoked)

# ---- 4. prefill logits equivalence ----------------------------------------------
# 2 requests: 3 + 2 queries = 5 rows
q_start = torch.tensor([0, 3, 5], dtype=torch.int32, device=dev)
torch.manual_seed(7)
rows = 5
q_p = torch.randn(rows, HEADS, HEAD_DIM, dtype=torch.float16, device=dev)
k_p = torch.randn(NUM_BLOCKS, PAGE_SIZE, 1, HEAD_DIM, dtype=torch.float16, device=dev)
pt_p = torch.randint(0, NUM_BLOCKS, (NUM_REQ, TABLE_WIDTH), dtype=torch.int32, device=dev)
vis_p = torch.randint(1, COLUMNS + 1, (rows,), dtype=torch.int32, device=dev)
logits_width = COLUMNS
max_query_len = 3
num_queries = rows


def _fresh_ws():
    return torch.zeros(num_queries * logits_width + 16, dtype=torch.float32, device=dev)


logits_tri = prefill_triton(
    q_p, k_p, pt_p, q_start, vis_p, _fresh_ws(), max_query_len, logits_width, 0, num_queries
).clone()
logits_nat = idx_mod._prefill_logits(
    q_p, k_p, pt_p, q_start, vis_p, _fresh_ws(), max_query_len, logits_width, 0, num_queries
).clone()
d = (logits_nat - logits_tri).abs()
mask = vis_p.unsqueeze(1) > torch.arange(logits_width, device=dev).unsqueeze(0)
masked_diff = d[mask].max().item() if mask.any() else 0.0
print(f"prefill logits max|native-triton| (visible cols) = {masked_diff:.6f}")
print(f"prefill logits scale ref = {logits_tri[mask].abs().max().item():.4f}")
print(f"native prefill entry calls: {_calls['prefill']} (expect >0)")
assert _calls["prefill"] > 0, "native prefill routing did not fire"
assert masked_diff < 1e-3, "prefill native logits must match triton"

# restore real entries
flashinfer.qsa_paged_mqa_logits = _orig_decode_entry
flashinfer.qsa_paged_mqa_prefill_logits = _orig_prefill_entry

print("ALL NATIVE INDEXER CHECKS PASSED")