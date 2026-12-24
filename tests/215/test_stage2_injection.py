# SPDX-License-Identifier: Apache-2.0
"""Stage-2 injection test: FP8 per-token-head (pth) KV cache stacked on Tier 1.

Runs on an SM75 device (215 GPU2). Forces Tier 1 + Stage 2 injection (env=on), then
verifies the spliced code through real post-injection paths:

  S1  install succeeds (anchors matched; not rolled back) for BOTH tiers.
  S2  structural: backend dtype list / supports_per_head_quant_scales / customize_spec;
      Impl("fp8_per_token_head") -> is_pth, cache_head_size=head_dim+16; head_dim!=256
      and index_group!=None raise; Attention.__init__ accepts pth cache dtype.
  S3  do_kv_cache_update writer round-trip (spliced pth writer branch): dequantized
      cache ~= original K/V (rtol=0.08 / atol=0.02), scales positive.
  S4  attend_paged reader (spliced pth branch -> pth_attend -> flashinfer native):
      output ~= fp16 native reference on the original K/V (relative < 5e-2).

Exit code 0 = all pass.
"""
import os
import sys

os.environ["QWEN4_QSA_FP16"] = "on"
os.environ["QWEN4_QSA_NATIVE"] = "on"
os.environ["QWEN4_QSA_PTH"] = "on"

import torch  # noqa: E402

torch.manual_seed(0)

FAILURES = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    if not cond:
        FAILURES.append(name)
    print(f"[{status}] {name}" + (f" :: {detail}" if detail else ""))


dev = "cuda"
cap = torch.cuda.get_device_capability(0)
print(f"device cap: {cap} ({torch.cuda.get_device_name(0)})")
assert cap[0] == 7, "this test expects an SM75 device"

# --- install both tiers -------------------------------------------------------
import qwen4_sm75_dflashvocatrimj.qsa_fp16 as fp16mod  # noqa: E402
import qwen4_sm75_dflashvocatrimj.qsa_fp8_pth as pthmod  # noqa: E402

fp16_ok = fp16mod.install_qsa_fp16()
pth_ok = pthmod.install_qsa_fp8_pth()
check("S1a Tier1 install_qsa_fp16 -> True", fp16_ok is True and fp16mod._INSTALLED)
check("S1b Stage2 install_qsa_fp8_pth -> True", pth_ok is True and pthmod._INSTALLED)
if FAILURES:
    print("\nINSTALL FAILED; aborting further checks.")
    print("FAILURES:", FAILURES)
    sys.exit(1)

from vllm.models.qwen4_exp.nvidia import model as _model_mod  # noqa: F401,E402
from vllm.models.qwen4_exp.nvidia import qsa as qsa_mod  # noqa: E402
from vllm.models.qwen4_exp.nvidia.ops import qsa as ops_qsa_mod  # noqa: E402
from vllm.models.qwen4_exp.nvidia.qsa_metadata import QSAPagedRows  # noqa: E402

Backend = qsa_mod.Qwen4ExpQSABackend
Impl = qsa_mod.Qwen4ExpQSAImpl

# --- S2 structural ------------------------------------------------------------
check(
    "S2a backend supports fp8_per_token_head",
    "fp8_per_token_head" in Backend.supported_kv_cache_dtypes,
    str(Backend.supported_kv_cache_dtypes),
)
check("S2b backend.supports_per_head_quant_scales() True", Backend.supports_per_head_quant_scales() is True)
check("S2c ops.qsa has cache_views helper", hasattr(ops_qsa_mod, "fp8_per_token_head_cache_views"))
check("S2d qsa_mod has _qdf_pth_attend", hasattr(qsa_mod, "_qdf_pth_attend"))

# customize_spec fills state_content_bytes for a pth spec
from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode  # noqa: E402

_spec = AttentionSpec(
    block_size=64, num_kv_heads=2, head_size=256, head_size_v=256,
    dtype=torch.uint8, kv_quant_mode=KVQuantMode.FP8_PER_TOKEN_HEAD,
    cache_role=None, state_content_bytes=None,
)
_custom = Backend.customize_spec(_spec)
check(
    "S2e customize_spec fills state_content_bytes=544",
    _custom.state_content_bytes == 544,
    f"got {_custom.state_content_bytes}",
)

# Impl pth construction
_impl = Impl(num_heads=16, head_size=256, scale=256**-0.5, num_kv_heads=2, kv_cache_dtype="fp8_per_token_head")
check("S2f Impl is_pth True", _impl.is_pth is True)
check("S2g Impl cache_head_size == 272", _impl.cache_head_size == 272, f"got {_impl.cache_head_size}")
check("S2h Impl is_nvfp4 False", _impl.is_nvfp4 is False)

try:
    Impl(num_heads=16, head_size=128, scale=0.0, num_kv_heads=2, kv_cache_dtype="fp8_per_token_head")
    check("S2i Impl head_dim!=256 raises", False, "no raise")
except NotImplementedError as e:
    check("S2i Impl head_dim!=256 raises", "head_dim=256" in str(e), str(e))


class _FakeIndexGroup:
    cache = lambda self, i: None


try:
    Impl(num_heads=16, head_size=256, scale=0.0, num_kv_heads=2,
         kv_cache_dtype="fp8_per_token_head", index_group=_FakeIndexGroup())
    check("S2j Impl pth+index_group raises", False, "no raise")
except NotImplementedError as e:
    check("S2j Impl pth+index_group raises", "HiSparse" in str(e), str(e))

# fp16 Impl still works (Tier 1 unaffected by Stage 2 stacking)
_impl16 = Impl(num_heads=16, head_size=256, scale=0.0, num_kv_heads=2, kv_cache_dtype="float16")
check("S2k Impl float16 still constructs (is_pth False)", _impl16.is_pth is False and _impl16.cache_head_size == 256)

print("\n--- structural checks done ---\n")

# --- S3 writer round-trip -----------------------------------------------------
N_PAGES, PAGE_SIZE, KV_HEADS, HEAD_DIM = 4, 64, 2, 256
SLOT_BYTES = HEAD_DIM + 16
T = N_PAGES * PAGE_SIZE

kv_cache = torch.zeros(N_PAGES, KV_HEADS, PAGE_SIZE, 2 * SLOT_BYTES, dtype=torch.uint8, device=dev)
key = torch.randn(T, KV_HEADS, HEAD_DIM, dtype=torch.float16, device=dev) * 0.5
value = torch.randn(T, KV_HEADS, HEAD_DIM, dtype=torch.float16, device=dev) * 0.5
slot_mapping = torch.arange(T, dtype=torch.int64, device=dev)


class _WriterLayer:
    _k_scale = torch.tensor(1.0, device=dev)
    _v_scale = torch.tensor(1.0, device=dev)


_impl.do_kv_cache_update(_WriterLayer(), key, value, kv_cache, slot_mapping)
torch.cuda.synchronize()

key_slot, value_slot, k_sf, v_sf = ops_qsa_mod.fp8_per_token_head_cache_views(kv_cache, HEAD_DIM)
kd = key_slot[..., :HEAD_DIM].view(torch.float8_e4m3fn).float() * k_sf.unsqueeze(-1)
vd = value_slot[..., :HEAD_DIM].view(torch.float8_e4m3fn).float() * v_sf.unsqueeze(-1)
kr = kd.reshape(T, KV_HEADS, HEAD_DIM)
vr = vd.reshape(T, KV_HEADS, HEAD_DIM)
try:
    torch.testing.assert_close(kr, key.float(), rtol=0.08, atol=0.02)
    torch.testing.assert_close(vr, value.float(), rtol=0.08, atol=0.02)
    check("S3a writer round-trip K/V within rtol=0.08/atol=0.02", True)
except AssertionError as e:
    check("S3a writer round-trip K/V", False, str(e).splitlines()[0])
check("S3b writer scales all positive", bool((k_sf > 0).all() and (v_sf > 0).all()))

print("\n--- writer check done ---\n")

# --- S4 reader vs fp16 reference ---------------------------------------------
from flashinfer.qsa_native import qsa_sparse_paged_attention as fi_native  # noqa: E402
import qwen4_sm75_dflashvocatrimj.qsa_native_route as nr  # noqa: E402

ROWS, Q_HEADS = 4, 16
CR = 4

# original fp16 K/V in native layout [N_PAGES, PAGE_SIZE, KV_HEADS, HEAD_DIM]
k16 = torch.randn(N_PAGES, PAGE_SIZE, KV_HEADS, HEAD_DIM, dtype=torch.float16, device=dev) * 0.5
v16 = torch.randn(N_PAGES, PAGE_SIZE, KV_HEADS, HEAD_DIM, dtype=torch.float16, device=dev) * 0.5

query = torch.randn(ROWS, Q_HEADS, HEAD_DIM, dtype=torch.float16, device=dev)
output_gate = torch.randn(ROWS, Q_HEADS, HEAD_DIM, dtype=torch.float16, device=dev) * 0.5
block_indices = torch.tensor([[0, 1]] * ROWS, dtype=torch.int32, device=dev)  # block_topk=2
block_table = torch.tensor([[0, 1, 2, 3, -1, -1, -1, -1]], dtype=torch.int32, device=dev)
token_to_req = torch.zeros(ROWS, dtype=torch.int32, device=dev)
positions = torch.full((ROWS,), 7, dtype=torch.int64, device=dev)

logical = nr.expand_qsa_logical_indices(block_indices, positions, CR)

# reference: fp16 native on the ORIGINAL fp16 K/V
out_ref = torch.empty(ROWS, Q_HEADS, HEAD_DIM, dtype=torch.float16, device=dev)
fi_native(query, k16, v16, logical, block_table, token_to_req, False, out_ref, 1.0, 1.0,
          output_gate=output_gate.view_as(query))
ref_scale = out_ref.float().abs().max().item()

# build a pth cache encoding k16/v16 via the SAME views helper the impl uses
pth_cache = torch.zeros(N_PAGES, KV_HEADS, PAGE_SIZE, 2 * SLOT_BYTES, dtype=torch.uint8, device=dev)
ks, vs, k_sfw, v_sfw = ops_qsa_mod.fp8_per_token_head_cache_views(pth_cache, HEAD_DIM)
E4M3_MAX = 448.0


def _quant(x):  # x [N,P,H,D] -> (e4m3 data same-shape view target, fp32 scales [N,P,H])
    amax = x.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    sf = amax / E4M3_MAX
    data = (x.float() / sf).to(torch.float8_e4m3fn)
    return data, sf.squeeze(-1).float().contiguous()


k_data, k_sc = _quant(k16)
v_data, v_sc = _quant(v16)
ks[..., :HEAD_DIM].view(torch.float8_e4m3fn).copy_(k_data)
vs[..., :HEAD_DIM].view(torch.float8_e4m3fn).copy_(v_data)
k_sfw.copy_(k_sc)
v_sfw.copy_(v_sc)

# call the SPLICED attend_paged pth branch
out_pth = torch.empty_like(out_ref)


class _ReaderIndexer:
    compress_ratio = CR


class _ReaderLayer:
    indexer = _ReaderIndexer()
    q_dtype = torch.float16


rows = QSAPagedRows(query, block_indices, positions, token_to_req, out_pth, output_gate)
_impl.attend_paged(_ReaderLayer(), rows, pth_cache, None, use_prefill_config=False, block_table=block_table)
torch.cuda.synchronize()

d = (out_pth.float() - out_ref.float()).abs().max().item()
rel = d / max(ref_scale, 1e-6)
check("S4a attend_paged reader vs fp16 ref rel < 5e-2", rel < 5e-2, f"max|diff|={d:.6f} rel={rel:.4e} ref_scale={ref_scale:.4f}")

# sanity: output_gate was applied (nonzero output)
check("S4b reader output non-trivial", out_pth.float().abs().max().item() > 0)

print("\n" + "=" * 60)
if FAILURES:
    print(f"STAGE-2 INJECTION TEST: {len(FAILURES)} FAILURE(S): {FAILURES}")
    sys.exit(1)
print("STAGE-2 INJECTION TEST: ALL PASS")
sys.exit(0)
