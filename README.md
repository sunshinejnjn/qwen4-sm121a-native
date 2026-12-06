---
license: apache-2.0
tags:
- nvfp4
- qwen4
- dgx-spark
- gb10
- sm121a
- vllm
- flashinfer
- kv-cache
---
# Qwen4 NVFP4 KV on DGX Spark / GB10 — native vLLM enablement

> Canonical source: <https://github.com/sunshinejnjn/qwen4-sm121a-native> (this HuggingFace repo is a mirror).

Full write-up of how we enabled the NVFP4 KV cache for Qwen4-35B-A3B (QSA attention)
on an NVIDIA DGX Spark (GB10, compute capability 12.1 / SM121a) using a **native**
vLLM + FlashInfer installation — no Docker, no patched wheel.

Date: 2026-12-06. Hardware: DGX Spark (GB10). vLLM `0.35.0rc1.dev318+g281bfa5e3`,
FlashInfer `0.7.6.post1`, CUDA toolkit 13.5, systemd service `vllm-qwen4.service`.

## Background

The repo [MhaWay/Qwen4-Hybrid-Spark](https://github.com/MhaWay/Qwen4-Hybrid-Spark)
packages a working NVFP4-KV + DFlash2 configuration for GB10, but distributes it as a
Docker image with two patches. We wanted the same on our native venv (`~/vllm`).

Two separate gaps had to be closed:

1. **FlashInfer side** — the experimental `cake_qsa_nvfp4` module (NVFP4 QSA sparse
   attention kernels) did not register compute capability `(12, 1)` / `sm_121a`, even
   though the local CUDA compiler supports `sm_121a` natively.
2. **vLLM side** — native vLLM (unlike the repo's patched Docker image) hard-gates
   QSA NVFP4 to compute-capability major 8/9/10 and routes NVFP4 QSA attention to
   FlashInfer's *default* kernel, which itself rejects major > 9. On GB10 the service
   crashed at model load: `NotImplementedError: QSA NVFP4 is not supported on
   DeviceCapability(major=12, minor=1)`.

## What was done

### Step 1 — Restore missing CUDA sources (FlashInfer wheel gap)

The flashinfer wheel ships `flashinfer/experimental/cake_qsa_nvfp4/` **without** the
`csrc/` CUDA sources (the Docker image has them; the native wheel does not). Without
them the JIT path and the patch script both fail.

Restored 14 `.cu` files + `cake_ffi_checks.h` from upstream flashinfer tag
`v0.7.6.post1`. **Every file's SHA-256 was verified against the digests declared in
the wheel's own `build.json`** (8/8 exact matches for the sm_120a libraries; all
files fetched). Sources now live at
`~/vllm/lib/python3.12/site-packages/flashinfer/experimental/cake_qsa_nvfp4/csrc/`.

### Step 2 — Apply the SM121a patch (upstream repo's `patch_sm121.py`)

The repo's patch is plain, fail-closed Python (anchor checks, source SHA-256
verification, idempotent) — nothing Docker-specific. Applied to the venv tree:

- `cake_jit.py`: `(12, 1) -> "sm_121a"` in `ARCH_BY_CAPABILITY`; extended `ARCHES`,
  `DECODE_THREADS`, `DECODE_CTAS_PER_SM`, `DECODE_FUSED_CTAS_PER_SM`, arch lists and
  the `long_stream` strategy selection.
- `build.json`: 4 new native libraries (decode, decode_whole_tile, decode_coop,
  merge) with `-gencode=arch=compute_121a,code=sm_121a`, `min_cuda=12.9`, distinct
  `closure_sha256` JIT cache ids. Native gencode — no SM120a masquerade.

Result: `--check-only` passes 8/8 verification checks.

### Step 3 — JIT smoke test

All 4 `sm_121a` modules compile (~50 s total) with the local CUDA 13.5 toolkit and
load at runtime (`build_cuda_version() == 13050`). Compiled artifacts cached under
`~/.cache/flashinfer/0.7.6.post1/121a/cached_ops/`.

### Step 4 — Patch the two vLLM capability gates (our contribution)

The repo never needed this because their Docker image runs a pre-patched vLLM. On
native vLLM, `--kv-cache-dtype nvfp4` crashed at load. Two minimal edits
(both marked `[qwen4-spark-sm121a]`, originals + patched copies kept in
`vllm-gates/`):

1. `vllm/models/qwen4_exp/nvidia/qsa.py` (~line 450): allow SM12x in the capability
   gate — `cap.major not in (8, 9, 10)` → `(8, 9, 10, 12)`.
2. `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py` (~line 404): on SM12x route
   `qsa_sparse_paged_attention` to `backend="cake"` instead of `backend="default"`
   (the default kernel rejects major > 9; cake now has native sm_121a libraries).

Note the two `is_device_capability_family(100)` gates in `qsa.py` (PrimTS plan
allocation and PrimTS metadata build) were deliberately **not** changed: PrimTS
kernels are SM100-family-only (tcgen05); on GB10 they are correctly skipped and the
paged path (now routed to cake) is used instead.

### Step 5 — Flip the service

`/etc/systemd/system/vllm-qwen4.service`: `--kv-cache-dtype fp8` → `nvfp4`.
(One gotcha hit twice: the unit edit must be followed by `systemctl daemon-reload`
before restart, or the old unit is what runs.) Indexer KV stays `fp8` (matches the
repo's configuration). MTP speculative decoding (2 tokens, index sharing) untouched.

Restarted, verified: engine healthy, zero errors, smoke test OK, ~14.5 GiB KV cache,
full 1M context auto-fits.

## Repository contents

- `patches/patch_sm121.py` — upstream SM121a CAKE NVFP4 patch (from
  MhaWay/Qwen4-Hybrid-Spark, Apache-2.0; see `patches/UPSTREAM-PATCH-README.md`).
- `patches/fetch_dflash2_taps.sh` — pinned-commit fetcher for the DFlash2 taps
  patch (used since v0.2-dflash2).
- `patches/apply_dflash2_taps.py` — DFlash2 taps patch, adapted from
  **Preston Logan's** upstream
  ([prestonlogan/Qwen4-35B-Single-DGX-Spark](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark),
  pinned commit `2020f8c`; upstream carries no license, so the original is
  fetched at build time and only our adapted copy is shipped here). Local
  adaptations: auto-detects the vllm package path (override: `VLLM_SITE`);
  file-hash gates relaxed to notes, anchor checks remain fail-closed.
- `vllm-gates-dflash2/` — pre/post copies and diffs of the six DFlash2-touched
  vLLM files (tag `v0.2-dflash2`).
- `integration/` — reference copies: `setup_vllm.sh.reference` (auto-patch hook
  for the vllm upgrade script) and validated `vllm serve` recipes
  (`vllm-serve-recipe.sh` = MTP variant, `vllm-serve-recipe-dflash2.sh` =
  DFlash2 variant).
- `vllm-gates/*.orig` — pre-patch originals (vLLM `0.35.0rc1.dev318`,
  FlashInfer `0.7.6.post1`).
- `vllm-gates/*.patched` — post-patch copies of the two vLLM files.
- `docs/WALKTHROUGH.md` — the full step-by-step process write-up.
- `apply.sh` — one-command re-application procedure (see below).

## Re-applying after a vllm/flashinfer upgrade

Both the FlashInfer patch and the two vLLM gate edits live inside `site-packages`
and will be wiped by a package upgrade. Recovery procedure:

1. Reinstall/upgrade as usual.
2. Re-fetch the `csrc/` sources from the matching upstream flashinfer tag and
   verify SHA-256 against `build.json` (the wheel omits them).
3. Run `patches/patch_sm121.py --flashinfer-root <cake_qsa_nvfp4 dir>`
   (add `--check-only` to verify without modifying).
4. Re-apply the two vLLM gate edits (diffs in `vllm-gates/`).
5. JIT smoke test, then restart the service (with `daemon-reload`).

## Caveats

- The SM121a support is **experimental** (upstream repo language): not NVIDIA/
  FlashInfer certified; NVFP4 KV may lose accuracy without proper scaling. The
  repo measured Tool-Eval 92/100 with it, but we should watch output quality.
- Cake kernel results agree with the default implementation within test
  tolerances but are not bit-identical.
- The vLLM gate edits are candidates for an upstream PR (small, and useful to
  every GB10/SM12x user).

## License

Apache-2.0 (see `LICENSE` and `NOTICE`). The basic idea — native SM121a NVFP4
KV support via patched FlashInfer CAKE QSA kernels — comes from
[MhaWay/Qwen4-Hybrid-Spark](https://github.com/MhaWay/Qwen4-Hybrid-Spark)
(Apache-2.0). This repo's contribution is the port to a native vLLM
installation plus the two vLLM capability-gate edits.

## Credits

- [MhaWay/Qwen4-Hybrid-Spark](https://github.com/MhaWay/Qwen4-Hybrid-Spark) —
  the basic approach (native SM121a NVFP4 KV via patched FlashInfer CAKE QSA)
  and the `patch_sm121.py` script (Apache-2.0).
- FlashInfer team — kernels (Apache-2.0); `csrc` sources from tag `v0.7.6.post1`.
- vLLM project — engine (Apache-2.0).
- NVIDIA — GB10/SM121a platform.
