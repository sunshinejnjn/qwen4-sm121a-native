# Walkthrough — enabling Qwen4 NVFP4 KV cache on GB10 with native vLLM

Everything below happened on 2026-12-06 on a DGX Spark
(GB10, cc 12.1, CUDA 13.5, ARM64).

## 0. Starting state

- Service `vllm-qwen4.service` running `RadixArk/Qwen4-35B-A3B-NVFP4` with
  `--kv-cache-dtype fp8`, MTP speculative decoding (2 tokens), indexer KV fp8.
- venv `~/vllm`: vLLM `0.35.0rc1.dev318+g281bfa5e3`, FlashInfer `0.7.6.post1`.
  (Historical; the current setup runs nightly `0.35.0rc1.dev438+g3b3ffc977` —
  see the plugin migration section at the end.)
- Goal: NVFP4 KV cache natively (no Docker), per MhaWay/Qwen4-Hybrid-Spark.

## 1. Diagnosis

Confirmed the gap is exactly what the upstream repo describes: FlashInfer's
`experimental/cake_qsa_nvfp4` module had no `(12, 1)` / `sm_121a` registration
(only sm_80/90a/100a/103a/107a/120a), while the local nvcc *does* support
`compute_121a` natively (`nvcc --list-gpu-code | grep 121` → `sm_121`).

The repo's `patches/patch_sm121.py` is plain Python with anchor/SHA256 checks —
portable to a native install. Cloned the repo to inspect it.

## 2. Blocker found: wheel lacks CUDA sources

Running the patch failed at phase 2:

```
ERROR: source csrc/cake_qsa_nvfp4_..._kernel.cu missing for library ...
```

The PyPI wheel ships `cake_qsa_nvfp4/` without the `csrc/` directory (the Docker
image builds from a source tree that has it). Fix: download the `csrc/` files from
the matching upstream tag `flashinfer-ai/flashinfer@v0.7.6.post1` and verify each
file's SHA-256 against the digests in the wheel's `build.json`:

```python
# all 8 declared sm_120a sources verified: 8/8 OK
# then fetched all 14 .cu files + cake_ffi_checks.h into csrc/
```

All hashes matched exactly — strong confirmation the wheel and the tag are the
same code.

## 3. Patch applied and verified

```
python3 patch_sm121.py --flashinfer-root \
  ~/vllm/lib/python3.12/site-packages/flashinfer/experimental/cake_qsa_nvfp4
# -> cake_jit.py patched; 4 native sm_121a libraries registered
# -> all 8 verification checks OK
```

Backups of the originals were kept before touching anything.

## 4. JIT smoke test

All four sm_121a modules compiled (~50 s total) and loaded:

```
cake_qsa_nvfp4_4f13e4710a51ac27ff6f_sm_121a -> LOADED, build_cuda_version 13050
cake_qsa_nvfp4_aa2349948b0a711974f9_sm_121a -> LOADED
cake_qsa_nvfp4_ecb46ae2b040daa1c35d_sm_121a -> LOADED
cake_qsa_nvfp4_f0ae7070812a3e062d6f_sm_121a -> LOADED
```

## 5. Second blocker: vLLM gates reject SM12x

First restart with `--kv-cache-dtype nvfp4` crashed at model load:

```
NotImplementedError: QSA NVFP4 is not supported on DeviceCapability(major=12, minor=1)
  at vllm/models/qwen4_exp/nvidia/qsa.py:451
```

Reading the code showed native vLLM's NVFP4 QSA path is *not* wired to the
cake module at all:

- `qsa.py` gate: `cap.major not in (8, 9, 10)` → raise.
- `ops/qsa_nvfp4.py` calls `qsa_sparse_paged_attention(..., backend="default")`,
  and FlashInfer's default kernel raises for major > 9
  ("QSA sparse paged attention supports SM80 through SM90").
- The two `is_device_capability_family(100)` gates select PrimTS plans, which are
  SM100-family-only — correctly skipped on GB10 (verified:
  `is_device_capability_family(100) == False`, `(120) == True`).

FlashInfer's own auto-routing (`_qsa_auto_backend` in `sparse.py`) would pick
"cake" for NVFP4 on registered capabilities — but only behind
`FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS=1`, and vLLM pins `backend="default"`
explicitly, so the env var alone changes nothing.

## 6. The two vLLM edits (ours)

1. `qsa.py`: `cap.major not in (8, 9, 10)` → `(8, 9, 10, 12)`.
2. `ops/qsa_nvfp4.py`: `backend="default"` →
   `"cake" if current_platform.get_device_capability()[0] == 12 else "default"`.

Both marked with a `[qwen4-spark-sm121a]` comment. Syntax-checked with `ast.parse`.
Originals preserved.

## 7. Flip and verify

- Unit edited: `--kv-cache-dtype fp8` → `nvfp4`.
- **Gotcha:** after the first unit edit + restart, the running process still had
  fp8 — the unit file needed `systemctl daemon-reload` first. (This silently
  reverted once during the session; always daemon-reload after unit edits.)
- After the corrected restart: engine healthy, **zero** ERRORs in journal,
  chat smoke test OK, ~14.5 GiB KV available, 1M context auto-fits, MTP intact.

## Failure modes observed (for the record)

| # | Failure | Cause | Fix |
|---|---------|-------|-----|
| 1 | patch phase 2: csrc missing | wheel omits CUDA sources | fetch from upstream tag, verify SHA-256 |
| 2 | `QSA NVFP4 is not supported on (12,1)` | vLLM gate rejects major 12 | gate edit (+1) |
| 3 | default kernel rejects major > 9 | vLLM pins backend="default" | route to cake on SM12x (+2) |
| 4 | unit edit not taking effect | missing daemon-reload | `systemctl daemon-reload` |

## Result

`~/vllm` now runs Qwen4-35B-A3B with **NVFP4 KV cache on native SM121a cake
kernels**, MTP speculative decoding, indexer fp8 — all without Docker.

## DFlash2 adaptation (2026-12-06, tag legacy-dflash2)

Adds DFlash2 speculative decoding on top of the NVFP4 KV runtime:

1. Draft model: download only `RadixArk/Qwen4-35B-A3B-Dflash2` (0.75 GB,
   no license on the card — not redistributed).
2. Service: `--speculative-config` switched from mtp to dflash
   (method=dflash, 3 tokens, probabilistic/block sampling; vLLM resolves the
   model name from the HF cache; a local path also works).

## Plugin migration (2026-12-08)

The DFlash2 support no longer patches site-packages. It is now a vLLM plugin
(`plugin/`, installed with `pip install -e`), registered through the official
`vllm.general_plugins` entry point. It provides, at runtime and idempotently:

1. **Qwen4 hyper-connection taps** — reimplements Preston Logan's upstream
   patch (Qwen4-35B-Single-DGX-Spark, commit `2020f8c`; upstream carries no
   license, so this is an independent runtime reimplementation, not a
   vendored copy). Each override verifies its source anchors at install time
   and fails loudly if a vLLM update changes them.
2. **DFlash config whitelist** — allows `dflash` in the Qwen4Exp config hook
   (upstream only allows `mtp`/`ngram`/`ngram_gpu`).
3. **d2t candidate remap** — maps trimmed draft-vocab candidate ids back to
   full target-vocab ids via the checkpoint's `d2t` table.

The old in-place patch scripts (`patches/`, `vllm-gates/`,
`vllm-gates-dflash2/`) were removed from the repo on 2026-12-08; their
content is preserved in the git history.

## Integration with the vllm upgrade script (updated 2026-12-08)

`~/setup_vllm.sh` (the vllm/flashinfer upgrade script; reference copy:
`integration/setup_vllm.sh.reference` for GB10/SM121a, or
`integration/setup_vllm-2080ti.sh.reference` for 215/SM75 hosts — the latter
skips the GB10-specific apply.sh and runs SM75-targeted checks instead)
now ends with three steps:

1. Clones or `git pull --ff-only` this repo if missing/stale.
2. Runs `apply.sh ~/vllm`, which modifies nothing in vLLM site-packages: it
   verifies the qsa.py capability gate form, the NVFP4 triton routing + local
   device capability, and that the plugin is installed. Failures fail closed
   with a clear message and only warn; they never break the upgrade script.
3. Applies the flashinfer vendor patch from `flashinfer-patch/patched/`
   (idempotent; backs up replaced files to `~/fi-vendor-backup-<date>`;
   skip with `SKIP_FI_VENDOR_PATCH=1`). On SM121a this is a gated no-op at
   runtime, but SM75 hosts sharing this repo need the patch present.

Note: a vllm uninstall/reinstall does not affect the plugin (separate
editable package); only a full venv rebuild requires reinstalling it once
(`pip install -e plugin/`).

## Serve recipes (integration/)

Recipes are split by hardware target:

**GB10 / SM121a:**

- `integration/vllm-serve-recipe-gb10-mtp.sh` — validated MTP serve command
  (num_speculative_tokens=2, nvfp4 KV, fp8 indexer).
- `integration/vllm-serve-recipe-gb10-dflash2.sh` — DFlash2 variant
  (method=dflash, 3 tokens, probabilistic/block sampling, draft model
  `RadixArk/Qwen4-35B-A3B-Dflash2`; download with
  `hf download RadixArk/Qwen4-35B-A3B-Dflash2`).

**RTX 2080Ti / SM75:**

- `integration/vllm-serve-recipe-2080ti.sh` — validated on dl-215
  (AWQ-W4A16 model, TP=2, `--kv-cache-dtype fp8_per_token_head`,
  `QWEN4_QSA_PTH=on`, marlin MoE backend, float16). Requires the
  flashinfer vendor patch (`flashinfer-patch/`) and the plugin; on SM80+
  hosts the plugin gates are no-ops, so use the GB10 recipes there.
