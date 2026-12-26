---
license: apache-2.0
tags:
- nvfp4
- qwen4
- dgx-spark
- gb10
- sm121a
- sm75
- rtx2080ti
- vllm
- flashinfer
- kv-cache
- int4-kv-cache
---
# Qwen4 native vLLM enablement — DGX Spark / GB10 (SM121a) + RTX 2080Ti (SM75)

> Canonical source: <https://github.com/sunshinejnjn/qwen4-sm75-sm121a-native> (this HuggingFace repo is a mirror).
>
> **Hardware support:** this repo covers two validated targets. (1) **DGX Spark / GB10 (SM121a)**: NVFP4 KV cache via upstream vLLM + the `qwen4-sm75-dflashvocatrimj-plugin` (DFlash2 taps); the FlashInfer vendor patch is a gated no-op here. (2) **RTX 2080Ti / SM75 (Turing)**: runs Qwen4-35B-A3B under vLLM with AWQ W4A16 weights and the plugin-injected **FP8 or INT4 per-token-head KV cache** (`--kv-cache-dtype fp8_per_token_head` or `int4_per_token_head`, + `QWEN4_QSA_PTH=on`) on top of the FlashInfer QSA native-kernel vendor patch — see `integration/vllm-serve-recipe-2080ti.sh` and `integration/setup_vllm-2080ti.sh.reference`. On SM80+ hardware the plugin gates are no-ops, so stock vLLM behavior is preserved by construction.
>
> **Current version: v0.4** — INT4 per-token-head KV cache support on SM75 (see [Version history](#version-history) and [INT4 per-token-head KV cache on SM75](#int4-per-token-head-kv-cache-on-sm75)).

## Version history

| Version | Date | Highlights |
|---|---|---|
| **v0.1** | 2026-12-06 … 12-16 | Earliest usable version: native GB10/SM121a enablement — NVFP4 KV cache + MTP speculative decoding, DFlash2 draft support, `setup_vllm.sh` integration, HF model references |
| **v0.2** | 2026-12-23 | Content-adaptive plugin: probes the installed vLLM at install time and skips anything upstream already supports natively (fail-closed splice fallback); still SM121a-only |
| **v0.3** | 2026-12-24 … 12-26 | SM75/RTX 2080Ti support (AWQ W4A16 weights + plugin-injected FP8 per-token-head KV cache); repo and plugin renamed to `qwen4-sm75-sm121a-native` / `qwen4_sm75_dflashvocatrimj` |
| **v0.4** | 2026-12-26 | **INT4 per-token-head KV cache** support on SM75 — `--kv-cache-dtype int4_per_token_head`, plugin-injected (see [below](#int4-per-token-head-kv-cache-on-sm75)) |

Git tags `v0.1`–`v0.4` mark these versions. Early milestones (pre-v0.2) carry `legacy-*` tags — renamed from the old fine-grained `v0.x-*` scheme to avoid a numbering collision with this history.

## Models

**Main model (SU — this repo's derivative, NVFP4 + BF16 GDN + NVFP4 out_proj, DGX Spark native vLLM):**

**[jnjn/Qwen4-35B-A3B-Spark-UC-NVFP4](https://huggingface.co/jnjn/Qwen4-35B-A3B-Spark-UC-NVFP4)**
(HuggingFace). Download with the HF CLI:

```
hf download jnjn/Qwen4-35B-A3B-Spark-UC-NVFP4
```

**Alternative NVFP4 model (SN — NVFP4 Spark, quantized from nvidia/Qwen4-35B-NVFP4):**

**[jnjn/Qwen4-35B-NVFP4-Spark](https://huggingface.co/jnjn/Qwen4-35B-NVFP4-Spark)**
(HuggingFace). NVFP4/MXFP8 (ModelOpt) quantization for DGX Spark / GB10 with MTP speculative decoding; on Spark hosts it runs via a separate `vllm-sn.service` unit (disabled by default, for manual / A-B runs). Download with the HF CLI:

```
hf download jnjn/Qwen4-35B-NVFP4-Spark
```

**SM75 / RTX 2080Ti model (ST — AWQ W4A16 for Turing):**

**[jnjn/Swift-Qwen4-35B-A3B-AWQ-RTX2080Ti](https://huggingface.co/jnjn/Swift-Qwen4-35B-A3B-AWQ-RTX2080Ti)**
(HuggingFace). AWQ W4A16 (int4, gs128) derivative of the Swift fine-tune [ukisai/Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) (built on [Michael6789/Swift-Qwen4-35B-A3B-AWQ-W4A16-GS128](https://huggingface.co/Michael6789/Swift-Qwen4-35B-A3B-AWQ-W4A16-GS128)), with the lm_head/vision parts retuned to MXFP8 so everything runs on native SM75 kernels (Marlin int4 + emulation); validated on 2× RTX 2080Ti 22G (TP2) with vLLM `0.36.0rc1.dev802` — see `integration/vllm-serve-recipe-2080ti.sh` for the SM75 serve configuration. Download with the HF CLI:

```
hf download jnjn/Swift-Qwen4-35B-A3B-AWQ-RTX2080Ti
```

**Companion DFlash2 draft model (speculative decoding):**

**[jnjn/Qwen4-35B-A3B-Dflash2-NVFP4-vLLM-VocaTrim](https://huggingface.co/jnjn/Qwen4-35B-A3B-Dflash2-NVFP4-vLLM-VocaTrim)**
(HuggingFace). Download with the HF CLI:

```
hf download jnjn/Qwen4-35B-A3B-Dflash2-NVFP4-vLLM-VocaTrim
```

The main model (SU) and its DFlash2 draft companion are kept side by side under `~/models/` (e.g.
`~/models/Qwen4-35B-A3B-Spark-UC-NVFP4` and
`~/models/Qwen4-35B-A3B-Dflash2-NVFP4-vLLM-VocaTrim`); the systemd service
`vllm-qwen4.service` points `--model` at the main model and
`--speculative-config` at the draft model.

Full write-up of how we enabled the NVFP4 KV cache for Qwen4-35B-A3B (QSA attention)
on an NVIDIA DGX Spark (GB10, compute capability 12.1 / SM121a) using a **native**
vLLM + FlashInfer installation — no Docker, no patched wheel.

Date: 2026-12-06 (initial enablement), updated 2026-12-08. Hardware: DGX Spark
(GB10). Initial setup ran vLLM `0.35.0rc1.dev318+g281bfa5e3`; the current
setup runs vLLM `0.35.0rc1.dev438+g3b3ffc977` (nightly), FlashInfer
`0.7.6.post1`, CUDA toolkit 13.5, systemd service `vllm-qwen4.service`.

## Background

The repo [MhaWay/Qwen4-Hybrid-Spark](https://github.com/MhaWay/Qwen4-Hybrid-Spark)
packages a working NVFP4-KV + DFlash2 configuration for GB10, but distributes it as a
Docker image with two patches. We wanted the same on our native venv (`~/vllm`).

Two separate gaps had to be closed (as of the initial vLLM `dev318`; note that
recent nightlies have closed both natively — see "What was done" below):

1. **FlashInfer side** — the experimental `cake_qsa_nvfp4` module (NVFP4 QSA sparse
   attention kernels) did not register compute capability `(12, 1)` / `sm_121a`, even
   though the local CUDA compiler supports `sm_121a` natively.
2. **vLLM side** — native vLLM at the time (unlike the repo's patched Docker image)
   hard-gated QSA NVFP4 to compute-capability major 8/9/10 and routed NVFP4 QSA
   attention to FlashInfer's *default* kernel, which itself rejects major > 9. On
   GB10 the service crashed at model load: `NotImplementedError: QSA NVFP4 is not
   supported on DeviceCapability(major=12, minor=1)`.

**Update (2026-12-08, vLLM nightly `dev438`):** upstream vLLM now allows the
SM12x capability gate natively (`cap.major > 12` check) and routes NVFP4 QSA
attention (device capability >= 110) to its own native triton path, so the
cake backend and both gate edits are no longer needed. The only remaining
runtime requirement is the `qwen4-sm75-dflashvocatrimj-plugin` plugin (`plugin/` here) for
the DFlash2 hidden-state taps, config whitelist, and d2t remap.

**Update (2026-12-23, vLLM nightly `dev617`):** two changes verified on the
new vLLM:

1. **The plugin is now content-adaptive.** The target-layer and config-whitelist
   overrides probe vLLM's *content* at install time (native EagleModelMixin +
   aux-hidden-state returns + `return_aux_hidden_state`; `dflash` in the config
   hook) instead of pinning source anchors to one version: all checks pass →
   logged no-ops; any fails → the legacy anchor-splice fallback runs. The
   drafter/VocaTrim registration always loads. This survived the dev284 →
   dev617 upgrade without edits (the old anchor-based target.py had crashed
   the service in a restart loop). See `plugin/README.md`.
2. **New vLLM requires `aux_hidden_state` in the draft config.** `method:
   dflash` now fails at startup with `ValueError: ... requires the draft config
   to set aux_hidden_state ('hc_mean' or 'hc_mix')` unless the draft config
   carries the field. Fix without editing the draft checkpoint: add
   `--hf-overrides '{"aux_hidden_state": "hc_mix"}'` to the serve command —
   `_DRAFT_HF_OVERRIDE_KEYS` (vllm/config/speculative.py) forwards it into the
   draft config. `hc_mix` matches the mixed single-stream input (`block_input`,
   output of `attn_hc.mix()`) that the plugin's tap path captures at the tapped
   layer; `hc_mean` is a different mean-reduced source tapped one layer later.
   The serve recipes now include this flag: `integration/vllm-serve-recipe-gb10-dflash2.sh`
   and the SU/SN/draft-model HF cards.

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

### Step 4 — Install the qwen4-sm75-dflashvocatrimj-plugin (current route)

The two historical vLLM capability-gate edits (cake SM121a registration and NVFP4
QSA triton routing) are covered natively by current vLLM nightlies — the pre/post
copies lived in `vllm-gates/`, preserved in git history — so site-packages is no
longer patched at all. The only runtime modification left is the plugin in
`plugin/` (installed via `pip install -e plugin/`), which provides:

1. `DFlash2DraftModelVocaTrimJ` architecture registration with vocab-remap
   (draft logits mapped back to full target vocabulary via the checkpoint's `d2t`
   table).
2. Hidden-state taps injection for the DFlash2 draft (`target_layer_ids`
   `[19, 23, 27, 31, 35]`).
3. A config-hook whitelist entry so vLLM's Qwen4Exp config verify accepts the
   `dflash` speculative method.

See `plugin/README.md` for details and the exact draft/target setup.

Then download the DFlash draft model (our NVFP4 + vocab-trimmed variant of
`RadixArk/Qwen4-35B-A3B-Dflash2`; see "Our DFlash draft model" below):

```
hf download jnjn/Qwen4-35B-A3B-Dflash2-NVFP4-vLLM-VocaTrim
```

<details><summary>Historical record: the two gate edits (no longer needed)</summary>

1. `vllm/models/qwen4_exp/nvidia/qsa.py` (~line 450): allow SM12x in the capability
   gate — `cap.major not in (8, 9, 10)` → `(8, 9, 10, 12)`.
2. `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py` (~line 404): on SM12x route
   `qsa_sparse_paged_attention` to `backend="cake"` instead of `backend="default"`
   (the default kernel rejects major > 9; cake now has native sm_121a libraries).

Note the two `is_device_capability_family(100)` gates in `qsa.py` (PrimTS plan
allocation and PrimTS metadata build) were deliberately **not** changed: PrimTS
kernels are SM100-family-only (tcgen05); on GB10 they are correctly skipped and the
paged path (now routed to cake) is used instead.

</details>

### Step 5 — Flip the service

Use a validated serve recipe from `integration/` — for the DFlash2 setup:
`integration/vllm-serve-recipe-gb10-dflash2.sh` (NVFP4 KV + dflash speculative
config pointing at the HF draft repo above). For RTX 2080Ti/SM75 hosts use
`integration/vllm-serve-recipe-2080ti.sh` instead.

<details>
<summary><b>SSD (disk) offload of the PLE/Engram table — validated 2026-12-08</b></summary>

To keep the PLE n-gram embedding rows on disk (zero host/GPU table memory,
rows read per step from the checkpoint shards via mmap), use:

```
--engram-config '{"disk_offload": true, "cpu_offload": false}'
--load-format safetensors
```

With disk offload enabled, `--gpu_memory_utilization 0.33` is enough for the
full 1M context — the freed table memory goes to the KV cache (validated on
this 128 GB GB10; the production unit currently runs 0.32).

Two gotchas, both hit and fixed in production:

1. **Never mix dot-syntax and JSON for the same config.**
   `--engram-config.cpu_offload false --engram-config '{"disk_offload": true}'`
   parses to `disk_offload=False` **silently** — the dotted value wins and the
   engine starts with the flag ignored, no error. Use one pure JSON object or
   only dotted flags (`--engram-config.disk_offload true`).
2. **`--load-format fastsafetensors` is incompatible with `disk_offload`.**
   fastsafetensors copies weights into anonymous memory, but disk offload needs
   file-backed mmap views of the safetensors shards. With fastsafetensors the
   engine dies at startup:
   `ValueError: PLE embedding shard 0 weight is not a file-backed view (anonymous)`.
   Use `--load-format safetensors` instead (slower startup, mmap-backed shards).

Verify it actually took effect with
`journalctl -u <service> | grep "Resolved Engram"` — it must show
`disk_offload=True`.

</details>

`/etc/systemd/system/vllm-qwen4.service`: `--kv-cache-dtype fp8` → `nvfp4`.
(One gotcha hit twice: the unit edit must be followed by `systemctl daemon-reload`
before restart, or the old unit is what runs.) Indexer KV stays `fp8` (matches the
repo's configuration). MTP speculative decoding (2 tokens, index sharing) untouched.

Restarted, verified: engine healthy, zero errors, smoke test OK, ~14.5 GiB KV cache,
full 1M context auto-fits.

## Our DFlash draft model

**[jnjn/Qwen4-35B-A3B-Dflash2-NVFP4-vLLM-VocaTrim](https://huggingface.co/jnjn/Qwen4-35B-A3B-Dflash2-NVFP4-vLLM-VocaTrim)**
(HuggingFace). It is derived from the upstream draft checkpoint
[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
(Apache-2.0) with the following local modifications, made for native vLLM on
GB10 with the 16 GiB memory budget:

- **NVFP4 quantization of the draft transformer layers** (`W4A16_NVFP4`,
  group_size 16, TensorRT ModelOpt mixed-precision) instead of upstream BF16;
  the lm_head stays FP8 (per-channel-per-token, locally converted after the
  vocab trim).
- **Vocabulary trim**: 98304 / 248320 rows kept (base BPE tokens `[0, 98028)`
  plus the trailing special-token block `[248044, 248320)`; the middle
  `[98028, 248044)` block of 150016 ids is dropped).
- **d2t mapping**: the checkpoint carries a `d2t` tensor (int64, length 98304,
  strictly increasing, range `[0, 248319]`); upstream vLLM natively loads it as
  `draft_id_to_target_id`, and the plugin performs the candidate remap at runtime.
- **Architecture renamed** to `DFlash2DraftModelVocaTrimJ` so the trimmed
  checkpoint can never be confused with a stock `DFlash2DraftModel` (stale
  checkpoints fail closed with "arch not found").

The idea of running a vocab-trimmed DFlash draft against the full target
vocabulary — quantize, trim, remap via a draft-to-target table — comes from
**Preston Logan's** work
([prestonlogan/Qwen4-35B-Single-DGX-Spark](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark),
commit `2020f8c51f7de00775e4025660fffc49d3cfcbda`, unlicensed; see `NOTICE`).
Our contribution is the NVFP4 quantization + FP8 lm_head + trim recipe and the
runtime plugin (`plugin/`) that makes it work with stock nightly vLLM.

### Benchmarks (2026-12-08)

Full details, raw logs and methodology notes: [`BENCHMARK.md`](BENCHMARK.md)
in the model repo
([`jnjn/Qwen4-35B-A3B-Spark-UC-NVFP4`](https://huggingface.co/jnjn/Qwen4-35B-A3B-Spark-UC-NVFP4)).

Three configurations were measured back to back on this machine (GB10), all
with NVFP4 KV cache, vLLM `0.35.0rc1.dev438+g3b3ffc977`, SoC GPU downclocked
to 2000 MHz: **Baseline** (no speculative decoding), **MTP=2** (native MTP,
2 draft tokens), and **DFlash2** (3 draft tokens, probabilistic draft /
block rejection sampling, vocab-trimmed draft above).

Two independent suites:

- `vllm bench serve` — end-to-end serving throughput/latency (64 prompts,
  random dataset, input 512 / output 256 tokens)
- `tool-eval-bench` v3.2.0 — `--short` tool-calling quality profile, and
  `--perf-only` throughput sweep via llama-benchy (pp=2048, tg=128, context
  depths 0/4096/8192, concurrency 1–16, 3 runs/point)

#### Full benchmark tables (`tool-eval-bench bench --seed 42 --trials 3 --perf`)

All three configurations measured with full 69-scenario quality profile
(3 trials each, temperature 0.0) and `--perf-only` throughput sweep
(llama-benchy, pp=2048, tg=128, context depths 0/4096/8192, concurrency
1–16, 3 runs/point). Complete results and methodology:
[`BENCHMARK.md`](BENCHMARK.md).

| Config | Quality (3 trials) | c1 tg (tok/s) | c16 tg (tok/s) | Notes |
|---|---|---|---|---|
| Baseline | 87.3 ± 1.5 (Pass@3 87%) | 61.5 | 172.1 | No speculative decoding |
| MTP=2 | 87.3 ± 1.5 (Pass@3 87%) | 72.0 | 174.8 | Native MTP, 2 draft tokens |
| DFlash2 | **94.3** (d0, spec=3) | **94.3** | **206.4** | Vocab-trimmed draft, probabilistic/block |

Full per-scenario results, category variance, flaky detection, failure
analysis and reliability metrics:
[`BENCHMARK.md`](BENCHMARK.md).

### Verdict

#### `vllm bench serve` — output throughput & latency

| Metric | Baseline | MTP=2 | DFlash2 (best run) |
|---|---|---|---|
| c8 output tok/s (64 prompts) | 218.38¹ | 234.05 (+7%) | **268.60 (+23%)** |
| c8 mean TTFT (ms) | 263.52 | **356.19²** | 411.16² |
| c8 mean TPOT (ms) | 33.91 | 32.70 | **27.62** |
| c1 output tok/s (16 prompts) | 60.41¹ | 71.53 (+18%) | **101.50 (+68%)** |
| c1 mean TPOT (ms) | 16.13 | 13.85 | **10.04** |
| Draft acceptance length | — | 1.99–2.09 | 2.02–2.48 |

¹ baseline: 3 runs per concurrency, average of the two highest.
² speculative methods add a draft-model prefill, so TTFT is slightly higher
than baseline; DFlash2 pays the most (extra draft prefill) but decodes fastest.

#### `tool-eval-bench --perf-only` — decode throughput (tg tok/s)

| Config | c1 @ depth 0 | c1 @ depth 8192 | c16 @ depth 8192 (total) |
|---|---|---|---|
| Baseline | 61.5 | 61.1 | 34,016 |
| MTP=2 | 72.0 | 56.7 | **34,641** |
| DFlash2 | **94.3** | **93.4** | 31,711 |

DFlash2 dominates single-stream decode at every context depth (speculative
decoding barely degrades with context); MTP/baseline reach the highest total
tok/s at high concurrency with long context, where longer verified drafts
amortize prefill better.

#### Tool-calling quality (`tool-eval-bench run --short`, 15 scenarios)

| Metric | MTP=2 | DFlash2 (3 runs) |
|---|---|---|
| Quality | 97/100 | 87 → 100 → 93/100 |
| Passed / partial / failed | 14 / 1 / 0 | 12–15 / 0–2 / 0 |

Statistically tied at the profile level; the spread is sampling noise, not a
method difference.

Note: the random-token dataset has low text predictability, so acceptance
rates are a lower bound; real-text acceptance is typically higher (upstream
draft card reports AL 4.3–5.5 on code/reasoning benchmarks).

Download:

```
hf download jnjn/Qwen4-35B-A3B-Dflash2-NVFP4-vLLM-VocaTrim
```

(Requires the `qwen4-sm75-dflashvocatrimj-plugin` installed — see above — otherwise vLLM
fails with "arch not found" for `DFlash2DraftModelVocaTrimJ`.)

## INT4 per-token-head KV cache on SM75

Since v0.4 the plugin extends the Qwen4Exp QSA backend to accept
`--kv-cache-dtype int4_per_token_head` on SM75 (Turing) hosts, alongside the
FP8 per-token-head mode:

- **What it is** — a software-simulated INT4 KV cache: per-token-head scale +
  zero-point quantization with two 4-bit values packed per byte (uint8 storage
  by design; no INT4 tensor-core path needed). The writer reuses upstream
  vLLM's int4 quantize+pack kernel; the reader is a Triton split-K attention
  kernel provided by the plugin
  (`plugin/qwen4_sm75_dflashvocatrimj/qsa_int4_pth.py`).
- **How to enable** — `--kv-cache-dtype int4_per_token_head` together with
  `QWEN4_QSA_PTH=on` (the same env gate as the FP8 per-token-head mode; see
  `integration/vllm-serve-recipe-2080ti.sh`). Injection is capability-gated
  (`QWEN4_QSA_INT4`, default `auto`): it only applies where the Tier-1 FP16
  QSA injection fires (SM75-class GPUs); on SM80+ hosts the gates are no-ops
  and stock vLLM behavior is preserved.
- **Constraints** — requires `head_dim=256`; not compatible with HiSparse
  (`index_group`); fails fast at construction if the installed vLLM lacks the
  upstream int4 writer plumbing.
- **Validated** — loads and serves correctly on 2× RTX 2080Ti 22G (TP2) with
  vLLM `0.36.0rc1.dev802`: ~7.9 GiB KV budget, ~1.36M-token capacity, full
  1M context auto-fits; temperature-0 smoke tests pass.
- **Quality validation** (2026-12-26, vs the FP8 per-token-head baseline on
  the same host and protocol) — quality-neutral:
  - GSM8K: **95.53%** (1260/1319) vs baseline 95.60% — within noise.
  - BoolQ: **91.50%** (2992/3270) vs baseline 91.10% — within noise.
  - TEB hard mode: **93/100** (equal to baseline); needle-in-a-haystack
    **100% (15/15)** at every depth up to ~349K tokens (equal to baseline).
  - 0 request timeouts / 0 errors across the full suite; serving throughput
    70.8 tok/s (single-stream), 89.0 tok/s (c2), 78.5 tok/s (c4).

## Repository contents

- `apply.sh` — one-command detect-only support check (see below); modifies
  nothing in site-packages.
- `plugin/` — the `qwen4-sm75-dflashvocatrimj-plugin` vLLM plugin (vendored source; install
  with `pip install -e plugin/`). Provides the Qwen4 hyper-connection taps,
  the DFlash config whitelist, the d2t candidate remap, and the SM75 KV-cache
  paths at runtime: QSA FP16 injection (pre-SM80), FP8 per-token-head
  (`qsa_fp8_pth.py`), and INT4 per-token-head (`qsa_int4_pth.py`, v0.4).
- `integration/` — reference copies: `setup_vllm.sh.reference` (GB10/SM121a
  vllm upgrade script; detect-only checks + idempotent flashinfer
  vendor-patch application) and `setup_vllm-2080ti.sh.reference` (215/SM75
  variant: plugin reinstall under the new name + vendor patch + SM75-targeted
  checks; skips the GB10-specific apply.sh). Validated `vllm serve` recipes,
  split by hardware:
  GB10/SM121a (`vllm-serve-recipe-gb10-mtp.sh` = MTP variant,
  `vllm-serve-recipe-gb10-dflash2.sh` = DFlash2 variant) and
  RTX 2080Ti/SM75 (`vllm-serve-recipe-2080ti.sh` = AWQ + fp8_per_token_head
  or int4_per_token_head + QWEN4_QSA_PTH=on).
- `docs/WALKTHROUGH.md` — the full step-by-step process write-up (including
  the historical patching procedure, kept for reference).

## After a vllm/flashinfer upgrade

Since 2026-12-08 no site-packages patching is needed: upstream vLLM allows the
SM12x capability gate natively and routes NVFP4 QSA (capability >= 110) to its
native triton path, and the DFlash2 support is provided at runtime by the
`qwen4-sm75-dflashvocatrimj-plugin` vLLM plugin (`plugin/` here). After an upgrade:

1. Reinstall vllm as usual (`~/setup_vllm.sh` does this).
2. If the venv was rebuilt from scratch, reinstall the plugin once:
   `pip install -e <this repo>/plugin`.
3. Run the detect-only check:

```
./apply.sh ~/vllm
```

It verifies the gate form, the triton routing, and the plugin installation (auto-installing
the plugin from `plugin/` if missing).
and fails closed with a clear message if a future update changes any of them
(then check `models/qwen4_exp/nvidia/qsa.py` manually).

## Caveats

- The SM121a support is **experimental** (upstream repo language): not NVIDIA/
  FlashInfer certified; NVFP4 KV may lose accuracy without proper scaling. The
  repo measured Tool-Eval 92/100 with it, but we should watch output quality.
- Cake kernel results agree with the default implementation within test
  tolerances but are not bit-identical.

## License

Apache-2.0 (see `LICENSE` and `NOTICE`). The basic idea — native SM121a NVFP4
KV support — comes from
[MhaWay/Qwen4-Hybrid-Spark](https://github.com/MhaWay/Qwen4-Hybrid-Spark)
(Apache-2.0). This repo's contribution is the port to a native vLLM
installation; the DFlash2 side is now provided at runtime by the plugin in
`plugin/` (the taps mechanism reimplements Preston Logan's upstream patch,
commit `2020f8c`, which carries no license — see `plugin/README.md`).

## Credits

- [MhaWay/Qwen4-Hybrid-Spark](https://github.com/MhaWay/Qwen4-Hybrid-Spark) —
  the basic approach (native SM121a NVFP4 KV).
- Preston Logan — the DFlash2 taps mechanism
  ([prestonlogan/Qwen4-35B-Single-DGX-Spark](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark),
  commit `2020f8c`), reimplemented at runtime by `plugin/`.
- FlashInfer team — kernels (Apache-2.0).
- vLLM project — engine (Apache-2.0).
- NVIDIA — GB10/SM121a platform.
