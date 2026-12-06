# Patches

## patch_sm121.py — native SM121a NVFP4 support (original work)

Patches FlashInfer 0.7.6's CAKE QSA NVFP4 backend to register SM121a:

- Phase 1: adds `(12, 1): "sm_121a"` to `ARCH_BY_CAPABILITY` in
  `flashinfer/experimental/cake_qsa_nvfp4/cake_jit.py`.
- Phase 2: extends `ARCHES`, kernel configuration tables (`DECODE_THREADS`,
  `DECODE_CTAS_PER_SM`, `DECODE_FUSED_CTAS_PER_SM`), architecture lists,
  `long_stream` strategy selection and the `build.json` manifest, cloning the
  four library entries (decode, decode_whole_tile, decode_coop, merge) with
  native gencode `-gencode=arch=compute_121a,code=sm_121a` (not SM120a in
  disguise).

Properties: idempotent (marker `# [qwen4-spark-sm121a]`), verifies source
SHA256 before modification, checks anchors before substitution, validates
Python syntax afterwards, verifies the generated manifest and the JIT source
hashes/cache identity, explicit errors on version mismatch, `--check-only`
mode. The `closure_sha256` algorithm used by the experimental patch
(`sha256(json.dumps(entry, sort_keys=True))` after popping the original
closure field) is documented inside the script; if upstream changes its
manifest hashing scheme the build fails closed rather than bypassing checks.

This is an experimental compatibility patch: not an NVIDIA or FlashInfer
certification, and not a demonstration of numerical equivalence with BF16
KV cache.

## fetch_dflash2_taps.sh — DFlash2 taps (NOT vendored)

The DFlash2 zero-recompute hidden-state taps by Preston Logan
(https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark) are not
redistributed here because the upstream repository carries no license file.
This script downloads `tools/apply_dflash2_taps.py` from the immutable commit
`2020f8c51f7de00775e4025660fffc49d3cfcbda` and verifies
`sha256 = 6ad709be41efe12aac876d7b92576bfdd0839d0f891bb69461d163dd0c85768b`.
If the hash does not match, the script fails and the Docker build stops.

The Dockerfile applies it after the SM121a patch, on top of the sm121-v2
equivalent. Do NOT use the old `sm121-v3-dflash2` image lineage as the base
— it contains a previous, conflicting implementation of the taps.

The patch modifies six vLLM files, each verified by expected SHA256 before
modification and marked with `# [qwen4-spark-dflash2-taps]`. It enables:
DFlash2 speculative method, probabilistic draft sampling, block rejection
sampling, draft MLP/FC NVFP4 weight-only at load time, BF16 draft and target
LM heads, full vocabulary.

**Do not set `draft_lm_head_quantization: fp8` in DFlash2 mode** — in the
upstream tap implementation it can also affect the target LM head and trigger
vocabulary trimming.
