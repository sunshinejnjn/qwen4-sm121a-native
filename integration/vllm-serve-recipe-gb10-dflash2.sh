#!/usr/bin/env bash
# Validated vLLM serve recipe — DFlash2 speculative decoding variant
# (HARDWARE: GB10 / SM121a only; for RTX 2080Ti/SM75 see
# vllm-serve-recipe-2080ti.sh).
# NVFP4 Qwen4-35B-A3B target on GB10/SM121a; requires the qwen4-sm75-dflashvocatrimj-plugin
# installed first: pip install -e <this repo>/plugin; verify with apply.sh).
#
# Draft model (our NVFP4 + vocab-trimmed variant of RadixArk/Qwen4-35B-A3B-Dflash2):
#   hf download jnjn/Qwen4-35B-A3B-Dflash2-NVFP4-vLLM-VocaTrim
#
# Replace the model argument with your NVFP4 Qwen4-35B-A3B safetensors model
# path or HF repo id, e.g. RadixArk/Qwen4-35B-A3B-NVFP4.
#
# Note: draft_lm_head_quantization is deliberately NOT set — the service does
# not use the quantized/trimmed lm_head path.
#
# New-vLLM requirement (dev617+, 2026-12-23): the dflash method now requires
# the draft config to carry `aux_hidden_state` ('hc_mean' or 'hc_mix'), or the
# engine fails at startup with a ValueError. The draft checkpoint's config.json
# has no such field; pass --hf-overrides below — vLLM forwards it into the
# draft config via _DRAFT_HF_OVERRIDE_KEYS (vllm/config/speculative.py).
# hc_mix = the mixed single-stream attention input captured at the tapped
# layer (the source the qwen4-sm75-dflashvocatrimj-plugin taps); hc_mean is a different
# mean-reduced source tapped one layer later.
#
# --- SSD (disk) offload of the PLE/Engram table (enabled by default below) ---
# The PLE n-gram embedding rows are kept on disk instead of allocating the
# table in host memory, via:
#     --engram-config '{"disk_offload": true, "cpu_offload": false}'
# together with the mmap-friendly loader:
#     --load-format safetensors
# With disk offload enabled, --gpu_memory_utilization 0.33 is enough for the
# full 1M context on a 128 GB GB10 (freed table memory goes to the KV cache).
# Two validated gotchas (2026-12-08):
#   1. Do NOT mix dot-syntax and JSON for the same config, e.g.
#      `--engram-config.cpu_offload false --engram-config '{"disk_offload": true}'`.
#      The dot value silently wins and disk_offload ends up false with no error.
#      Use one pure JSON object (as above) or only dotted flags.
#   2. `--load-format fastsafetensors` copies weights into anonymous memory,
#      but disk_offload requires file-backed mmap views of the safetensors
#      shards; with fastsafetensors the engine fails at startup with
#      "PLE embedding shard N weight is not a file-backed view (anonymous)".
#      Use `--load-format safetensors` (slower startup, zero table memory).

OMP_NUM_THREADS=4 MAX_JOBS=4 VLLM_USE_RUST_FRONTEND=1 vllm serve \
    [your_nvfp4_qwen4_35b_safetensors_model] \
    --port 8000 \
    --load-format safetensors \
    --tool-call-parser qwen4 \
    --reasoning-parser qwen4 \
    --enable-auto-tool-choice \
    --served-model-name qwen4-35b-a3b qwen4 qwen \
    --gpu_memory_utilization 0.35 \
    --attention-config.indexer_kv_dtype fp8 \
    --kv-cache-dtype nvfp4 \
    --max_model_len auto \
    --max-num-seqs 32 \
    --max-num-batched-tokens 8192 \
    --trust-remote-code \
    --async-scheduling \
    --enable-prefix-caching \
    --enable-chunked-prefill \
    --engram-config '{"disk_offload": true, "cpu_offload": false}' \
    --speculative-config '{"method":"dflash","num_speculative_tokens":3,"model":"jnjn/Qwen4-35B-A3B-Dflash2-NVFP4-vLLM-VocaTrim","draft_sample_method":"probabilistic","rejection_sample_method":"block"}' \
    --hf-overrides '{"aux_hidden_state": "hc_mix"}'
