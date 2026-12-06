#!/usr/bin/env bash
# Validated vLLM serve recipe for the NVFP4 Qwen4-35B-A3B target on GB10/SM121a
# (requires the patches from this repo to be applied first; see apply.sh).
#
# Replace [your_nvfp4_qwen4_35b_safetensors_model] with your model path or
# HF repo id, e.g. dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4.
#
# This recipe uses the MTP speculative decoder (num_speculative_tokens=2).
# For DFlash2 instead, see vllm-serve-recipe-dflash2.sh.

OMP_NUM_THREADS=4 MAX_JOBS=4 VLLM_USE_RUST_FRONTEND=1 vllm serve \
    [your_nvfp4_qwen4_35b_safetensors_model] \
    --port 8000 \
    --load-format fastsafetensors \
    --tool-call-parser qwen4 \
    --reasoning-parser qwen4 \
    --enable-auto-tool-choice \
    --served-model-name qwen4-35b-a3b qwen4 qwen \
    --gpu_memory_utilization 0.492 \
    --attention-config.indexer_kv_dtype fp8 \
    --kv-cache-dtype nvfp4 \
    --max_model_len auto \
    --max-num-seqs 32 \
    --max-num-batched-tokens 4096 \
    --trust-remote-code \
    --async-scheduling \
    --enable-prefix-caching \
    --enable-chunked-prefill \
    --engram-config.cpu_offload false \
    --speculative-config '{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true}'

