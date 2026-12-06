#!/usr/bin/env bash
# Validated vLLM serve recipe — DFlash2 speculative decoding variant
# (NVFP4 Qwen4-35B-A3B target on GB10/SM121a; requires this repo's patches
# applied first, see apply.sh).
#
# Draft model (download only, no license on the card):
#   hf download RadixArk/Qwen4-35B-A3B-Dflash2
#
# Replace the model argument with your NVFP4 Qwen4-35B-A3B safetensors model
# path or HF repo id, e.g. dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4.
#
# Note: draft_lm_head_quantization is deliberately NOT set — the default keeps
# both LM heads BF16 and avoids the vocabulary-trimming code path.

OMP_NUM_THREADS=4 MAX_JOBS=4 VLLM_USE_RUST_FRONTEND=1 vllm serve \
    [your_nvfp4_qwen4_35b_safetensors_model] \
    --port 8000 \
    --load-format fastsafetensors \
    --tool-call-parser qwen4 \
    --reasoning-parser qwen4 \
    --enable-auto-tool-choice \
    --served-model-name qwen4-35b-a3b qwen4 qwen \
    --gpu_memory_utilization 0.52 \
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
    --speculative-config '{"method":"dflash","num_speculative_tokens":3,"model":"RadixArk/Qwen4-35B-A3B-Dflash2","draft_sample_method":"probabilistic","rejection_sample_method":"block"}'
