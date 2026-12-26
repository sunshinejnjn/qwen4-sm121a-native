#!/usr/bin/env bash
# Validated vLLM serve recipe — RTX 2080Ti / SM75 (Turing) variant
# (Qwen4-35B-A3B AWQ-W4A16 target; validated on dl-215-32c-2080ti,
#  2x 2080Ti 22G, TP=2, 2026-12-24).
#
# HARDWARE SCOPE: SM75 (compute capability 7.5). Requires the QSA FP16 stack:
#   1. flashinfer vendor patch applied (see ../flashinfer-patch/README.md)
#   2. qwen4-sm75-dflashvocatrimj-plugin installed (pip install -e ../plugin)
#   3. Environment QWEN4_QSA_PTH=on (FP8/INT4 per-token-head KV cache; the plugin
#      injects the native pth attention/indexer/writer path on SM75. Since v0.4
#      the same gate also covers --kv-cache-dtype int4_per_token_head.)
# On SM80+ hardware this recipe's flags still work, but the plugin gates are
# no-ops there (stock vLLM behavior) — use the GB10 recipes instead.
#
# Model (AWQ W4A16, GS128):
#   /home/jnjn/models/Swift-Qwen4-35B-A3B-AWQ-W4A16-GS128
#
# Key SM75-specific choices:
#   --kv-cache-dtype fp8_per_token_head  (plugin-injected native path; plain
#       fp8 also works but pth is the validated configuration)
#       Since v0.4: int4_per_token_head is also supported on SM75 (software-
#       simulated INT4 KV; cuts per-token KV storage roughly in half vs fp8 pth,
#       head_dim//2+16 B vs head_dim+16 B per token-head). Set
#       KV_DTYPE=int4_per_token_head to use it; accuracy validation vs the fp8
#       baseline (GSM8K/BoolQ/TEB, 2026-12-26) found quality-neutral results
#       (see README, "INT4 per-token-head KV cache on SM75").
#   --moe-backend marlin                 (SM75-friendly MoE backend)
#   --dtype float16                      (SM75 has no bf16)
#   --gpu_memory_utilization 0.97        (22G cards; KV cache ~8.5 GiB total)
#
# NOTE: on the 215 host this runs as systemd unit vllm-qwen4.service with
#   Environment="QWEN4_QSA_PTH=on" and CUDA_VISIBLE_DEVICES=1,3.
# If the QSA triton warmup crash reappears after a vllm update, check that
# the plugin's warmup-skip transform is still active (see tests/215/).

KV_DTYPE="${KV_DTYPE:-fp8_per_token_head}"

OMP_NUM_THREADS=4 QWEN4_QSA_PTH=on vllm serve \
    /home/jnjn/models/Swift-Qwen4-35B-A3B-AWQ-W4A16-GS128 \
    --port 8002 \
    --load-format safetensors \
    --tool-call-parser qwen4 \
    --reasoning-parser qwen4 \
    --enable-auto-tool-choice \
    --served-model-name swift-qwen4-35b-a3b qwen4-35b-a3b qwen4 qwen-moe qwen qwen-4.x-moe qwen4x pm2026 \
    --gpu_memory_utilization 0.97 \
    --kv-cache-dtype "$KV_DTYPE" \
    --max_model_len auto \
    --attention-config.indexer_kv_dtype auto \
    --max-num-seqs 32 \
    --long-prefill-token-threshold 8192 \
    --long-prefill-token-threshold-adaptive \
    --max-num-batched-tokens 8192 \
    --trust-remote-code \
    --async-scheduling \
    --enable-prefix-caching \
    --enable-chunked-prefill \
    --moe-backend marlin \
    --engram-config '{"disk_offload": true, "cpu_offload": false}' \
    --dtype float16 \
    --tensor-parallel-size 2 \
    --pipeline_parallel_size 1
