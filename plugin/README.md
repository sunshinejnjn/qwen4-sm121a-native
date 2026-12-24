# qwen4-sm75-dflashvocatrimj-plugin

vLLM plugin providing DFlash2 speculative decoding support for Qwen4 on
GB10/SM121a — **without patching site-packages**. Installed editable into the
vllm venv:

```
pip install -e <this directory>
```

It registers through the official `vllm.general_plugins` entry-point group, so
vLLM loads it in every process (engine core + workers) before any model class
is resolved. Nothing under `site-packages/vllm` is modified; a vllm
uninstall/reinstall does not affect it.

## What it does (three runtime overrides)

1. **Main-model taps (aux hidden states)** — `target.py`. Qwen4's
   hyper-connection decoder layers do not natively capture intermediate hidden
   states. Installs the capture into `Qwen4ExpDecoderLayer.forward` and makes
   `Qwen4ExpModel` an Eagle3-capable model so the target's hidden states at
   `target_layer_ids` reach the DFlash2 drafter with zero extra compute.
   Reproduced without touching site-packages: the upstream patch by Preston
   Logan ([prestonlogan/Qwen4-35B-Single-DGX-Spark](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark),
   commit `2020f8c51f7de00775e4025660fffc49d3cfcbda`; upstream carries no
   license, so this is our independent runtime reimplementation). Each override
   verifies its source anchors exactly once at install time and fails loudly
   if a vLLM update changes them.

2. **DFlash whitelist** — `config_hook.py`. The clean Qwen4Exp config hook
   rejects `dflash` (only `mtp`/`ngram`/`ngram_gpu` allowed); the plugin
   overrides it via the official `MODELS_CONFIG_MAP` API to also allow
   `dflash`.

3. **Draft trim + d2t remap** — `drafter.py`. Registers
   `DFlash2DraftModelVocaTrimJ` so `compute_candidates` maps trimmed
   draft-vocab candidate ids back to full target-vocab ids using the
   checkpoint's `d2t` table (loaded natively by upstream vLLM as
   `draft_id_to_target_id`). The draft checkpoint's `config.json` declares
   `architectures: ["DFlash2DraftModelVocaTrimJ"]`; the stock
   `DFlash2DraftModel` name is deliberately NOT overridden, so an un-trimmed
   checkpoint without a d2t table fails closed (arch not found) instead of
   silently passing trimmed ids through.

Removed 2026-12-08 (dead paths, were part of earlier drafts):
`draft_lm_head_quantization` option injection and the `load_dflash_model`
replacement (quantized/trimmed lm_head sharing) — the service never sets the
option, so neither path ever triggered.

## Activation

The plugin reads the environment variable `QWEN4_DFLASH_PLUGIN` (default
`auto`):

* `auto` — install (the user installed it deliberately; the overrides are
  no-ops when DFlash is absent from the vLLM build).
* `1`/`on`/`true` — force-install.
* `0`/`off`/`false` — skip (pure stock vLLM behavior).

All registrations are idempotent and multi-process safe (`load_general_plugins`
runs in every process; each override checks a marker attribute first).

## Verify

```
python -c "import qwen4_sm75_dflashvocatrimj; qwen4_sm75_dflashvocatrimj.register(); print('OK')"
```

Then check the service actually uses it: dflash acceptance metrics
(`vllm:spec_decode_num_accepted_tokens_total`) should increase under load.
