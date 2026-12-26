# SPDX-License-Identifier: Apache-2.0
"""Qwen4 + DFlash2 plugin for vLLM.

Replaces the in-place site-packages patches (Preston Logan's
``apply_dflash2_taps.py`` + our trim/d2t edits) with a loadable vLLM plugin.
Nothing under ``site-packages/vllm`` is modified; the package is installed with
``pip install -e`` (or added to PYTHONPATH) and registered through the official
``vllm.general_plugins`` entry-point group, so vLLM loads it in every process
(engine core + workers) before any model class is resolved.

What it does
------------
1. **Main-model taps (aux hidden states).** Qwen4's hyper-connection decoder
   layers do not natively capture intermediate hidden states. This plugin
   installs the capture into ``Qwen4ExpDecoderLayer.forward`` and makes
   ``Qwen4ExpModel`` an Eagle3-capable model so the target's hidden states at
   ``target_layer_ids`` reach the DFlash2 drafter with zero extra compute.

2. **DFlash whitelist.** The clean Qwen4Exp config hook rejects ``dflash``;
   the plugin overrides it to allow ``dflash`` alongside ``mtp``/``ngram``.

3. **Draft trim + d2t.** Registers ``DFlash2DraftModelVocaTrimJ`` with a
   ``compute_candidates`` that maps trimmed draft-vocab candidate ids back to
   full target-vocab ids using the checkpoint's ``d2t`` table
   (``draft_id_to_target_id``).

4. **QSA FP16 support (pre-SM80 GPUs).** Injects FP16 acceptance into the
   Qwen4Exp QSA path so Qwen4 QSA models can run on Turing-class GPUs (e.g.
   RTX 2080 Ti) whose stock vLLM hard-requires BF16. Gated by
   ``QWEN4_QSA_FP16`` (default ``auto``: inject only when a visible GPU
   reports compute capability < 8.0; SM80+ keeps stock behavior by
   construction). Independent of the DFlash env var; see ``qsa_fp16.py``.

Activation
----------
The taps are installed only when the running process is configured for DFlash
speculative decoding against a Qwen4 target. The plugin reads the environment
variable ``QWEN4_DFLASH_PLUGIN`` (default ``auto``):

* ``auto``  - install only if a speculative config with method ``dflash`` is
              present (detected lazily; safe no-op otherwise).
* ``1``/``on``/``true`` - force-install.
* ``0``/``off``/``false`` - skip (pure stock vLLM behavior).

Because ``load_general_plugins`` runs in every process before model resolution,
and model-class resolution is cached per-process, the registration here is the
single place the override happens.
"""
from __future__ import annotations

import os

__all__ = ["register"]

_PLUGIN_MARKER = "[qwen4-sm75-dflashvocatrimj-plugin]"


def _enabled() -> bool:
    val = os.environ.get("QWEN4_DFLASH_PLUGIN", "auto").strip().lower()
    if val in ("1", "on", "true", "yes"):
        return True
    if val in ("0", "off", "false", "no"):
        return False
    # "auto": decide from the speculative config if reachable; default on when
    # the plugin is installed at all (the user installed it deliberately).
    return True


def register() -> None:
    """vLLM general-plugin entry point. Called once per process."""
    # --- 0. QSA FP16 support for pre-SM80 GPUs (independent of DFlash). ---
    # Runs before the DFlash gate below and never crashes plugin loading:
    # install_qsa_fp16() is fully self-gating (env + GPU capability + native
    # probe) and rolls back + warns on any anchor mismatch.
    try:
        from .qsa_fp16 import install_qsa_fp16

        install_qsa_fp16()
    except Exception:
        import logging

        logging.getLogger(__name__).exception(
            "%s unexpected error in QSA FP16 injection; continuing without it",
            _PLUGIN_MARKER,
        )

    # --- 0b. Native (flashinfer #11017 / vllm #75455) routing for eligible calls. ---
    # Installed via an in-memory wrapper on vllm's qsa_sparse_paged_attention -- no
    # site-packages edits. The wrapper is gated per call (SM75 fp16 only), so installing
    # it cannot change behavior on SM80+ hosts. Same fail-safe contract as above:
    # any failure leaves the plugin loaded with stock QSA behavior.
    try:
        from .qsa_native_route import install_qsa_native_route

        install_qsa_native_route()
    except Exception:
        import logging

        logging.getLogger(__name__).exception(
            "%s unexpected error in QSA native routing injection; continuing without it",
            _PLUGIN_MARKER,
        )

    # --- 0c. FP8 per-token-head KV cache (vllm #75455 pth path) for pre-SM80 GPUs. ---
    # Stacks on the FP16 injection above (requires it installed) and routes the pth
    # KV cache through FlashInfer native QSA + the per-token-head writer. In-memory
    # splicing only; no site-packages edits. Same fail-safe contract: any failure
    # rolls back and leaves the Tier-1 FP16 path intact.
    try:
        from .qsa_fp8_pth import install_qsa_fp8_pth

        install_qsa_fp8_pth()
    except Exception:
        import logging

        logging.getLogger(__name__).exception(
            "%s unexpected error in QSA FP8-pth injection; continuing without it",
            _PLUGIN_MARKER,
        )

    # --- 0d. INT4 per-token-head KV cache for pre-SM80 GPUs. ---
    # Stacks on Tier 1 + Stage 2 above (requires both installed; its anchors target
    # their generated source). Writer reuses upstream's int4 quantize+pack kernel;
    # reader is this package's own Triton split-K kernel. In-memory splicing only;
    # no site-packages edits. Gated by QWEN4_QSA_INT4 (default auto). Same fail-safe
    # contract: any failure rolls back and leaves the FP8-pth path intact.
    try:
        from .qsa_int4_pth import install_qsa_int4

        install_qsa_int4()
    except Exception:
        import logging

        logging.getLogger(__name__).exception(
            "%s unexpected error in QSA INT4-pth injection; continuing without it",
            _PLUGIN_MARKER,
        )

    if not _enabled():
        return

    from vllm.model_executor.model_loader import utils as loader_utils
    from vllm.model_executor.models.registry import ModelRegistry

    from .config_hook import install_config_whitelist
    from .drafter import register_draft
    from .target import register_target

    # --- 1. Main-model taps (Qwen4 hyper-connection capture). ---
    register_target(ModelRegistry)

    # --- 2. DFlash whitelist (Qwen4Exp config hook). ---
    install_config_whitelist()

    # --- 3. Draft trim + d2t (DFlash2 candidate id remap). ---
    register_draft(ModelRegistry)

    # --- 4. Drop any cached architecture resolution so the overrides win. ---
    # Model classes resolved earlier in this process (cached by
    # ``get_model_architecture``) must be re-resolved against the registry we
    # just mutated. Same trick kimi_k3's specialized drafter uses.
    cached = getattr(loader_utils, "_MODEL_ARCH_BY_HASH", None)
    if cached:
        for key in list(cached.keys()):
            del cached[key]
