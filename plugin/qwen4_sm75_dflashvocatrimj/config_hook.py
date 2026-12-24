# SPDX-License-Identifier: Apache-2.0
"""Qwen4Exp config hook: allow ``dflash`` speculative decoding.

The clean vLLM ``Qwen4ExpForConditionalGenerationConfig.verify_and_update_config``
only allows ``{"mtp", "ngram", "ngram_gpu"}`` and raises ``NotImplementedError``
for anything else. We override the config hook (via the official
``register_model_config`` API) with a copy that also allows ``dflash``,
identical to Preston Logan's upstream patch (Qwen4-35B-Single-DGX-Spark, commit
2020f8c51f7de00775e4025660fffc49d3cfcbda).
"""
from __future__ import annotations

import inspect
import logging

_log = logging.getLogger(__name__)
_MARKER = "_qwen4_sm75_dflashvocatrimj_plugin_config"
_PLUGIN_TAG = "[qwen4-sm75-dflashvocatrimj-plugin]"


def _native_dflash_whitelist_present(mod) -> bool:
    """Content-based detection (no version pinning).

    Returns True when the *installed* vLLM's Qwen4Exp config hook already allows
    the ``dflash`` speculative method natively. Newer vLLM merged this, so the
    plugin's override copy (which also drops newer native checks like ``dspark``)
    would be a regression. Probe the installed source instead of a version string;
    if native already allows dflash, ``install_config_whitelist`` no-ops.
    """
    try:
        src = inspect.getsource(
            mod.Qwen4ExpForConditionalGenerationConfig.verify_and_update_config
        )
    except Exception:
        return False
    return '"dflash"' in src or "'dflash'" in src


def install_config_whitelist() -> None:
    """Add ``dflash`` to the Qwen4Exp speculative-method whitelist."""
    from vllm.model_executor.models import config as model_config_mod

    if getattr(model_config_mod, _MARKER, False):
        return

    # Content-based detection: if the installed config hook already allows
    # dflash natively, the override below is redundant (and would drop newer
    # native methods like dspark). Skip (no-op) instead.
    if _native_dflash_whitelist_present(model_config_mod):
        _log.info(
            "%s installed vLLM already allows dflash natively; skipping config "
            "whitelist override (plugin no-op).",
            _PLUGIN_TAG,
        )
        setattr(model_config_mod, _MARKER, True)
        return

    cls = model_config_mod.Qwen4ExpForConditionalGenerationConfig

    @staticmethod
    def verify_and_update_config(vllm_config):
        from vllm.platforms import current_platform

        model_config_mod.Qwen3_5ForConditionalGenerationConfig.verify_and_update_config(
            vllm_config
        )
        text_config = vllm_config.model_config.hf_text_config
        if text_config.hc_count <= 1:
            raise ValueError("Qwen4Exp requires hc_count > 1")
        parallel_config = vllm_config.parallel_config
        # MoE SP also enables HC SP without the explicit HC flag.
        if (
            current_platform.is_cuda_alike()
            and parallel_config.use_sequence_parallel_moe
            and parallel_config.pipeline_parallel_size != 1
        ):
            raise ValueError("Qwen4Exp MoE SP requires PP=1")

        uses_ple_or_qsa = bool(text_config.ple_layer_ids) or (
            getattr(text_config, "indexer_n_heads", None) is not None
        )
        if uses_ple_or_qsa and (
            parallel_config.enable_dbo or parallel_config.ubatch_size > 1
        ):
            raise NotImplementedError(
                "Qwen4Exp PLE/QSA does not support dual-batch overlap or microbatching"
            )
        spec_config = vllm_config.speculative_config
        if spec_config is not None and spec_config.method not in {
            "mtp",
            "ngram",
            "ngram_gpu",
            "dflash",  # [qwen4-sm75-dflashvocatrimj-plugin]
            "extract_hidden_states",  # [qwen4-sm75-dflashvocatrimj-plugin] SpecForge hidden-state capture
        }:
            raise NotImplementedError(
                "Qwen4Exp speculative decoding supports only its native MTP "
                "checkpoint and linear n-gram proposers"
            )

    # Overwrite in MODELS_CONFIG_MAP for all Qwen4Exp architecture names.
    for arch in (
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4MoeForConditionalGeneration",
    ):
        model_config_mod.MODELS_CONFIG_MAP[arch] = type(
            cls.__name__,
            (cls,),
            {"verify_and_update_config": verify_and_update_config},
        )

    setattr(model_config_mod, _MARKER, True)
