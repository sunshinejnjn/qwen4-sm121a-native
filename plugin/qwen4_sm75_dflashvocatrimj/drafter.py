# SPDX-License-Identifier: Apache-2.0
"""Draft-side support for DFlash/DFlash2 on Qwen4.

One piece, which does not touch ``site-packages/vllm``:

**d2t candidate remap.** ``DFlash2DraftModel`` candidates index the draft's
trimmed vocabulary; we remap them to full target-vocab ids with the
checkpoint's ``d2t`` table (loaded natively as ``draft_id_to_target_id``).
Registered as ``DFlash2DraftModelVocaTrimJ`` (the draft checkpoint's
``config.json`` declares exactly this architecture).

Removed 2026-12-08 (dead paths, kept in git history of this note):
- ``draft_lm_head_quantization`` option injection: the service never sets the
  field, and upstream DFlash config still lacks the option.
- ``load_dflash_model`` replacement (quantized/trimmed lm_head sharing): only
  triggered when ``draft_lm_head_quantization == "fp8"``, which we do not use.
  The d2t table itself is loaded natively by upstream ``load_weights``.

The ``speculative_config.quantization_config`` inline-quant field from Preston's
patch is NOT needed on current vLLM: the draft checkpoint ships its own
``quantization_config`` (NVFP4 static), and official vLLM natively supports
``DraftModelSpeculatorConfig.draft_quantization_config`` overrides.
"""
from __future__ import annotations

import torch

_MARKER = "_qwen4_sm75_dflashvocatrimj_plugin_drafter"


def register_draft(registry) -> None:
    """Install draft-side support. No-op if DFlash is absent or already done."""
    try:
        from vllm.v1.worker.gpu.spec_decode import dflash as dflash_pkg
    except Exception:
        return  # DFlash not present in this vLLM build

    if getattr(dflash_pkg, _MARKER, False):
        return

    from vllm.model_executor.models.qwen3_dflash2 import DFlash2Qwen3ForCausalLM

    class DFlash2DraftModelVocaTrimJ(DFlash2Qwen3ForCausalLM):
        """DFlash2 draft whose candidate ids are remapped from the trimmed
        draft vocabulary to the full target vocabulary via the checkpoint
        ``d2t`` table (loaded natively as ``draft_id_to_target_id``).
        """

        def compute_candidates(self, hidden_states: torch.Tensor):
            ids, unary = self.candidate_logits_processor.get_top_k_tokens(
                self.lm_head, hidden_states, self.model.candidate_selector.top_k
            )
            d2t = getattr(self, "draft_id_to_target_id", None)
            if d2t is not None:
                ids = d2t[ids]
            return ids, unary

    # Register the explicit trim arch. The draft checkpoint declares this
    # architecture in its config.json; no override of the stock
    # DFlash2DraftModel name is kept, so an un-trimmed checkpoint without a
    # d2t table fails closed (arch not found) instead of silently passing
    # trimmed ids through.
    registry.register_model("DFlash2DraftModelVocaTrimJ", DFlash2DraftModelVocaTrimJ)

    setattr(dflash_pkg, _MARKER, True)
