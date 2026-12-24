# SPDX-License-Identifier: Apache-2.0
"""Main-model taps + Eagle3 support for Qwen4 (hyper-connection), for use with
DFlash/DFlash2 speculative decoding.

Reproduces, without touching ``site-packages/vllm``, the target-model changes
Preston Logan's ``apply_dflash2_taps.py`` makes to
``models/qwen4_exp/nvidia/model.py`` (upstream patch by Preston Logan,
https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark, commit
2020f8c51f7de00775e4025660fffc49d3cfcbda):

* ``Qwen4ExpModel`` becomes Eagle3-capable: ``EagleModelMixin`` in its MRO so
  ``set_eagle3_aux_hidden_state_layers`` can record the tapped layers, and the
  outer ``Qwen4ExpForConditionalGeneration`` satisfies ``supports_eagle3()``.
* ``Qwen4ExpModel.forward`` threads an ``aux_hidden_states`` list through the
  tapped decoder layers and returns ``(sample_hidden_states, aux_hidden_states)``.
* Each tapped ``Qwen4ExpDecoderLayer.forward`` captures its ``block_input``
  (the mixed single-stream attention input) with zero extra hyper-connection
  compute.

Mechanism
---------
Runtime class-level overrides (method replacement + MRO mixin), applied in
``register()`` before any model class is resolved. Idempotent: every override
checks for its marker attribute first, so repeated ``load_general_plugins()``
calls in multiple processes are safe.

The overrides are *exact copies* of the clean-build source with the minimal
aux-hidden-state additions spliced in (the same edits the upstream patch
applies to the file). Each override verifies, at install time, that its
expected source anchors are present exactly once and that the resulting source
compiles; a mismatch (e.g. a vLLM update that changes these functions) raises
a loud error at registration instead of failing silently mid-decode.
"""
from __future__ import annotations

import inspect
import logging
import textwrap

from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    SupportsEagle3,
)

_log = logging.getLogger(__name__)
_MARKER = "_qwen4_sm75_dflashvocatrimj_plugin_target"
_PLUGIN_TAG = "[qwen4-sm75-dflashvocatrimj-plugin]"


def _native_aux_support_present(q4) -> bool:
    """Content-based feature detection (no version pinning).

    Returns True when the *installed* vLLM already provides Qwen4Exp
    aux-hidden-state (Eagle3 / dflash tap) support natively, i.e. the upstream
    tap patch has been merged into vLLM itself. Newer vLLM builds merged it, so
    this plugin's source-splicing would be redundant -- and its version-pinned
    anchors would no longer match, crashing every process that loads the plugin.

    We therefore probe the installed source/attributes rather than a version
    string: if native support is present, ``register_target`` no-ops instead of
    injecting. This keeps the plugin working across vLLM updates in both
    directions (older vLLM -> splice anchors; newer/native vLLM -> skip).

    Three independent signals, all required (conservative):
      1. ``EagleModelMixin`` already in ``Qwen4ExpModel.__mro__``.
      2. ``Qwen4ExpModel.forward`` already returns the aux tuple.
      3. ``Qwen4ExpDecoderLayer.forward`` already accepts ``return_aux_hidden_state``.
    """
    exp_model = q4.Qwen4ExpModel
    decoder_layer = q4.Qwen4ExpDecoderLayer

    # 1. EagleModelMixin already mixed in upstream.
    if not any(issubclass(b, EagleModelMixin) for b in exp_model.__mro__[1:]):
        return False

    # 2. model.forward already threads + returns aux_hidden_states.
    try:
        msrc = _source_of(exp_model.forward)
    except Exception:
        return False
    if "return sample_hidden_states, aux_hidden_states" not in msrc:
        return False

    # 3. decoder layer already captures aux via return_aux_hidden_state.
    try:
        lsrc = _source_of(decoder_layer.forward)
    except Exception:
        return False
    if "return_aux_hidden_state" not in lsrc:
        return False

    return True

# --- Anchors in the clean Qwen4ExpDecoderLayer.forward (after dedent) -------
# After textwrap.dedent, the method body is at 4-space indent.
# Capture point: after the HC sequence-parallel gather of ``block_input`` and
# before the layer_type dispatch. Exactly one occurrence expected.
_LAYER_CAPTURE_ANCHOR = (
    "    block_input = sp_all_gather(block_input)[: positions.shape[-1]]\n"
    '    if self.layer_type == "linear_attention":'
)
_LAYER_CAPTURE_REPLACEMENT = (
    "    block_input = sp_all_gather(block_input)[: positions.shape[-1]]\n"
    "    if aux_hidden_states is not None:\n"
    "        aux_hidden_states.append(block_input.clone())\n"
    '    if self.layer_type == "linear_attention":'
)
# Signature anchor: the last keyword arg + closing paren + return type.
_LAYER_SIG_ANCHOR = (
    "    ngram_context: torch.Tensor | None,\n"
    ") -> tuple[torch.Tensor, BlockOutput, torch.Tensor]:"
)
_LAYER_SIG_REPLACEMENT = (
    "    ngram_context: torch.Tensor | None,\n"
    "    aux_hidden_states: list[torch.Tensor] | None = None,\n"
    ") -> tuple[torch.Tensor, BlockOutput, torch.Tensor]:"
)


def register_target(registry) -> None:  # noqa: ARG001 - registry kept for API symmetry
    """Install Qwen4 Eagle3/taps support. No-op if Qwen4 is absent or already done."""
    try:
        from vllm.models.qwen4_exp.nvidia import model as q4
    except Exception:
        return  # Qwen4 not present in this vLLM build

    if getattr(q4, _MARKER, False):
        return

    # Content-based detection: if the installed vLLM already provides aux
    # hidden-state support natively, the injection below is redundant and its
    # version-pinned anchors would no longer match. Skip (no-op) instead.
    if _native_aux_support_present(q4):
        _log.info(
            "%s installed vLLM provides Qwen4Exp aux-hidden-state support "
            "natively; skipping target tap injection (plugin no-op).",
            _PLUGIN_TAG,
        )
        setattr(q4, _MARKER, True)
        return

    exp_model = q4.Qwen4ExpModel
    decoder_layer = q4.Qwen4ExpDecoderLayer
    outer = q4.Qwen4ExpForConditionalGeneration

    _install_layer_capture(decoder_layer)
    _install_model_forward(exp_model)
    _install_interfaces(exp_model, outer)

    _log.info(
        "%s installed vLLM lacks native Qwen4Exp aux support; injecting "
        "target taps via source anchors.",
        _PLUGIN_TAG,
    )
    setattr(q4, _MARKER, True)


def _source_of(fn) -> str:
    """Return the source of a function/method dedented to module level.

    ``inspect.getsource`` on a method returns lines with the class-body indent
    (e.g. 4 spaces). We dedent so the result is a valid standalone module
    fragment that ``compile()`` accepts and ``exec()`` can run.
    """
    import textwrap
    return textwrap.dedent(inspect.getsource(fn))


def _splice_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"[qwen4-sm75-dflashvocatrimj-plugin] anchor check failed for {label}: "
            f"expected 1 occurrence, found {count}. The installed vLLM "
            "differs from the version this plugin was written against; "
            "update the plugin anchors."
        )
    return source.replace(old, new, 1)


def _compile_check(source: str, label: str) -> None:
    try:
        compile(source, f"<qwen4-sm75-dflashvocatrimj-plugin:{label}>", "exec")
    except SyntaxError as exc:
        raise RuntimeError(
            f"[qwen4-sm75-dflashvocatrimj-plugin] generated {label} does not compile: {exc}"
        ) from exc


def _install_layer_capture(decoder_layer) -> None:
    """Replace ``Qwen4ExpDecoderLayer.forward`` with the aux-capturing copy."""
    src = _source_of(decoder_layer.forward)
    src = _splice_once(src, _LAYER_SIG_ANCHOR, _LAYER_SIG_REPLACEMENT, "layer signature")
    src = _splice_once(src, _LAYER_CAPTURE_ANCHOR, _LAYER_CAPTURE_REPLACEMENT, "layer capture")
    _compile_check(src, "decoder layer forward")

    namespace = dict(decoder_layer.forward.__globals__)
    exec(src, namespace)
    decoder_layer.forward = namespace["forward"]


def _install_model_forward(exp_model) -> None:
    """Replace ``Qwen4ExpModel.forward`` with the aux-threading copy.

    Three edits, identical to the upstream patch:
    1. initialize ``aux_hidden_states`` before the layer loop;
    2. pass the list to tapped layers only;
    3. return ``(sample_hidden_states, aux_hidden_states)`` when tapped.
    """
    src = _source_of(exp_model.forward)

    init_anchor = (
        "    last_layer = None\n"
    )
    src = _splice_once(
        src,
        init_anchor,
        init_anchor + "    aux_hidden_states: list[torch.Tensor] = []\n",
        "model aux init",
    )

    pass_anchor = (
        "            ngram_context=ngram_context,\n"
        "        )"
    )
    src = _splice_once(
        src,
        pass_anchor,
        "            ngram_context=ngram_context,\n"
        "            aux_hidden_states=(\n"
        "                aux_hidden_states\n"
        "                if layer_idx in self.aux_hidden_state_layers\n"
        "                else None\n"
        "            ),\n"
        "        )",
        "model aux pass-through",
    )

    ret_anchor = (
        "    self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)\n"
        "    return sample_hidden_states"
    )
    src = _splice_once(
        src,
        ret_anchor,
        "    self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)\n"
        "    if self.aux_hidden_state_layers:\n"
        "        return sample_hidden_states, aux_hidden_states\n"
        "    return sample_hidden_states",
        "model aux return",
    )
    _compile_check(src, "model forward")

    namespace = dict(exp_model.forward.__globals__)
    exec(src, namespace)
    exp_model.forward = namespace["forward"]


def _install_interfaces(exp_model, outer) -> None:
    """Make ``Qwen4ExpModel`` an Eagle3 decoder and the outer class report
    ``supports_eagle3``.

    ``EagleModelMixin`` goes into ``Qwen4ExpModel.__bases__`` (runtime mixin,
    the same mechanism kimi_k3's drafter uses); ``aux_hidden_state_layers``
    defaults to ``()`` from the mixin class attribute, so no ``__init__``
    change is needed. ``SupportsEagle3`` is a runtime-checkable Protocol:
    adding it to the outer class's bases satisfies ``supports_eagle3()``
    (the ``set_aux_hidden_state_layers`` protocol method resolves the decoder
    holder through ``get_language_model()``, which the outer class inherits).
    """
    if not any(issubclass(b, EagleModelMixin) for b in exp_model.__mro__[1:]):
        exp_model.__bases__ = exp_model.__bases__ + (EagleModelMixin,)

    if not getattr(outer, "supports_eagle3", False):
        outer.__bases__ = outer.__bases__ + (SupportsEagle3,)
