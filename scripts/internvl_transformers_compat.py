"""Compat shims for InternVL remote-code models on transformers >=5."""

from __future__ import annotations


def apply() -> None:
    from transformers.modeling_utils import PreTrainedModel

    if getattr(PreTrainedModel, "_esd_internvl_compat", False):
        return

    _orig_init = PreTrainedModel.__init__

    def _patched_init(self, config, *args, **kwargs):
        _orig_init(self, config, *args, **kwargs)
        if not hasattr(self, "all_tied_weights_keys"):
            getter = getattr(self, "get_expanded_tied_weights_keys", None)
            if callable(getter):
                self.all_tied_weights_keys = getter(all_submodels=False)
            else:
                self.all_tied_weights_keys = {}

    PreTrainedModel.__init__ = _patched_init
    PreTrainedModel._esd_internvl_compat = True
