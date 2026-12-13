"""TokenizerAdapter: loads and validates the tokenizer for a model family.

Combines the generic loader (explicit ``trust_remote_code``, padding fallback, chat template resolution), the model
family's tokenizer expectations (declared by its :class:`~forgellm.models.adapters.base.ModelAdapter`) and the
special-token validation, behind one object so no caller needs to know the order of those steps.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from forgellm.checks import CheckReport
from forgellm.config.model import ModelConfig, TokenizerConfig
from forgellm.log import get_logger
from forgellm.tokenization.loader import TokenizerBundle, load_tokenizer, validate_special_tokens

if TYPE_CHECKING:  # avoid importing the models package at runtime (layering: tokenization sits below models)
    from forgellm.models.adapters.base import ModelAdapter

log = get_logger("tokenization")


class TokenizerAdapter:
    def __init__(self, tokenizer_cfg: TokenizerConfig, model_cfg: ModelConfig, model_adapter: ModelAdapter | None = None) -> None:
        self.tokenizer_cfg = tokenizer_cfg
        self.model_cfg = model_cfg
        self.model_adapter = model_adapter

    def load(self) -> TokenizerBundle:
        """Load the tokenizer and attach the model family's warnings (never raises for warnings)."""
        bundle = load_tokenizer(self.tokenizer_cfg, self.model_cfg)
        if self.model_adapter is not None:
            for w in self.model_adapter.tokenizer_warnings(bundle.tokenizer):
                bundle.warnings.append(w)
                log.warning(w)
        return bundle

    def validate(self, bundle: TokenizerBundle, *, need_bos: bool | None = None, need_eos: bool = True) -> CheckReport:
        """EOS/BOS/pad/fast-tokenizer checks. ``need_bos`` defaults to ``tokenizer.add_bos == 'always'``."""
        if need_bos is None:
            need_bos = self.tokenizer_cfg.add_bos == "always"
        return validate_special_tokens(bundle.tokenizer, need_bos=need_bos, need_eos=need_eos)
