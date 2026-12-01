from typing import Literal

from bmfm_targets.models.common.hf_registration import (
    register_automodel_for_maskedLM,
)
from bmfm_targets.models.common.llama import LlamaConfig


class LlamaWithPoolingHeadConfig(LlamaConfig):
    def __init__(
        self,
        classifier_pooling: Literal["cls", "mean"] = "cls",
        num_memory_tokens: int = 0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.classifier_pooling = classifier_pooling
        self.num_memory_tokens = num_memory_tokens


class LlamaForMaskedLMConfig(LlamaConfig):
    def __init__(
        self,
        hidden_act="gelu",
        layer_norm_eps: float = 1e-12,
        num_memory_tokens: int = 0,
        initializer_range: float = 0.02,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.hidden_act = hidden_act
        self.layer_norm_eps = layer_norm_eps
        self.num_memory_tokens = num_memory_tokens
        self.initializer_range = initializer_range
        from bmfm_targets.models.predictive.llama.model import (
            LlamaForMaskedLMModel,
        )

        register_automodel_for_maskedLM(
            config_classes=[self.__class__], lm_classes=[LlamaForMaskedLMModel]
        )


class LlamaForMultiTaskConfig(LlamaWithPoolingHeadConfig):
    """
    Decoder options as in SCBertConfig: `prediction_head_type`, `tie_decoder_weights`,
    `detach_decoder_gradients`, `decoder_projection`. `initializer_range` sets the init
    std of the decoders that initialize themselves (Perceiver, near-identity projections).
    """

    def __init__(
        self,
        hidden_act="gelu",
        layer_norm_eps: float = 1e-12,
        prediction_head_type: str = "standard",
        tie_decoder_weights: bool = False,
        detach_decoder_gradients: bool = False,
        decoder_projection: bool = False,
        initializer_range: float = 0.02,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.hidden_act = hidden_act
        self.layer_norm_eps = layer_norm_eps
        self.prediction_head_type = prediction_head_type
        self.tie_decoder_weights = tie_decoder_weights
        self.detach_decoder_gradients = detach_decoder_gradients
        self.decoder_projection = decoder_projection
        self.initializer_range = initializer_range


class LlamaForSequenceClassification(LlamaWithPoolingHeadConfig):
    def __init__(
        self,
        hidden_act="gelu",
        layer_norm_eps: float = 1e-12,
        classifier_dropout: float = 0.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.hidden_act = hidden_act
        self.layer_norm_eps = layer_norm_eps
        self.classifier_dropout = classifier_dropout
