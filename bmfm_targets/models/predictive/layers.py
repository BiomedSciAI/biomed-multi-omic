import logging
import math

logger = logging.getLogger(__name__)
from functools import partial

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers.activations import ACT2FN
from transformers.configuration_utils import PretrainedConfig

from bmfm_targets.config import FieldInfo, LabelColumnInfo, SCModelConfigBase
from bmfm_targets.training.metrics import masked_mean

from ..model_utils import (
    MaskedLMOutputWithEmbeddings,
    SequenceClassifierOutputWithEmbeddings,
)


def extract_field_embeddings(
    embeddings_module: nn.Module, config: SCModelConfigBase
) -> dict[str, nn.Embedding] | None:
    """
    Collect the field embedding layers a decoder can tie its weight to.

    Args:
    ----
        embeddings_module: Module containing field-specific embedding layers
        config: Model config with fields and tie_decoder_weights flag

    Returns:
    -------
        Dict mapping field names to their nn.Embedding, or None if tying disabled
    """
    # Not transformers' tie_word_embeddings: released checkpoints pickle that as True
    if not getattr(config, "tie_decoder_weights", False):
        return None

    embeddings = {}
    for field in config.fields:
        embedding_layer = getattr(
            embeddings_module, f"{field.field_name}_embeddings", None
        )
        if isinstance(embedding_layer, nn.Embedding):
            embeddings[field.field_name] = embedding_layer

    return embeddings if embeddings else None


def resolve_tied_weight(source: nn.Module | nn.Parameter) -> nn.Parameter:
    return source.weight if isinstance(source, nn.Module) else source


class NearIdentityLinear(nn.Linear):
    """
    Square projection initialized to identity plus noise, so Adam sees a nonzero gradient
    from the first step. Initializes itself as a leaf module, which transformers 5 always
    visits; it can skip a parent that owns no parameters of its own.
    """

    def __init__(self, dim: int, std: float):
        self.__dict__["init_std"] = std
        super().__init__(dim, dim, bias=False)

    def reset_parameters(self) -> None:
        if getattr(self.weight, "_is_hf_initialized", False):
            return
        with torch.no_grad():
            self.weight.copy_(
                torch.eye(
                    *self.weight.shape,
                    dtype=self.weight.dtype,
                    device=self.weight.device,
                )
                + torch.randn_like(self.weight) * self.init_std
            )


class TiedWeightMixin:
    """Exposes ``self.weight`` from a tied embedding without registering it on this module."""

    def _tie_weight(self, source: nn.Module | nn.Parameter) -> None:
        # Kept out of _parameters/_buffers and read live: transformers 5 from_pretrained
        # replaces the embedding's Parameter object, which would strand a registered alias.
        self.__dict__["_tied_source"] = source

    @property
    def is_tied(self) -> bool:
        return self.__dict__.get("_tied_source") is not None

    def __getattr__(self, name: str):
        if name == "weight" and self.__dict__.get("_tied_source") is not None:
            return resolve_tied_weight(self.__dict__["_tied_source"])
        return super().__getattr__(name)


class SCEmbeddingsLayer(nn.Module):
    """
    Construct the embeddings from field specific embeddings.

    Attributes
    ----------
        config:  class instance with the configuration to build a new model.

    """

    def __init__(self, config: SCModelConfigBase):
        """
        Init embeddings layer.

        Args:
        ----
            config (SCBertConfig): A SCBertConfig class instance with the configuration to build a new model.

        """
        super().__init__()
        self.config = config
        assert self.config.fields is not None
        for field in self.config.fields:
            if field.is_input:
                self.create_field_embedding_layer(config, field)

        self.position_embedding_type = config.position_embedding_type
        if self.position_embedding_type is not None:
            self.create_position_embedding_layer(config)

        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def create_position_embedding_layer(self, config):
        if self.position_embedding_type == "absolute":
            self.position_embeddings = nn.Embedding(
                config.max_position_embeddings, config.hidden_size
            )
            self.register_buffer(
                "position_ids",
                torch.arange(config.max_position_embeddings).expand((1, -1)),
                persistent=False,
            )

        elif self.position_embedding_type == "sinusoidal":
            self.position_embeddings = nn.Embedding(
                config.max_position_embeddings, config.hidden_size
            )
            self.sinusoidal_position_embeddings(
                config.max_position_embeddings,
                config.hidden_size,
                self.position_embeddings.weight,
            )
            self.register_buffer(
                "position_ids",
                torch.arange(config.max_position_embeddings).expand((1, -1)),
                persistent=False,
            )
        else:
            raise ValueError(
                "Unknown position embedding type. Should be either 'absolute' or 'sinusoidal'"
            )

    def create_field_embedding_layer(self, config, field: FieldInfo):
        if field.tokenization_strategy == "continuous_value_encoder":
            embedding_layer = self.make_continuous_value_encoder_layer(config, field)
            setattr(self, field.field_name + "_embeddings", embedding_layer)

        elif field.pretrained_embedding is not None:
            self.create_field_embedding_layer_with_pretrained_embeddings(config, field)
        else:
            embedding_layer = nn.Embedding(
                field.vocab_size, config.hidden_size, padding_idx=config.pad_token_id
            )
            setattr(self, field.field_name + "_embeddings", embedding_layer)

    def make_continuous_value_encoder_layer(self, config, field: FieldInfo):
        default_kind = "mlp_with_special_token_embedding"
        if field.encoder_kwargs is not None:
            kwargs = {**field.encoder_kwargs}
            kind = kwargs.pop("kind", default_kind)
        else:
            kind = default_kind
            kwargs = {}

        if kind == "mlp":
            return ContinuousValueEncoder(config, **kwargs)
        if kind == "mlp_with_special_token_embedding":
            return ContinuousValueEncoderWithSpecialTokenEmbeddings(
                config, field, **kwargs
            )
        if kind == "scale_adapt":
            return ScaleAdaptEncoder(config, field, **kwargs)
        raise ValueError(
            'Continuous value "kind" should be in '
            f"[mlp, scale_adapt, mlp_with_special_token_embedding], not {kwargs['kind']}"
        )

    def create_field_embedding_layer_with_pretrained_embeddings(self, config, field):
        pretrained_embeddings = torch.from_numpy(
            field.pretrained_embedding.load_pretrained_embeddings().values
        )
        logger.info(f"loading pre computed embeddings for field {field}")
        logger.info(f"loading pre computed from {field.pretrained_embedding.filename}")

        frozen_indices_embedding = (
            field.pretrained_embedding.embedding_indices_to_freeze
        )
        indices_pre_computed = field.pretrained_embedding.pre_trained_indices_to_use
        logger.info(f"number of frozen indices {len(frozen_indices_embedding)}")
        embedding_layer = nn.Embedding(
            field.vocab_size,
            pretrained_embeddings.shape[1],
            padding_idx=config.pad_token_id,
        )
        logger.info(f"size of embedding layer {embedding_layer.weight.shape}")
        embedding_layer.weight.data[frozen_indices_embedding] = pretrained_embeddings[
            indices_pre_computed
        ].type(embedding_layer.weight.dtype)
        embedding_layer.weight.register_hook(
            partial(set_grad_to_zero, indices=frozen_indices_embedding)
        )
        setattr(
            self,
            field.field_name + "_embeddings",
            embedding_layer,
        )
        setattr(
            self,
            field.field_name + "_embeddings_projection",
            nn.Linear(pretrained_embeddings.shape[1], config.hidden_size),
        )

    def sinusoidal_position_embeddings(
        self, max_position_embeddings, hidden_size, embeddings
    ):
        """
        Create sinusoidal embeddings.

        Args:
        ----
            max_position_embeddings (int): The maximum number of positions.
            hidden_size (int): The hidden size.
            embeddings (torch.Tensor): A torch tensor with shape [max_position_embeddings, hidden_size] containing the embeddings.

        Returns:
        -------
            torch.Tensor: A torch tensor with shape [max_position_embeddings, hidden_size] containing the sinusoidal embeddings.

        """
        position_ids = torch.arange(max_position_embeddings).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, hidden_size, 2) * -(math.log(10000.0) / hidden_size)
        )
        embeddings.requires_grad = False
        embeddings[:, 0::2] = torch.sin(position_ids * div_term)
        embeddings[:, 1::2] = torch.cos(position_ids * div_term)
        embeddings.detach_()

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Forward pass of the embeddings layer.

        Args:
        ----
            input_ids (torch.Tensor): A torch tensor with shape [batch_size, num_fields, seq_length] containing the input ids.
            position_ids (torch.LongTensor | None): position ids. Default, None
            inputs_embeds: (torch.Tensor | None) precalculated embeddings. If supplied,
                bypasses logic of this module. Default, None.

        Returns:
        -------
            torch.Tensor: A torch tensor with shape [batch_size, _, hidden_size] containing the embeddings.

        """
        if inputs_embeds is not None:
            return inputs_embeds
        embeddings = []
        assert self.config.fields is not None
        # works as is, but should be refactored a little bit, its a bit messy
        input_fields = [field for field in self.config.fields if field.is_input]
        for i, field in enumerate(input_fields):
            embeds = self.calculate_field_embedding(input_ids, i, field)
            embeddings.append(embeds)
        seq_length = input_ids.size(2)

        updated_embeddings = torch.sum(torch.stack(embeddings, dim=2), dim=2)
        if self.position_embedding_type is not None:
            if position_ids is None:
                position_ids = self.position_ids[:, :seq_length]
            else:
                assert (
                    position_ids.size(1) == seq_length
                ), "Position IDs passed to SCEmbeddingsLayer have shape {} and should have shape {}".format(
                    position_ids.size(), seq_length
                )
            position_embeddings = self.position_embeddings(position_ids)
            updated_embeddings += position_embeddings

        updated_embeddings = self.LayerNorm(updated_embeddings)
        updated_embeddings = self.dropout(updated_embeddings)
        return updated_embeddings

    def calculate_field_embedding(
        self, input_ids: torch.Tensor, i: int, field: FieldInfo
    ):
        if field.pretrained_embedding is not None:
            embeds = getattr(self, field.field_name + "_embeddings")(
                input_ids[:, i, :].int()
            )
            return getattr(self, field.field_name + "_embeddings_projection")(embeds)
        if field.tokenization_strategy == "continuous_value_encoder":
            return getattr(self, field.field_name + "_embeddings")(
                input_ids[:, i, :].float()
            )
        return getattr(self, field.field_name + "_embeddings")(input_ids[:, i, :].int())


class SCIntermediate(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.intermediate_size)
        if isinstance(config.hidden_act, str):
            self.intermediate_act_fn = ACT2FN[config.hidden_act]
        else:
            self.intermediate_act_fn = config.hidden_act

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.intermediate_act_fn(hidden_states)
        return hidden_states


class SCOutput(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.intermediate_size, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(
        self, hidden_states: torch.Tensor, input_tensor: torch.Tensor
    ) -> torch.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


def set_grad_to_zero(grads, indices):
    """
    Set gradients to zero for given indices.
    This ability is created for freezing only part of the embedding layer during training
    in instances when there are only partial pre computed embeddings available and the rest should be learned.

    Args:
    ----
        grads: the gradients accessed with register_hook
        indices: the indices to set to zero.

    """
    grads.data[indices] *= 0


def get_embeddings_from_outputs(
    outputs: SequenceClassifierOutputWithEmbeddings | MaskedLMOutputWithEmbeddings,
    attention_mask: torch.Tensor,
    pooling_method: str | int | list[int | str],
) -> torch.Tensor:
    """
    Get embeddings from model outputs based on requested pooling method.

    Args:
    ----
        outputs (SequenceClassifierOutputWithEmbeddings | MaskedLMOutputWithEmbeddings): model output from __call__
        attention_mask (torch.Tensor): attention_mask for mean pooling so that only real tokens contribute
        pooling_method (str | int | list[int | str]): requested pooling method. Can be:
            - str: "pooling_layer", "first_token", or "mean_pooling"
            - int: token position (e.g., 0 for CLS, 1 for first gene)
            - list[int | str]: mix of positions and pooling methods to concatenate
                Examples: [0, 1, 2], ["pooling_layer", "mean_pooling"],
                         [0, "pooling_layer", 1, "mean_pooling"]

    Raises:
    ------
        ValueError: if invalid pooling method requested

    Returns:
    -------
        torch.Tensor: embeddings for the batch
            - Single method: (batch_size, hidden_size)
            - List of N methods: (batch_size, N * hidden_size)

    """
    if pooling_method == "pooling_layer":
        return outputs.embeddings
    assert outputs.hidden_states is not None, "hidden_states required for this method"
    # A bare tensor is the last layer itself (LlamaForMaskedLM); [-1] would pick a sample
    hidden_states = outputs.hidden_states
    last = (
        hidden_states if isinstance(hidden_states, torch.Tensor) else hidden_states[-1]
    )

    def one(method):
        if method == "pooling_layer":
            return outputs.embeddings
        if method == "first_token":
            return last[:, 0, :]
        if method == "mean_pooling":
            # everything except the CLS token
            return masked_mean(last[:, 1:, :], attention_mask[:, 1:])
        if isinstance(method, int):
            return last[:, method, :]
        raise ValueError(
            f"Unsupported pooling method: {method}. "
            f"Expected int, 'pooling_layer', 'first_token', or 'mean_pooling'"
        )

    if isinstance(pooling_method, list):
        return torch.cat([one(m) for m in pooling_method], dim=1)
    return one(pooling_method)


class SCSelfOutput(nn.Module):
    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(
        self, hidden_states: torch.Tensor, input_tensor: torch.Tensor
    ) -> torch.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


class SCPooler(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.pooling = getattr(config, "classifier_pooling", "cls")
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.activation = nn.Tanh()

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor = None
    ) -> torch.Tensor:
        if self.pooling == "cls":
            pooled = hidden_states[:, 0]
        elif self.pooling == "mean":
            if attention_mask is None:
                raise ValueError("attention_mask is required for mean pooling")
            pooled = (hidden_states * attention_mask.unsqueeze(-1)).sum(
                dim=1
            ) / attention_mask.sum(dim=1, keepdim=True).clamp(min=1e-9)
        else:
            raise ValueError(f"Unsupported pooling method: {self.pooling}")

        pooled_output = self.dense(pooled)
        return self.activation(pooled_output)


def _check_tied_width(source: nn.Module | nn.Parameter, width: int) -> None:
    embedding_width = resolve_tied_weight(source).shape[1]
    if embedding_width != width:
        raise ValueError(
            f"Tied embedding width {embedding_width} != decoder width {width}: "
            "tie_decoder_weights cannot be combined with bottleneck_dim"
        )


def make_field_decoder(
    config,
    field_name: str,
    decode_mode: str,
    output_dim: int = 1,
    embedding_weight: nn.Parameter | None = None,
    **kwargs,
) -> nn.Module:
    # Routing keys are read by SCBaseFieldDecoder, not by the decoders
    decode_from = kwargs.pop("decode_from", "sequence")
    kwargs.pop("vocab_field", None)
    num_decode_tokens = len(decode_from) if isinstance(decode_from, list) else 1

    if decode_mode in ("regression", "is_zero"):
        return FieldDecoder(config, num_decode_tokens=num_decode_tokens, **kwargs)
    elif decode_mode in ("mvc_regression", "mvc_is_zero"):
        return MVCFieldDecoder(config, **kwargs)
    elif decode_mode == "token_scores":
        if output_dim == 1:
            raise ValueError(
                f"Cannot use `token_scores` mode with vocab_size=1 for: {field_name}"
            )
        if output_dim is None:
            raise ValueError(
                f"Cannot use `token_scores` mode without setting vocab size for field: {field_name}"
            )
        return FieldDecoder(
            config,
            output_dim,
            embedding_weight=embedding_weight,
            num_decode_tokens=num_decode_tokens,
            **kwargs,
        )
    elif decode_mode == "wced":
        assert output_dim > 1
        num_outputs_per_target = len(kwargs["logit_outputs"])
        bottleneck_dim = kwargs.get("bottleneck_dim")
        if kwargs.get("use_perceiver", False):
            if decode_from != "sequence":
                raise ValueError(
                    "use_perceiver reads the first num_cls_tokens positions itself; "
                    f"do not also set decode_from (got {decode_from!r})"
                )
            perceiver_keys = ("num_cls_tokens", "num_decoder_layers", "num_heads")
            return PerceiverWCEDDecoder(
                config,
                output_dim,
                num_outputs_per_target,
                embedding_weight=embedding_weight,
                bottleneck_dim=bottleneck_dim,
                **{k: kwargs[k] for k in perceiver_keys if k in kwargs},
            )
        return FieldDecoder(
            config,
            output_dim,
            num_outputs_per_target,
            embedding_weight=embedding_weight,
            bottleneck_dim=bottleneck_dim,
            num_decode_tokens=num_decode_tokens,
        )
    else:
        raise ValueError(f"Unsupported decode mode: {decode_mode}")


class PerceiverCrossAttentionLayer(nn.Module):
    """
    Pre-norm Perceiver IO block: fixed gene queries cross-attend to K CLS tokens, then a
    GELU feed-forward refines the per-gene state. There is no W_Q (the gene identity
    vectors are the queries) and no dropout.
    """

    def __init__(self, hidden_size: int, num_heads: int, ffn_ratio: int = 4):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(
                f"num_heads ({num_heads}) must divide hidden_size ({hidden_size})"
            )
        self.num_heads = num_heads
        self.d_head = hidden_size // num_heads
        self.W_K = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_V = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_O = nn.Linear(hidden_size, hidden_size, bias=False)
        self.norm_kv = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * ffn_ratio),
            nn.GELU(),
            nn.Linear(hidden_size * ffn_ratio, hidden_size),
        )
        self.norm_ffn = nn.LayerNorm(hidden_size)

    def forward(
        self, gene_state: Tensor, cls_tokens: Tensor, queries: Tensor
    ) -> Tensor:
        """gene_state [B, V, D], cls_tokens [B, K, D], queries [V, H, d_head] -> [B, V, D]."""
        B, K, _ = cls_tokens.shape
        kv = self.norm_kv(cls_tokens)
        keys = self.W_K(kv).view(B, K, self.num_heads, self.d_head)
        values = self.W_V(kv).view(B, K, self.num_heads, self.d_head)
        scores = torch.einsum("vhd,bkhd->bvhk", queries, keys) * self.d_head**-0.5
        attended = torch.einsum("bvhk,bkhd->bvhd", scores.softmax(dim=-1), values)
        gene_state = gene_state + self.W_O(attended.reshape(*gene_state.shape))
        return gene_state + self.ffn(self.norm_ffn(gene_state))


class PerceiverWCEDDecoder(TiedWeightMixin, nn.Module):
    """
    Perceiver IO WCED decoder. Each gene's identity vector (its row of a ``[V, D]``
    matrix, owned or tied to the gene embedding) cross-attends to the first
    ``num_cls_tokens`` hidden states and is then scored against itself, through an
    adapter giving N vectors per gene when N > 1. Returns ``[B, 1, V, N]`` (``[B, 1, V]``
    if N == 1), the shape of a FieldDecoder read from a single token.
    """

    def __init__(
        self,
        config,
        vocab_size: int,
        num_outputs_per_target: int,
        num_cls_tokens: int = 4,
        num_decoder_layers: int = 2,
        num_heads: int | None = None,
        embedding_weight: nn.Module | nn.Parameter | None = None,
        bottleneck_dim: int | None = None,
        ffn_ratio: int = 4,
    ):
        super().__init__()
        if not 1 <= num_decoder_layers <= 4:
            raise ValueError(
                f"num_decoder_layers must be between 1 and 4, got {num_decoder_layers}"
            )
        if bottleneck_dim is not None and bottleneck_dim > config.hidden_size:
            raise ValueError(
                f"Bottleneck dimension ({bottleneck_dim}) cannot exceed hidden_size ({config.hidden_size})"
            )
        self.num_outputs_per_target = num_outputs_per_target
        self.num_cls_tokens = num_cls_tokens
        self.detach_gradients = getattr(config, "detach_decoder_gradients", False)
        self.initializer_range = getattr(config, "initializer_range", 0.02)
        dim = bottleneck_dim or config.hidden_size
        self.bottleneck_proj = (
            nn.Linear(config.hidden_size, dim, bias=False) if bottleneck_dim else None
        )
        if embedding_weight is not None:
            _check_tied_width(embedding_weight, dim)
            self._tie_weight(embedding_weight)
        else:
            self.weight = nn.Parameter(torch.empty(vocab_size, dim))
        num_heads = num_heads or getattr(config, "num_attention_heads", 8)
        self.layers = nn.ModuleList(
            PerceiverCrossAttentionLayer(dim, num_heads, ffn_ratio)
            for _ in range(num_decoder_layers)
        )
        N = num_outputs_per_target
        self.adapter = nn.Linear(dim, dim * N, bias=False) if N > 1 else None
        self.bias = nn.Parameter(
            torch.zeros(vocab_size, N) if N > 1 else torch.zeros(vocab_size)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # nn.init.* only: transformers 5 guards these so weights loaded from a checkpoint are kept
        if not self.is_tied:
            nn.init.normal_(self.weight, std=self.initializer_range)
        if self.adapter is not None:
            nn.init.normal_(self.adapter.weight, std=self.initializer_range)
        nn.init.zeros_(self.bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.size(1) < self.num_cls_tokens:
            raise ValueError(
                f"Perceiver decoder needs {self.num_cls_tokens} leading CLS positions, "
                f"got a sequence of length {hidden_states.size(1)}"
            )
        cls_tokens = hidden_states[:, : self.num_cls_tokens, :]
        if self.bottleneck_proj is not None:
            cls_tokens = self.bottleneck_proj(cls_tokens)
        # Stop-gradient blocks the decoder->embedding path; the CLS path stays attached
        weight = self.weight.detach() if self.detach_gradients else self.weight
        queries = weight.view(weight.shape[0], self.layers[0].num_heads, -1)
        gene_state = weight.expand(hidden_states.size(0), -1, -1)
        for layer in self.layers:
            gene_state = layer(gene_state, cls_tokens, queries)
        if self.adapter is None:
            scores = torch.einsum("bvd,vd->bv", gene_state, weight)
        else:
            per_output = self.adapter(gene_state).view(
                *gene_state.shape[:2], self.num_outputs_per_target, -1
            )
            scores = torch.einsum("bvnd,vd->bvn", per_output, weight)
        return (scores + self.bias).unsqueeze(1)


class FieldDecoder(TiedWeightMixin, nn.Module):
    """
    Linear decoder over a vocabulary, optionally tied to that vocabulary's embeddings.

    Untied, it keeps the flat ``[V*N, D]`` weight and ``[V*N]`` bias of the original
    nn.Linear decoder, so existing checkpoints load unchanged. Tied, the N outputs share
    one ``[V, D]`` matrix: an adapter maps each token to N query vectors (or N per-head
    projections transform the matrix) and the bias is ``[V, N]``, or ``[V]`` if N == 1.
    With ``num_decode_tokens`` K > 1 it decodes K tokens concatenated (``forward_from_indices``).
    """

    def __init__(
        self,
        config: SCModelConfigBase,
        output_size: int = 1,
        num_outputs_per_target: int = 1,
        embedding_weight: nn.Module | nn.Parameter | None = None,
        bottleneck_dim: int | None = None,
        num_decode_tokens: int = 1,
    ):
        super().__init__()
        self.output_size = output_size
        self.num_outputs_per_target = N = num_outputs_per_target
        self.detach_gradients = getattr(config, "detach_decoder_gradients", False)
        if bottleneck_dim is not None and bottleneck_dim > config.hidden_size:
            raise ValueError(
                f"Bottleneck dimension ({bottleneck_dim}) cannot exceed hidden_size ({config.hidden_size})"
            )
        dim = bottleneck_dim or config.hidden_size
        self.bottleneck_proj = (
            nn.Linear(config.hidden_size, dim, bias=False) if bottleneck_dim else None
        )

        tied = embedding_weight is not None
        if tied:
            _check_tied_width(embedding_weight, dim)
            self._tie_weight(embedding_weight)
        projection = getattr(config, "decoder_projection", False) and tied
        per_head = projection and N > 1
        if per_head and num_decode_tokens > 1:
            raise ValueError(
                "decoder_projection with several logit_outputs decodes a single token: "
                "use an int decode_from, not a list"
            )
        std = getattr(config, "initializer_range", 0.02)
        self.head_projections = (
            nn.ModuleList(NearIdentityLinear(dim, std) for _ in range(N))
            if per_head
            else None
        )
        self.decoder_proj = (
            NearIdentityLinear(dim, std) if projection and not per_head else None
        )
        self.adapter = (
            nn.Linear(dim * num_decode_tokens, dim * N, bias=False)
            if tied and not per_head and (N > 1 or num_decode_tokens > 1)
            else None
        )
        if not tied:
            self.weight = nn.Parameter(
                torch.empty(output_size * N, dim * num_decode_tokens)
            )
            self.bias = nn.Parameter(torch.empty(output_size * N))
        else:
            self.bias = nn.Parameter(
                torch.empty(output_size, N) if N > 1 else torch.empty(output_size)
            )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # nn.init.* only: transformers 5 guards these so weights loaded from a checkpoint are kept
        if not self.is_tied:
            # nn.Linear's own init, RNG draws included: models with no _init_weights (Llama)
            # build exactly the decoder they built when FieldDecoder was an nn.Linear
            nn.Linear.reset_parameters(self)
        nn.init.zeros_(self.bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.bottleneck_proj is not None:
            hidden_states = self.bottleneck_proj(hidden_states)
        return self._decode(hidden_states)

    def forward_from_indices(
        self, hidden_states: torch.Tensor, indices: list[int]
    ) -> torch.Tensor:
        """Decode the tokens at ``indices`` concatenated: [B, L, D] -> [B, 1, V(, N)]."""
        tokens = hidden_states[:, indices, :]
        if self.bottleneck_proj is not None:
            tokens = self.bottleneck_proj(
                tokens
            )  # compress each token, then concatenate
        return self._decode(tokens.reshape(tokens.size(0), 1, -1))

    def _decode(self, hidden_states: torch.Tensor) -> torch.Tensor:
        weight = self.weight.detach() if self.detach_gradients else self.weight

        if self.head_projections is not None:
            outputs = [
                torch.matmul(hidden_states, proj(weight).t())
                for proj in self.head_projections
            ]
            return torch.stack(outputs, dim=-1) + self.bias

        if self.decoder_proj is not None:
            weight = self.decoder_proj(weight)

        if self.adapter is not None:
            queries = self.adapter(hidden_states).view(
                *hidden_states.shape[:-1], self.num_outputs_per_target, -1
            )
            # [..., N, D] @ [D, V] -> [..., N, V] -> [..., V, N]
            output = torch.matmul(queries, weight.t()).swapaxes(-1, -2)
            if self.num_outputs_per_target == 1:
                return output.squeeze(-1) + self.bias
            return output.add_(self.bias)

        output = F.linear(hidden_states, weight, self.bias)
        if self.num_outputs_per_target > 1:
            output = output.view(
                *output.shape[:-1], self.output_size, self.num_outputs_per_target
            )
        return output

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        self._convert_state_dict_layout(state_dict, prefix)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _convert_state_dict_layout(self, state_dict, prefix) -> None:
        """Rewrite another decoder layout into this one; every conversion is exact."""
        V, N = self.output_size, self.num_outputs_per_target
        weight_key, adapter_key, bias_key = (
            prefix + "weight",
            prefix + "adapter.weight",
            prefix + "bias",
        )
        head_bias_keys = [f"{prefix}head_biases.{n}" for n in range(N)]
        if all(k in state_dict for k in head_bias_keys):
            state_dict[bias_key] = torch.stack(
                [state_dict.pop(k) for k in head_bias_keys], dim=-1
            )
        bias = state_dict.get(bias_key)
        if not self.is_tied:
            # Untied decoders from pre-release builds carried an adapter. Fold it into the
            # flat weight: out[v, n] = w_v . (A_n h) = (A_n^T w_v) . h
            if adapter_key in state_dict and weight_key in state_dict:
                adapter = state_dict.pop(adapter_key)
                weight = state_dict[weight_key]
                state_dict[weight_key] = torch.einsum(
                    "vd,ndk->vnk", weight, adapter.view(N, weight.shape[1], -1)
                ).reshape(V * N, -1)
            if bias is not None and bias.ndim == 2:
                state_dict[bias_key] = bias.reshape(-1)
        elif self.bias.ndim == 2:
            if bias is not None and bias.ndim == 1 and bias.numel() == V * N:
                state_dict[bias_key] = bias.view(V, N)
            elif bias is not None and bias.ndim == 1 and bias.numel() == V:
                state_dict[bias_key] = bias.unsqueeze(1).expand(V, N).clone()


class MVCFieldDecoder(nn.Module):
    def __init__(
        self,
        config: SCModelConfigBase,
        architecture: str = "inner product",
    ):
        super().__init__()

        self.architecture = architecture
        self.query_activation_fn = nn.Sigmoid()
        self.hidden_activation_fn = nn.PReLU()

        if architecture == "inner product":
            self.gene_to_query = nn.Linear(config.hidden_size, config.hidden_size)
            self.projection_matrix = nn.Linear(
                config.hidden_size, config.hidden_size, bias=False
            )

        elif architecture == "concat query":
            self.gene_to_query = nn.Linear(config.hidden_size, config.hidden_size)
            self.fc1 = nn.Linear(
                config.hidden_size + config.hidden_size, config.hidden_size
            )
            self.fc2 = nn.Linear(config.hidden_size, 1)

        elif architecture == "sum query":
            self.gene_to_query = nn.Linear(config.hidden_size, config.hidden_size)
            self.fc1 = nn.Linear(
                config.hidden_size + config.hidden_size, config.hidden_size
            )
            self.fc2 = nn.Linear(self.config.hidden_size, 1)  # Final output size 1

        else:
            raise ValueError(f"Unknown architecture: {architecture}")

    def forward(self, cell_embedding: Tensor, mvc_query_embeddings: Tensor) -> Tensor:
        query_vectors = self.query_activation_fn(
            self.gene_to_query(mvc_query_embeddings)
        )

        if "inner product" in self.architecture:
            cell_embedding = cell_embedding.unsqueeze(2)
            return torch.bmm(self.projection_matrix(query_vectors), cell_embedding)
        elif self.architecture == "concat query":
            cell_embedding_expanded = cell_embedding.unsqueeze(1).expand(
                -1, mvc_query_embeddings.size(1), -1
            )
            combined = torch.cat([cell_embedding_expanded, query_vectors], dim=2)
            hidden = self.hidden_activation_fn(self.fc1(combined))
            return self.fc2(hidden)

        elif self.architecture == "sum query":
            cell_embedding_expanded = cell_embedding.unsqueeze(1)
            combined = cell_embedding_expanded + query_vectors
            hidden = self.hidden_activation_fn(self.fc1(combined))
            return self.fc2(hidden)

        else:
            raise ValueError(f"Unknown architecture: {self.architecture}")


class LabelDecoder(nn.Module):
    def __init__(
        self,
        config: SCModelConfigBase,
        label_column: LabelColumnInfo,
    ):
        super().__init__()
        output_size = label_column.output_size
        cls = nn.Linear(config.hidden_size, output_size)
        cls.bias = nn.Parameter(torch.zeros(output_size))
        self.decode_from = label_column.decode_from
        if label_column.gradient_reversal_coefficient is not None:
            self.decoder = nn.Sequential(
                GradientReversal(label_column.gradient_reversal_coefficient), cls
            )
        else:
            self.decoder = cls

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.decoder.forward(hidden_states)


class SCBaseFieldDecoder(nn.Module):
    def __init__(self, config, embeddings: dict[str, nn.Embedding] | None = None):
        super().__init__()
        self.config = config
        self.field_decoders = nn.ModuleDict()
        self.decoder_sources = {}  # decode_from of each decoder
        should_tie = getattr(config, "tie_decoder_weights", False)

        for field in filter(lambda f: f.is_decode, self.config.fields):
            for decode_mode, decoder_kwargs in field.decode_modes.items():
                if decode_mode == "token_scores":
                    output_dim = field.vocab_size
                elif decode_mode == "wced":
                    vocab_field = [
                        f
                        for f in self.config.fields
                        if f.field_name == decoder_kwargs["vocab_field"]
                    ][0]
                    output_dim = vocab_field.vocab_size
                else:
                    output_dim = 1

                # Only vocabulary-valued outputs can tie; wced decodes vocab_field's vocabulary
                field_decoder_name = f"{field.field_name}_{decode_mode}"
                embedding_weight = None
                tie_field = decoder_kwargs.get("vocab_field", field.field_name)
                if should_tie and decode_mode in ("token_scores", "wced"):
                    embedding_weight = (embeddings or {}).get(tie_field)
                    if embedding_weight is None:
                        logger.warning(
                            f"tie_decoder_weights is set but {field_decoder_name} is NOT "
                            f"tied: field '{tie_field}' has no nn.Embedding, or "
                            f"{type(self).__name__} was built without embeddings (only "
                            "the SCBert and Llama multitask models tie)"
                        )

                field_decoder = make_field_decoder(
                    config=config,
                    field_name=field.field_name,
                    decode_mode=decode_mode,
                    output_dim=output_dim,
                    embedding_weight=embedding_weight,
                    **decoder_kwargs,
                )

                self.field_decoders[field_decoder_name] = field_decoder
                self.decoder_sources[field_decoder_name] = decoder_kwargs.get(
                    "decode_from", "sequence"
                )

    def forward(
        self,
        hidden_states: torch.Tensor,
        pooled_output: torch.Tensor | None = None,
        mvc_query_embeddings: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        field_logits = {}
        for field_decoder_name, field_decoder in self.field_decoders.items():
            source = self.decoder_sources.get(field_decoder_name, "sequence")
            if "mvc" in field_decoder_name:
                field_name = field_decoder_name.split("_")[0]
                # MVC decoders MUST always produce output when configured
                if (
                    mvc_query_embeddings is None
                    or field_name not in mvc_query_embeddings
                ):
                    raise ValueError(
                        f"MVC decoder '{field_decoder_name}' is configured but mvc_query_embeddings "
                        f"for field '{field_name}' not provided. Ensure the field has is_input=True "
                        f"and is being processed correctly."
                    )
                field_logits[field_decoder_name] = field_decoder(
                    pooled_output, mvc_query_embeddings[field_name]
                )
            elif source == "pooled":
                field_logits[field_decoder_name] = field_decoder(pooled_output)
            elif isinstance(source, int | list):
                # One token or several concatenated, kept as a length-1 sequence
                indices = source if isinstance(source, list) else [source]
                field_logits[field_decoder_name] = field_decoder.forward_from_indices(
                    hidden_states, indices
                )
            else:  # "sequence"; the Perceiver also slices its own CLS tokens from here
                field_logits[field_decoder_name] = field_decoder(hidden_states)

        return field_logits


class SCClassificationDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.label_decoders = nn.ModuleDict()

        # Handle case where label_columns is None (e.g., pure MLM models)
        if self.config.label_columns is not None:
            for label_column in self.config.label_columns:
                label_decoder = LabelDecoder(config, label_column)
                self.label_decoders[label_column.label_column_name] = label_decoder

    def forward(
        self, pooled_output: torch.Tensor, sequence_output: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        label_logits = {}
        for label_decoder_name, label_decoder in self.label_decoders.items():
            if hasattr(label_decoder, "decode_from") and isinstance(
                label_decoder.decode_from, int
            ):
                decode_from_tensor = sequence_output[:, label_decoder.decode_from, :]
            else:
                decode_from_tensor = pooled_output
            label_logits[label_decoder_name] = label_decoder(decode_from_tensor)
        return label_logits


# kept only for artifact compatibility
class SCLMFieldDecoder(SCBaseFieldDecoder):
    pass


# kept only for artifact compatibility
class SCLabelFieldDecoder(SCBaseFieldDecoder):
    pass


class SCPredictionHeadTransform(nn.Module):
    def __init__(self, config: SCModelConfigBase):
        super().__init__()
        self.head_type = getattr(config, "prediction_head_type", "standard")

        if self.head_type == "swiglu":
            # SwiGLU: w_out(silu(w_gate x) * w_val x)
            self.w_gate = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
            self.w_val = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
            self.w_out = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
            self.act = nn.SiLU()
            self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        else:
            # Standard BERT-style
            self.dense = nn.Linear(config.hidden_size, config.hidden_size)
            if isinstance(config.hidden_act, str):
                self.transform_act_fn = ACT2FN[config.hidden_act]
            else:
                self.transform_act_fn = config.hidden_act
            self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.head_type == "swiglu":
            gate = self.act(self.w_gate(hidden_states))
            val = self.w_val(hidden_states)
            hidden_states = self.w_out(gate * val)
        else:
            hidden_states = self.dense(hidden_states)
            hidden_states = self.transform_act_fn(hidden_states)

        hidden_states = self.LayerNorm(hidden_states)
        return hidden_states


class SCLMPredictionHead(nn.Module):
    def __init__(self, config, embeddings=None):
        super().__init__()
        self.transform = SCPredictionHeadTransform(config)
        self.decoder = SCBaseFieldDecoder(config, embeddings=embeddings)

    def forward(
        self,
        hidden_states: torch.Tensor,
        pooled_output: torch.Tensor | None = None,
        mvc_query_embeddings: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        hidden_states = self.transform(hidden_states)
        return self.decoder(hidden_states, pooled_output, mvc_query_embeddings)


class SCSequenceLabelPredictionHead(nn.Module):
    def __init__(self, config, embeddings=None):
        super().__init__()
        self.transform = SCPredictionHeadTransform(config)
        self.decoder = SCBaseFieldDecoder(config, embeddings=embeddings)

    def forward(self, hidden_states: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden_states = self.transform(hidden_states)
        return self.decoder(hidden_states)


class SCOnlyMLMHead(nn.Module):
    def __init__(self, config, embeddings=None):
        super().__init__()
        self.predictions = SCLMPredictionHead(config, embeddings=embeddings)

    def forward(
        self,
        sequence_output: torch.Tensor,
        pooled_output: torch.Tensor | None = None,
        mvc_query_embeddings: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        prediction_scores = self.predictions(
            sequence_output, pooled_output, mvc_query_embeddings
        )
        return prediction_scores


class SCMultiTaskClassificationHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.predictions = SCClassificationDecoder(config)

    def forward(
        self, pooled_output: torch.Tensor, sequence_output: torch.Tensor | None = None
    ) -> torch.Tensor:
        prediction_scores = self.predictions(pooled_output, sequence_output)
        return prediction_scores


class SCSequenceLabelingHead(nn.Module):
    def __init__(self, config, embeddings=None):
        super().__init__()
        self.predictions = SCSequenceLabelPredictionHead(config, embeddings=embeddings)

    def forward(self, sequence_output: torch.Tensor) -> torch.Tensor:
        prediction_scores = self.predictions(sequence_output)
        return prediction_scores


class SCClassificationHead(nn.Module):
    """Head for sentence-level classification tasks."""

    def __init__(self, config: SCModelConfigBase, output_size: int):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.out_proj = nn.Linear(config.hidden_size, output_size)

        self.config = config

    def forward(self, pooled_output, **kwargs):
        x = self.dense(pooled_output)
        x = ACT2FN[self.config.hidden_act](x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x


class SCMultiTaskHead(nn.Module):
    def __init__(self, config, embeddings=None):
        super().__init__()
        self.predictions = SCOnlyMLMHead(config, embeddings=embeddings)
        self.label_predictions = SCMultiTaskClassificationHead(config)

    def forward(
        self,
        sequence_output: torch.Tensor,
        pooled_output: torch.Tensor,
        mvc_query_embeddings: dict[str, torch.Tensor] | None = None,
    ):
        predictions = self.predictions(
            sequence_output, pooled_output, mvc_query_embeddings
        )
        predictions.update(self.label_predictions(pooled_output, sequence_output))
        return predictions


class ContinuousValueEncoder(nn.Module):
    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.config = config
        self.dense_1 = nn.Linear(1, 128)
        self.activation = nn.LeakyReLU()
        self.dense_2 = nn.Linear(128, config.hidden_size)

    def forward(self, input_value: torch.Tensor) -> torch.Tensor:
        batch_size, seq_length = input_value.size(0), input_value.size(1)
        input_value = input_value.reshape(-1, 1)
        input_value = self.activation(self.dense_1(input_value))
        input_value = self.activation(self.dense_2(input_value))
        input_value = input_value.reshape(batch_size, seq_length, -1)
        return input_value


class ContinuousValueEncoderWithSpecialTokenEmbeddings(nn.Module):
    def __init__(
        self,
        config: SCModelConfigBase,
        field: FieldInfo,
        zero_as_special_token: bool = True,
    ):
        super().__init__()
        self.config = config
        self.hidden_dim = 128
        self.dense_1 = nn.Linear(1, self.hidden_dim)
        self.dense_2 = nn.Linear(self.hidden_dim, config.hidden_size)
        self.activation = nn.LeakyReLU()
        self.zero_as_special_token = zero_as_special_token
        if zero_as_special_token is True:
            num_special_tokens = field.num_special_tokens + 1
        else:
            num_special_tokens = field.num_special_tokens
        self.special_token_embeddings = nn.Embedding(
            num_embeddings=num_special_tokens,
            embedding_dim=self.hidden_dim,
            padding_idx=2,
        )

    def forward(self, input_value: torch.Tensor) -> torch.Tensor:
        batch_size, seq_length = input_value.size(0), input_value.size(1)
        input_value_flat = input_value.contiguous().view(-1)

        special_token_mask = input_value_flat < 0

        if self.zero_as_special_token:
            zero_mask = input_value_flat == 0.0
            special_token_mask |= zero_mask

        special_token_indices = torch.nonzero(special_token_mask).squeeze(1)
        mapped_special_token_values = -(
            input_value_flat[special_token_indices].long() + 1
        )

        if self.zero_as_special_token:
            mapped_special_token_values[
                input_value_flat[special_token_indices] == 0
            ] = (self.special_token_embeddings.num_embeddings - 1)

        special_token_embeds = self.special_token_embeddings(
            mapped_special_token_values
        )

        continuous_values = input_value_flat[~special_token_mask].view(-1, 1)
        continuous_value_embeds = self.activation(self.dense_1(continuous_values))
        dtype = input_value.dtype
        output_tensor = torch.zeros(
            input_value_flat.size(0),
            self.hidden_dim,
            device=input_value.device,
            dtype=dtype,
        )

        output_tensor[~special_token_mask] = continuous_value_embeds.to(dtype)
        output_tensor[special_token_mask] = special_token_embeds.to(dtype)

        output_tensor = self.dense_2(self.activation(output_tensor))
        output_tensor = output_tensor.view(batch_size, seq_length, -1)

        return output_tensor


class ScaleAdaptEncoder(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        field,
        n_sin_basis: int = 48,
        sigmoid_centers: list[float] | None = None,
        sigmoid_orientations: list[float] | None = None,
        basis_scale: float = 1.5,
        shift: float = 0.0,
        trainable: bool = True,
        zero_as_special_token: bool = True,
        generator: torch.Generator | None = None,
    ):
        """
        Encodes continuous non-negative values into token-embedding compatible vectors for integration with transformer models.

        This encoder supports both special tokens (like padding, masking) and continuous values. Continuous values are
        encoded using a combination of sinusoidal basis functions and/or sigmoid functions, then projected to the model's
        hidden dimension. Special tokens (negative values) are handled through a separate embedding table.

        The encoder can optionally treat zero as a special case, which is useful when zero represents total absence
        rather than a continuous value near other low values.

        Parameters
        ----------
        config : PretrainedConfig
            Configuration object containing model parameters, including hidden_size and pad_token_id.
        field
            Field object representing the data type being encoded, containing information about special tokens.
        n_sin_basis : int, default=48
            Number of sine basis functions to use for encoding. If 0, only sigmoid functions will be used.
            Higher values provide more resolution for distinguishing similar input values.
        sigmoid_centers : list[float] | None, default=None
            Centers for sigmoid functions. If None, sigmoid encoding will not be used.
            Each center value represents a point where the sigmoid function equals 0.5, creating a feature
            that activates around that value in your data. For example:
            - To focus on distinguishing low values: use centers like [0.5, 1.0, 2.0]
            - To focus on a specific range: place multiple centers within that range
            - For evenly distributed sensitivity: space centers evenly across your expected data range
        sigmoid_orientations : list[float] | None, default=None
            Orientation parameters (slopes) for sigmoid functions. Must match the length of sigmoid_centers.
            These values control the steepness and direction of each sigmoid:
            - Positive values: Create rising sigmoids (0→1) as x increases past the center
            - Negative values: Create falling sigmoids (1→0) as x increases past the center
            - Higher absolute values: Create steeper transitions (more binary-like feature)
            - Lower absolute values: Create gradual transitions (more smooth, continuous feature)
            - Typical values range from ±0.5 (gradual) to ±10 (steep)
        basis_scale : float, default=1.5
            Scaling factor for the sine basis frequencies. Controls how quickly the encoding oscillates with input values.
            - Lower values (e.g., 0.01): Better for encoding wide ranges of values with less precision
            - Higher values (e.g., 0.1): Better for encoding narrow ranges with more precision
            - Choose based on the expected distribution and range of your input values
            - When used with `trainable=True` this sets the sigma of the N(0, sigma) as
            sigma = 2pi * basis_scale, so for sigma ~10 use basis_scale=1.5
        shift : float, default=0.0
            Value to subtract from input values before encoding. Useful when your data has a non-zero minimum value.
            - Set to the minimum expected value in your data to center the encoding around 0
            - Leave at 0.0 if your data is already appropriately scaled or if minimum values are meaningful
        trainable : bool, default=False
            If True, makes the sine basis parameters trainable. Only affects the frequency parameters of the sine basis,
            not the sigmoid parameters or the projection layer.
            - Set True when you want the model to learn optimal frequency scales for your data distribution
            - Set False when you want fixed frequency representations
        zero_as_special_token : bool, default=True
            If True, treats zero values as special tokens rather than continuous values.
            - Set True when zero represents absence or a special state distinct from small values
            - Set False when zero is part of the continuous spectrum of values
        generator: torch.Generator, default = None.
            Warning - Reserved for internal testing. Pass a generator to ensure reproducibility,
            however, not recommended for use outside of testing, because seeding is managed globally.
        """
        super().__init__()
        self.zero_as_special_token = zero_as_special_token
        if zero_as_special_token is True:
            num_special_tokens = field.num_special_tokens + 1
        else:
            num_special_tokens = field.num_special_tokens
        self.special_token_embeddings = nn.Embedding(
            num_embeddings=num_special_tokens,
            embedding_dim=config.hidden_size,
            padding_idx=config.pad_token_id,
        )

        self.has_sigmoids = self.has_sin_basis = False
        n_sigmoid_centers = len(sigmoid_centers) if sigmoid_centers else 0

        if n_sin_basis > 0:
            if trainable:
                if generator is None:
                    generator = torch.default_generator
                basis = torch.normal(
                    mean=0,
                    std=math.pi * 2.0 * basis_scale,
                    size=(n_sin_basis,),
                    generator=generator,
                )
                self.register_parameter(
                    "basis", param=torch.nn.Parameter(torch.tensor(basis))
                )
            else:
                basis = [math.pi * 2.0 * basis_scale]
                for _ in range(n_sin_basis - 1):
                    next_freq = basis[-1] * 2.0
                    if math.isinf(next_freq):
                        raise ValueError(
                            "basis overflow, choose a small number for n_sin_basis or switch to trainable=True"
                        )
                    basis.append(next_freq)
                self.register_buffer("basis", torch.tensor(basis))

            self.has_sin_basis = True

        if sigmoid_centers:
            self.register_buffer(
                "sigmoid_orientations", torch.tensor(sigmoid_orientations)
            )
            self.register_buffer("sigmoid_centers", torch.tensor(sigmoid_centers))
            self.has_sigmoids = True

        self.dense = nn.Linear(
            n_sin_basis * 2 + n_sigmoid_centers, config.hidden_size, bias=False
        )
        self.shift = shift
        self.output_tensor = None

    def forward(self, x):
        batch_size, seq_length = x.size(0), x.size(1)
        x = x.reshape(-1)
        if self.zero_as_special_token:
            special_token_mask = x <= 0
        else:
            special_token_mask = x < 0
        special_token_indices = torch.nonzero(special_token_mask).squeeze(1)
        mapped_special_token_values = -(x[special_token_indices].long() + 1)
        if self.zero_as_special_token:
            # assign last index to zeros
            mapped_special_token_values[x[special_token_indices] == 0] = (
                self.special_token_embeddings.num_embeddings - 1
            )

        special_token_embeds = self.special_token_embeddings(
            mapped_special_token_values
        ).squeeze(1)

        continuous_values = self.encode_cont_values(x)
        continuous_values[special_token_mask] = special_token_embeds.to(
            continuous_values.dtype
        )
        continuous_values = continuous_values.reshape(batch_size, seq_length, -1)
        return continuous_values

    def encode_cont_values(self, x):
        x = x - self.shift
        x_s = x[..., None]
        if self.has_sin_basis:
            x = x_s * self.basis
            features = [torch.sin(x), torch.cos(x)]
        else:
            features = []
        if self.has_sigmoids:
            features.append(
                torch.sigmoid(x_s * self.sigmoid_orientations - self.sigmoid_centers)
            )
        x = torch.cat(features, dim=-1)
        x = self.dense(x)

        return x


class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


class GradientReversal(torch.nn.Module):
    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = torch.tensor(alpha, requires_grad=False)

    def forward(self, x):
        return GradientReversalFunction.apply(x, self.alpha)
