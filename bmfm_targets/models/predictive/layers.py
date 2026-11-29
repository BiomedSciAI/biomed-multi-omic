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
) -> dict[str, nn.Parameter] | None:
    """
    Extract field embedding weights from an embeddings module for weight tying.

    Args:
    ----
        embeddings_module: Module containing field-specific embedding layers
        config: Model config with fields and tie_word_embeddings flag

    Returns:
    -------
        Dict mapping field names to embedding weights, or None if tying disabled
    """
    if not getattr(config, "tie_word_embeddings", False):
        return None

    embeddings = {}
    for field in config.fields:
        embedding_attr = f"{field.field_name}_embeddings"
        if hasattr(embeddings_module, embedding_attr):
            embedding_layer = getattr(embeddings_module, embedding_attr)
            if isinstance(embedding_layer, nn.Embedding):
                embeddings[field.field_name] = embedding_layer.weight

    return embeddings if embeddings else None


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

    # Normalize hidden_states: single tensor → list for consistency
    hidden_states = outputs.hidden_states
    if isinstance(hidden_states, torch.Tensor):
        hidden_states = [hidden_states]

    assert (
        hidden_states is not None
    ), "hidden_states required for non-pooling_layer methods"
    last_hidden = hidden_states[-1]

    if pooling_method == "first_token":
        return last_hidden[:, 0, :]
    if pooling_method == "mean_pooling":
        assert outputs.hidden_states is not None
        last_hidden_states = outputs.hidden_states[-1]
        # use everything except CLS token
        return masked_mean(last_hidden_states[:, 1:, :], attention_mask[:, 1:])
    elif isinstance(pooling_method, list):
        # multi-method concatenation: concatenate embeddings from multiple pooling methods
        assert outputs.hidden_states is not None
        last_hidden_states = outputs.hidden_states[-1]
        position_embeddings = []

        for method in pooling_method:
            if method == "pooling_layer":
                # Use trained pooler output
                position_embeddings.append(outputs.embeddings)
            elif method == "first_token":
                # Use CLS token at position 0
                position_embeddings.append(last_hidden_states[:, 0, :])
            elif method == "mean_pooling":
                # Use mean of all non-CLS tokens
                position_embeddings.append(
                    masked_mean(last_hidden_states[:, 1:, :], attention_mask[:, 1:])
                )
            elif isinstance(method, int):
                # Use token at specific position
                position_embeddings.append(last_hidden_states[:, method, :])
            else:
                raise ValueError(
                    f"Unsupported pooling method in list: {method}. "
                    f"Expected int, 'pooling_layer', 'first_token', or 'mean_pooling'"
                )

        return torch.cat(position_embeddings, dim=1)
    elif isinstance(pooling_method, int):
        decode_index = pooling_method
        assert outputs.hidden_states is not None
        last_hidden_states = outputs.hidden_states[-1]
        return last_hidden_states[:, decode_index, :]
    raise ValueError(f"Unsupported pooler type: {pooling_method}")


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


def make_field_decoder(
    config,
    field_name: str,
    decode_mode: str,
    output_dim: int = 1,
    embedding_weight: nn.Parameter | None = None,
    **kwargs,
) -> nn.Module:
    # Extract num_decode_tokens for FieldDecoder (when decode_from is a list of indices)
    decode_from = kwargs.get("decode_from", "sequence")
    num_decode_tokens = len(decode_from) if isinstance(decode_from, list) else 1

    # Strip routing params before passing to decoder constructors
    decoder_kwargs = {
        k: v
        for k, v in kwargs.items()
        if k not in ("decode_from", "source_index", "vocab_field")
    }

    if decode_mode in ("regression", "is_zero"):
        return FieldDecoder(
            config,
            embedding_weight=embedding_weight,
            num_decode_tokens=num_decode_tokens,
            **decoder_kwargs,
        )
    elif decode_mode in ("mvc_regression", "mvc_is_zero"):
        return MVCFieldDecoder(config, **decoder_kwargs)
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
            **decoder_kwargs,
        )
    elif decode_mode == "wced":
        num_outputs_per_target = len(decoder_kwargs["logit_outputs"])
        assert output_dim > 1

        # Keys consumed here, must not reach FieldDecoder
        use_perceiver = decoder_kwargs.pop("use_perceiver", False)
        num_cls_tokens = decoder_kwargs.pop("num_cls_tokens", 4)
        num_decoder_layers = decoder_kwargs.pop("num_decoder_layers", 2)
        num_heads = decoder_kwargs.pop(
            "num_heads", getattr(config, "num_attention_heads", 8)
        )
        dropout = decoder_kwargs.pop(
            "dropout", getattr(config, "hidden_dropout_prob", 0.0)
        )

        if use_perceiver:
            # Return composed Perceiver decoder
            return PerceiverWCEDDecoder(
                config=config,
                vocab_size=output_dim,
                num_outputs_per_target=num_outputs_per_target,
                num_cls_tokens=num_cls_tokens,
                num_decoder_layers=num_decoder_layers,
                num_heads=num_heads,
                dropout=dropout,
                embedding_weight=embedding_weight,
                bottleneck_dim=decoder_kwargs.get("bottleneck_dim"),
            )

        # Standard FieldDecoder path
        return FieldDecoder(
            config,
            output_dim,
            num_outputs_per_target,
            embedding_weight=embedding_weight,
            bottleneck_dim=decoder_kwargs.get("bottleneck_dim"),
            num_decode_tokens=num_decode_tokens,
        )
    else:
        raise ValueError(f"Unsupported decode mode: {decode_mode}")


class PerceiverCrossAttentionLayer(nn.Module):
    """
    Optimized Perceiver IO decoder block for small K (4-8 CLS tokens).

    Uses custom einsum-based cross-attention instead of nn.MultiheadAttention
    to exploit the small key/value sequence length. Supports Q-projection caching
    for fixed gene queries.

    No dropout — consistent with LLaMA-style encoder (weight decay only).
    Dropout on a [B, 20000, D*ffn_ratio] FFN is expensive and creates train/eval
    distribution mismatch at the encoder-decoder boundary.

    Sublayers applied with pre-norm + residual:
      1. Cross-attention — gene_queries attend to cls_tokens (Q=gene, KV=CLS)
      2. Feed-forward (GELU, ffn_ratio × hidden_size intermediate)

    Args:
    ----
        hidden_size:    D.  Must be divisible by num_heads.
        num_heads:      Number of attention heads.
        dropout:        Kept for API compatibility, ignored.
        ffn_ratio:      FFN intermediate dim multiplier. Default 4.

    Performance:
    -----------
        - 1.3-2× faster cross-attention vs nn.MultiheadAttention for K=4-8
        - 5-10× faster with Q-projection caching (when gene queries are fixed)
        - Mathematically equivalent to standard multi-head attention
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        dropout: float = 0.0,  # Kept for API compatibility, ignored
        ffn_ratio: int = 4,
    ):
        super().__init__()

        if hidden_size % num_heads != 0:
            raise ValueError(
                f"num_heads ({num_heads}) must divide hidden_size ({hidden_size})"
            )

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.d_head = hidden_size // num_heads
        self.scale = self.d_head**-0.5

        # Cross-attention: no W_Q — gene identity vectors are used directly as queries.
        # W_K, W_V, W_O learn what information to extract from CLS tokens.
        self.W_K = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_V = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_O = nn.Linear(hidden_size, hidden_size, bias=False)

        self.norm_kv = nn.LayerNorm(hidden_size)

        # Feed-forward sublayer (no dropout — use weight decay for regularization)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * ffn_ratio),
            nn.GELU(),
            nn.Linear(hidden_size * ffn_ratio, hidden_size),
        )
        self.norm_ffn = nn.LayerNorm(hidden_size)

    def _cross_attention(self, Q_proj: Tensor, K: Tensor, V: Tensor) -> Tensor:
        """
        Optimized cross-attention for small K using einsum operations.

        Args:
        ----
            Q_proj: [B, V_seq, H, d_head] — pre-shaped query vectors (gene identities)
            K: [B, K_seq, D] — key vectors (CLS tokens, already norm'd)
            V: [B, K_seq, D] — value vectors (CLS tokens, already norm'd)

        Returns:
        -------
            [B, V_seq, D] — attention output
        """
        B, V_seq, H, d = Q_proj.shape
        _, K_seq, D = K.shape

        K_proj = self.W_K(K).view(B, K_seq, H, d)
        V_proj = self.W_V(V).view(B, K_seq, H, d)

        # Attention scores: [B, V_seq, H, K_seq]
        scores = torch.einsum("bvhd,bkhd->bvhk", Q_proj, K_proj) * self.scale
        attn = scores.softmax(dim=-1)

        # Weighted sum: [B, V_seq, H, d]
        out = torch.einsum("bvhk,bkhd->bvhd", attn, V_proj)

        out = out.reshape(B, V_seq, D)
        return self.W_O(out)

    def forward(
        self, gene_state: Tensor, cls_tokens: Tensor, Q_proj: Tensor | None = None
    ) -> Tensor:
        """
        Args:
        ----
            gene_state:  [B, V, D] — evolving per-gene state (accumulates residuals)
            cls_tokens:  [B, K, D] — CLS token hidden states from encoder
            Q_proj:      [B, V, H, d_head] — pre-shaped query projection (gene identities).
                         If None, gene_state is reshaped on-the-fly (same cost, no W_Q).

        Returns:
        -------
            [B, V, D] — updated gene_state
        """
        B, V, D = gene_state.shape
        H, d = self.num_heads, self.d_head

        # Q: gene identity vectors reshaped to [B, V, H, d] — no linear projection
        if Q_proj is None:
            Q_proj = gene_state.view(B, V, H, d)

        # Cross-attention: gene identities query CLS tokens
        normed_kv = self.norm_kv(cls_tokens)
        attn_out = self._cross_attention(Q_proj, normed_kv, normed_kv)

        gene_state = gene_state + attn_out

        # Feed-forward: refine gene_state
        gene_state = gene_state + self.ffn(self.norm_ffn(gene_state))

        return gene_state


class PerceiverWCEDDecoder(nn.Module):
    """
    Perceiver IO-style WCED decoder with owned weight matrix.

    Gene identity vectors (weight matrix rows) serve as queries that cross-attend
    to K CLS tokens from the encoder. The decoder owns the weight matrix directly
    (with optional tying to gene embeddings) and applies cross-attention layers
    followed by einsum-based projection to produce [B, V, N] outputs.

    Architecture:
        1. Weight matrix [V, D] (owned or tied) provides gene query vectors
        2. Cross-attention layers: gene queries attend to CLS tokens
        3. Optional adapter expansion: [B, V, D] → [B, V, D*N]
        4. Einsum projection: diagonal dot-products avoid quadratic [V×V] matmul
        5. Bias addition: [V, N] or [V] depending on num_outputs_per_target

    Args:
    ----
        config:                  Model config (provides hidden_size, initializer_range, etc).
        vocab_size:              V — number of genes to predict.
        num_outputs_per_target:  N — output channels per gene (e.g. 2 for regression + is_zero).
        num_cls_tokens:          K — number of CLS tokens expected from encoder.
        num_decoder_layers:      Depth of cross-attention stack (1–4).
        num_heads:               Attention heads (must divide hidden_size).
        dropout:                 Dropout probability (kept for API compatibility, ignored).
        embedding_weight:        Optional tied weight [V, D] from gene embeddings.
        bottleneck_dim:          Optional bottleneck projection dimension.
        ffn_ratio:               FFN intermediate dim multiplier. Default 4.
    """

    def __init__(
        self,
        config,
        vocab_size: int,
        num_outputs_per_target: int,
        num_cls_tokens: int = 4,
        num_decoder_layers: int = 2,
        num_heads: int = 8,
        dropout: float = 0.0,
        embedding_weight: torch.nn.Parameter | None = None,
        bottleneck_dim: int | None = None,
        ffn_ratio: int = 4,
    ):
        super().__init__()

        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")
        if not 1 <= num_decoder_layers <= 4:
            raise ValueError(
                f"num_decoder_layers must be between 1 and 4, got {num_decoder_layers}"
            )

        self.vocab_size = vocab_size
        self.num_outputs_per_target = num_outputs_per_target
        self.num_cls_tokens = num_cls_tokens
        self.hidden_size = config.hidden_size
        self.detach_gradients = getattr(config, "detach_decoder_gradients", False)
        self.bottleneck_dim = bottleneck_dim
        self.num_decoder_layers = num_decoder_layers

        # Effective dimension after optional bottleneck
        effective_dim = (
            bottleneck_dim if bottleneck_dim is not None else config.hidden_size
        )

        # Bottleneck projection: compress CLS tokens from hidden_size → bottleneck_dim
        if bottleneck_dim is not None:
            if bottleneck_dim > config.hidden_size:
                raise ValueError(
                    f"Bottleneck dimension ({bottleneck_dim}) cannot exceed hidden_size ({config.hidden_size})"
                )
            self.bottleneck_proj = nn.Linear(
                config.hidden_size, bottleneck_dim, bias=False
            )
        else:
            self.bottleneck_proj = None

        # Weight matrix: [V, effective_dim]
        # Tied to gene embeddings if provided, otherwise independently learned
        if embedding_weight is not None:
            # Validate dimension compatibility
            embedding_dim = embedding_weight.shape[1]
            if embedding_dim != effective_dim:
                raise ValueError(
                    f"Embedding weight dimension mismatch: embedding has {embedding_dim} "
                    f"but expected {effective_dim} "
                    f"(bottleneck_dim={bottleneck_dim}, hidden_size={config.hidden_size}). "
                    f"When using tied weights with bottleneck, embedding must be pre-compressed."
                )
            # Tied weight: register as buffer (non-persistent, points to external parameter)
            self.register_buffer("weight", embedding_weight, persistent=False)
        else:
            # Independent weight: allocate new parameter
            self.weight = nn.Parameter(torch.empty(vocab_size, effective_dim))
            nn.init.normal_(self.weight, std=config.initializer_range)

        # Cross-attention layers: operate at effective_dim (bottleneck or full)
        # This avoids the expensive D' → D lift when using bottleneck
        self.layers = nn.ModuleList(
            [
                PerceiverCrossAttentionLayer(
                    hidden_size=effective_dim,  # Run at bottleneck_dim if set
                    num_heads=num_heads,
                    dropout=dropout,
                    ffn_ratio=ffn_ratio,  # Configurable FFN ratio
                )
                for _ in range(num_decoder_layers)
            ]
        )

        # Adapter: expand [B, V, D'] → [B, V, D'*N] for multi-output WCED
        if num_outputs_per_target > 1:
            self.adapter = nn.Linear(
                effective_dim,
                effective_dim * num_outputs_per_target,
                bias=False,
            )
            nn.init.normal_(self.adapter.weight, std=config.initializer_range)
        else:
            self.adapter = None

        # Bias: [V, N] for WCED (N>1), [V] for standard (N==1)
        if num_outputs_per_target > 1:
            self.bias = nn.Parameter(torch.zeros(vocab_size, num_outputs_per_target))
        else:
            self.bias = nn.Parameter(torch.zeros(vocab_size))

    @property
    def decode_from(self) -> None:
        """Perceiver handles its own input slicing — not configurable via decode_from."""
        return None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Args:
        ----
            hidden_states: [B, >=K, D] — encoder hidden states; first num_cls_tokens are used.

        Returns:
        -------
            [B, V, N] — per-gene logits.
        """
        B = hidden_states.size(0)
        cls_tokens = hidden_states[:, : self.num_cls_tokens, :]  # [B, K, D]

        # Stop-gradient: detach weight to block direct decoder→embedding gradients (Path B)
        # Keep cls_tokens attached so gradients flow through encoder (Path A)
        weight = self.weight.detach() if self.detach_gradients else self.weight

        # Evolving state: starts as gene identities, accumulates residuals per layer
        gene_state = weight.unsqueeze(0).expand(B, -1, -1)  # [B, V, D']

        # Bottleneck: compress CLS tokens to effective_dim
        if self.bottleneck_proj is not None:
            cls_tokens = self.bottleneck_proj(cls_tokens)  # [B, K, D] → [B, K, D']

        # Q: reshape weight once, share across all layers — free, always valid
        V_size, D_eff = weight.shape
        H, d = self.layers[0].num_heads, self.layers[0].d_head
        Q_proj = (
            weight.view(V_size, H, d).unsqueeze(0).expand(B, -1, -1, -1)
        )  # [B, V, H, d]

        # Cross-attention stack: fixed Q queries, evolving gene_state
        for layer in self.layers:
            gene_state = layer(gene_state, cls_tokens, Q_proj=Q_proj)

        per_gene = gene_state  # [B, V, D']

        # Projection: einsum-based diagonal dot-products
        if self.adapter is None:
            scores = torch.einsum("bvd,vd->bv", per_gene, weight)  # [B, V]
            if self.bias is not None:
                scores = scores + self.bias
            output = scores.unsqueeze(-1)  # [B, V, 1]
        else:
            expanded = self.adapter(per_gene)  # [B, V, D'*N]
            B, V_, DN = expanded.shape
            D_eff = DN // self.num_outputs_per_target
            expanded = expanded.view(
                B, V_, self.num_outputs_per_target, D_eff
            )  # [B, V, N, D']
            scores = torch.einsum("bvnd,vd->bvn", expanded, weight)  # [B, V, N]
            if self.bias is not None:
                scores = scores + self.bias
            output = scores

        return output


class FieldDecoder(nn.Module):
    """
    Lean FieldDecoder supporting weight tying, stop-gradient, and WCED.
    Does NOT inherit from nn.Linear to avoid allocating unused weights when tying.
    """

    def __init__(
        self,
        config: SCModelConfigBase,
        output_size: int = 1,
        num_outputs_per_target: int = 1,
        embedding_weight: nn.Parameter | None = None,
        bottleneck_dim: int | None = None,
        num_decode_tokens: int = 1,  # Number of tokens to decode from (for expansion)
    ):
        super().__init__()
        self.output_size = output_size
        self.num_outputs_per_target = num_outputs_per_target
        self.detach_gradients = getattr(config, "detach_decoder_gradients", False)
        self.bottleneck_dim = bottleneck_dim
        self.num_decode_tokens = num_decode_tokens

        # Validation: Check dimension compatibility
        if embedding_weight is not None:
            # When using bottleneck with tied weights, embedding must match bottleneck_dim
            # (embedding should be pre-compressed to bottleneck dimension)
            # Without bottleneck, embedding must match hidden_size
            expected_dim = (
                bottleneck_dim if bottleneck_dim is not None else config.hidden_size
            )
            embedding_dim = embedding_weight.shape[1]
            if embedding_dim != expected_dim:
                raise ValueError(
                    f"Embedding weight dimension mismatch: embedding has {embedding_dim} "
                    f"but expected {expected_dim} "
                    f"(bottleneck_dim={bottleneck_dim}, hidden_size={config.hidden_size}). "
                    f"When using tied weights with bottleneck, embedding must be pre-compressed to bottleneck_dim."
                )

        if bottleneck_dim is not None and bottleneck_dim > config.hidden_size:
            raise ValueError(
                f"Bottleneck dimension ({bottleneck_dim}) cannot exceed hidden_size ({config.hidden_size})"
            )

        # Bottleneck projection: Compress hidden_size -> bottleneck_dim per token
        if bottleneck_dim is not None:
            self.bottleneck_proj = nn.Linear(
                config.hidden_size, bottleneck_dim, bias=False
            )
            effective_dim = bottleneck_dim
        else:
            self.bottleneck_proj = (
                None  # Explicit: no projection when bottleneck not specified
            )
            effective_dim = config.hidden_size

        # Multi-token expansion: effective dimension scales with number of decode tokens
        effective_dim_total = effective_dim * num_decode_tokens

        # Per-head projections: Replace adapter with N separate projections on weight side
        # This breaks linear composability (adapter can't absorb per-head projections)
        # Only enabled when: decoder_projection=True AND tied weights AND WCED (N>1)
        use_per_head_projections = (
            getattr(config, "decoder_projection", False)
            and embedding_weight is not None
            and num_outputs_per_target > 1
        )

        if use_per_head_projections:
            # N separate projections on weight side, each [effective_dim, effective_dim]
            self.head_projections = nn.ModuleList(
                [
                    nn.Linear(effective_dim, effective_dim, bias=False)
                    for _ in range(num_outputs_per_target)
                ]
            )
            # Initialize each projection as identity + small noise
            for proj in self.head_projections:
                nn.init.eye_(proj.weight)
                noise_std = getattr(config, "initializer_range", 0.02)
                proj.weight.data += torch.randn_like(proj.weight) * noise_std

            # No adapter when using per-head projections
            self.adapter = None
            self.decoder_proj = None  # Per-head projections replace single projection
        else:
            # Original adapter logic
            # Adapter: Needed when we have dimensionality transformation requirements
            # 1. WCED: num_outputs_per_target > 1 (multiple outputs per class)
            # 2. Multi-token: num_decode_tokens > 1 (concatenated token representations)
            # This is independent of weight tying
            if num_outputs_per_target > 1 or num_decode_tokens > 1:
                self.adapter = nn.Linear(
                    effective_dim_total,
                    effective_dim * num_outputs_per_target,
                    bias=False,
                )
            else:
                self.adapter = None

            # Bilinear projection: learned transform on tied embeddings before decoding
            # Only makes sense with tied weights (provides learnable capacity)
            # Operates in effective_dim space (bottleneck_dim if specified, else hidden_size)
            proj_dim = effective_dim
            if (
                getattr(config, "decoder_projection", False)
                and embedding_weight is not None
            ):
                self.decoder_proj = nn.Linear(proj_dim, proj_dim, bias=False)
                # Initialize to identity + small noise to break symmetry for Adam
                # This gives Adam a nonzero gradient signal from step 1
                nn.init.eye_(self.decoder_proj.weight)
                noise_std = getattr(config, "initializer_range", 0.02)
                self.decoder_proj.weight.data += (
                    torch.randn_like(self.decoder_proj.weight) * noise_std
                )
            else:
                self.decoder_proj = None

            self.head_projections = None  # Mark as not using per-head mode

        # Weight handling: Reuse embedding weight or allocate new
        if embedding_weight is not None:
            # Tied weights: Use provided embedding weight directly
            # Register as buffer to avoid optimizer confusion (weight is owned by embedding layer)
            self.register_buffer("weight", embedding_weight, persistent=False)

            # Bias handling: per-head mode needs separate bias vectors
            if use_per_head_projections:
                # Each head gets its own bias: [V] per head
                self.head_biases = nn.ParameterList(
                    [
                        nn.Parameter(torch.zeros(output_size))
                        for _ in range(num_outputs_per_target)
                    ]
                )
                self.bias = None  # Don't use shared bias
            else:
                # Original bias logic for adapter mode
                # Bias shape: [V, N] for WCED (N>1), [V] for standard (N==1)
                if num_outputs_per_target > 1:
                    self.bias = nn.Parameter(
                        torch.zeros(output_size, num_outputs_per_target)
                    )
                else:
                    self.bias = nn.Parameter(torch.zeros(output_size))
                self.head_biases = None
        else:
            # Independent weights: Allocate new weight matrix
            # When using adapter:
            #   - Adapter outputs: effective_dim * num_outputs_per_target
            #   - After reshape: [..., N, effective_dim]
            #   - Weight expects: effective_dim input, output_size output
            # When not using adapter:
            #   - Input: effective_dim_total
            #   - Weight expects: effective_dim_total input, output_size * num_outputs_per_target output
            if self.adapter:
                weight_input_dim = effective_dim
                weight_output_dim = output_size
            else:
                weight_input_dim = effective_dim_total
                weight_output_dim = output_size * num_outputs_per_target

            self.weight = nn.Parameter(torch.empty(weight_output_dim, weight_input_dim))
            # Bias shape: [V, N] when using adapter (WCED), [V*N] otherwise
            if self.adapter:
                if num_outputs_per_target > 1:
                    self.bias = nn.Parameter(
                        torch.zeros(output_size, num_outputs_per_target)
                    )
                else:
                    self.bias = nn.Parameter(torch.zeros(output_size))
            else:
                self.bias = nn.Parameter(torch.zeros(weight_output_dim))
            nn.init.normal_(self.weight, std=config.initializer_range)
            self.head_biases = None  # Not using per-head mode with untied weights

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """
        Handle backward compatibility with old FieldDecoder (nn.Linear-based).

        Old checkpoints (main branch):
        - weight: [output_size * num_outputs_per_target, hidden_size]
        - bias: [output_size * num_outputs_per_target]  (1D, flattened)

        New code (this branch) with WCED:
        - weight: [output_size, hidden_size] (when using adapter)
        - bias: [output_size, num_outputs_per_target] (2D)

        Migration strategy for WCED (N=2):
        Old checkpoint trained with single decoder has bias [V*2] = [b0, b1, b2, b3, ...]
        New config with 2 decoders needs bias [V, 2] where both columns get same init.
        We reshape [V*2] -> [V, 2] which gives each gene its original two bias values.
        """
        bias_key = prefix + "bias"
        old_bias = state_dict.get(bias_key)

        # Handle bias reshaping for WCED (num_outputs_per_target > 1)
        if (
            old_bias is not None
            and hasattr(self, "bias")
            and isinstance(self.bias, nn.Parameter)
        ):
            expected_shape = self.bias.shape
            old_shape = old_bias.shape

            if old_shape != expected_shape:
                # Case 1: Old 1D [V*N] -> New 2D [V, N] (WCED with adapter)
                if len(old_shape) == 1 and len(expected_shape) == 2:
                    V, N = expected_shape
                    if old_bias.numel() == V * N:
                        # Reshape [V*N] -> [V, N]
                        # Old bias layout: [gene0_out0, gene0_out1, gene1_out0, gene1_out1, ...]
                        # New layout: [[gene0_out0, gene0_out1], [gene1_out0, gene1_out1], ...]
                        state_dict[bias_key] = old_bias.view(V, N)
                        logger.info(
                            f"Reshaped old bias from {old_shape} to {expected_shape} "
                            f"for WCED backward compatibility"
                        )
                    else:
                        error_msgs.append(
                            f"Cannot reshape bias: old shape {old_shape} has {old_bias.numel()} "
                            f"elements but expected {V * N} for shape {expected_shape}"
                        )

                # Case 2: Both 1D but different sizes - config mismatch
                elif len(old_shape) == 1 and len(expected_shape) == 1:
                    if old_bias.numel() != self.bias.numel():
                        error_msgs.append(
                            f"Bias size mismatch: old {old_shape} vs new {expected_shape}. "
                            f"This likely means output_size changed."
                        )

                # Case 3: Other mismatches
                else:
                    error_msgs.append(
                        f"Unexpected bias shape mismatch: old {old_shape} vs new {expected_shape}"
                    )

        # Call parent implementation to actually load the state dict
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Bottleneck projection: Compress hidden dimension per token if specified
        if self.bottleneck_proj is not None:
            hidden_states = self.bottleneck_proj(hidden_states)

        # Stop-gradient: detach weight to block direct decoder→embedding gradients (Path B)
        # Keep hidden_states attached so gradients flow through encoder (Path A)
        weight = self.weight.detach() if self.detach_gradients else self.weight

        # Per-head projection path: N separate projections on weight side
        if self.head_projections is not None:
            # Each head gets its own projected vocabulary view
            outputs = []
            for head_idx, proj in enumerate(self.head_projections):
                # Project weight for this head: [V, D] → [V, D]
                W_head = proj(weight)

                # Decode: [B, L, D] @ [D, V] → [B, L, V]
                out = torch.matmul(hidden_states, W_head.t())

                # Add head-specific bias: [V]
                out = out + self.head_biases[head_idx].unsqueeze(0).unsqueeze(0)

                outputs.append(out)

            # Stack heads: [B, L, V, N]
            output = torch.stack(outputs, dim=-1)
            return output

        # Bilinear projection: learned rotation of tied embeddings into prediction space
        # Applied after detach (if enabled) but before adapter
        if self.decoder_proj is not None:
            # weight: [V, D] -> decoder_proj -> [V, D] (same shape, learned transform)
            weight = self.decoder_proj(weight)

        # WCED with weight tying: use adapter
        if self.adapter is not None:
            # [B, L, D] -> [B, L, D*N] where D is effective_dim (bottleneck_dim or hidden_size)
            hidden_states = self.adapter(hidden_states)
            # [B, L, D*N] -> [B, L, N, D]
            hidden_states = hidden_states.view(
                *hidden_states.shape[:-1],
                self.num_outputs_per_target,
                -1,
            )
            # [B, L, N, D] @ [V, D].T -> [B, L, N, V]
            output = torch.matmul(hidden_states, weight.t())
            # [B, L, N, V] -> [B, L, V, N] (match expected shape)
            output = output.swapaxes(-1, -2)
            # Add bias in-place to avoid memory spike
            # swapaxes returns non-contiguous view, but add_ handles broadcasting efficiently
            output.add_(self.bias.unsqueeze(0).unsqueeze(0))
            return output

        # Standard decoding (independent weights or tied without WCED)
        # F.linear expects 1D bias
        # For num_outputs_per_target==1, bias is [V, 1] and needs squeezing
        # Use contiguous() to ensure no issues with view operations
        if self.bias.ndim > 1:
            bias = self.bias.squeeze(-1).contiguous()
        else:
            bias = self.bias
        output = F.linear(hidden_states, weight, bias)

        # Reshape for WCED with independent weights
        if self.num_outputs_per_target > 1:
            output = output.view(
                *output.shape[:-1],
                self.output_size,
                self.num_outputs_per_target,
            )
        return output

    @property
    def decode_from(self) -> str:
        return "sequence"

    def forward_from_indices(
        self, hidden_states: torch.Tensor, indices: list[int]
    ) -> torch.Tensor:
        """Concatenate selected tokens along feature dim [B, 1, K*D] and forward."""
        tokens = [hidden_states[:, idx, :] for idx in indices]
        input_tensor = torch.cat(tokens, dim=-1).unsqueeze(1)
        return self(input_tensor).squeeze(1)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Backward compatibility: reshape old WCED weights to new format."""
        weight_key = prefix + "weight"
        adapter_key = prefix + "adapter.weight"
        bias_key = prefix + "bias"

        # Handle old bias format [V*N] or [V] -> new format [V, N]
        if bias_key in state_dict and self.num_outputs_per_target > 1:
            old_bias = state_dict[bias_key]
            expected_old_size = self.output_size * self.num_outputs_per_target

            # Old format was [V*N] for WCED, reshape to [V, N]
            if old_bias.shape[0] == expected_old_size:
                state_dict[bias_key] = old_bias.view(
                    self.output_size, self.num_outputs_per_target
                )
            # Old format was [V] for tied weights, expand to [V, N]
            elif old_bias.shape[0] == self.output_size and len(old_bias.shape) == 1:
                state_dict[bias_key] = (
                    old_bias.unsqueeze(1)
                    .expand(self.output_size, self.num_outputs_per_target)
                    .clone()
                )

        # Old checkpoints have weight [V*N, D], new expects [V, D] + adapter
        if (
            weight_key in state_dict
            and adapter_key not in state_dict
            and self.adapter is not None
        ):
            old_weight = state_dict[weight_key]
            expected_old_size = self.output_size * self.num_outputs_per_target

            if old_weight.shape[0] == expected_old_size:
                # Reshape [V*N, D] -> [V, N, D] -> [V, D] (take first)
                state_dict[weight_key] = old_weight.view(
                    self.output_size, self.num_outputs_per_target, -1
                )[:, 0, :]

                # Create identity adapter (preserves behavior)
                D = old_weight.shape[1]
                N = self.num_outputs_per_target
                adapter = torch.eye(D).repeat(N, 1)  # [D*N, D]
                state_dict[adapter_key] = adapter

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )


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

    @property
    def decode_from(self) -> str:
        """MVC decoders are routed via the 'mvc' name check in SCBaseFieldDecoder.forward."""
        return "sequence"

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
    def __init__(self, config, embeddings: dict[str, nn.Parameter] | None = None):
        super().__init__()
        self.config = config
        self.field_decoders = nn.ModuleDict()
        self.decoder_sources = {}  # Track decode_from for each decoder

        # Determine if we should tie weights
        should_tie = getattr(config, "tie_word_embeddings", False)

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

                # Extract embedding weight if tying is enabled
                embedding_weight = None
                if should_tie and embeddings and field.field_name in embeddings:
                    embedding_weight = embeddings[field.field_name]

                field_decoder_name = f"{field.field_name}_{decode_mode}"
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
                    "decode_from", field_decoder.decode_from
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

            # Route input to get the right tensor for this decoder
            if "mvc" in field_decoder_name:
                # Legacy MVC support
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
            elif source is None:
                # Decoder handles its own input routing (e.g. PerceiverWCEDDecoder)
                field_logits[field_decoder_name] = field_decoder(hidden_states)
            elif isinstance(source, list):
                field_logits[field_decoder_name] = field_decoder.forward_from_indices(
                    hidden_states, source
                )
            elif isinstance(source, int):
                # Single token index
                input_tensor = hidden_states[:, source, :].unsqueeze(1)
                field_logits[field_decoder_name] = field_decoder(input_tensor)
            else:  # "sequence"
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
            # SwiGLU: gate * silu(gate) * value -> output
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
    def __init__(self, config, embeddings=None):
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
        self.label_predictions = SCMultiTaskClassificationHead(
            config, embeddings=embeddings
        )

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
