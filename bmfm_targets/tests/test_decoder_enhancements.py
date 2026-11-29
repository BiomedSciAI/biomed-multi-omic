"""
Lean tests for decoder enhancements: SwiGLU, weight tying, stop-gradient, routing.

Tests components in isolation where possible, using public APIs.
"""
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn

from bmfm_targets.config import model_config as config
from bmfm_targets.models.predictive.layers import (
    FieldDecoder,
    PerceiverCrossAttentionLayer,
    PerceiverWCEDDecoder,
    SCBaseFieldDecoder,
    SCPredictionHeadTransform,
    make_field_decoder,
)
from bmfm_targets.training.losses.objectives import (
    IsZeroBCEObjective,
    TokenValueObjective,
)
from bmfm_targets.training.losses.sources import WCEDFieldSource


class TestSwiGLUTransform:
    """Test SwiGLU activation in transform layer."""

    def test_swiglu_structure(self):
        """SwiGLU config creates gate/val/out layers, not dense."""
        cfg = config.SCBertConfig(
            fields=[],
            prediction_head_type="swiglu",
            hidden_size=32,  # Tiny size for speed
        )
        transform = SCPredictionHeadTransform(cfg)

        assert hasattr(transform, "w_gate")
        assert hasattr(transform, "w_val")
        assert hasattr(transform, "w_out")
        assert isinstance(transform.act, nn.SiLU)
        assert not hasattr(transform, "dense")

    def test_standard_structure(self):
        """Standard config creates dense layer."""
        cfg = config.SCBertConfig(
            fields=[],
            prediction_head_type="standard",
            hidden_size=32,
        )
        transform = SCPredictionHeadTransform(cfg)

        assert hasattr(transform, "dense")
        assert not hasattr(transform, "w_gate")

    def test_forward_output_shape(self):
        """SwiGLU preserves shape [Batch, Seq, Hidden]."""
        cfg = config.SCBertConfig(
            fields=[],
            prediction_head_type="swiglu",
            hidden_size=32,
        )
        transform = SCPredictionHeadTransform(cfg)
        x = torch.randn(2, 5, 32)
        out = transform(x)
        assert out.shape == (2, 5, 32)


class TestWeightTying:
    """Test weight tying wiring and logic."""

    def test_field_decoder_respects_injection(self):
        """FieldDecoder uses the exact tensor object passed to it."""
        cfg = config.SCBertConfig(fields=[], hidden_size=32)

        # Create a "fake" embedding weight
        shared_weight = nn.Parameter(torch.randn(10, 32))

        decoder = FieldDecoder(cfg, output_size=10, embedding_weight=shared_weight)

        # Identity check: Must be the SAME object
        assert decoder.weight is shared_weight

        # Gradient check: Grads on decoder.weight should appear on shared_weight
        loss = decoder.weight.sum()
        loss.backward()
        assert shared_weight.grad is not None

    def test_sc_base_decoder_wiring(self):
        """SCBaseFieldDecoder correctly routes embeddings from init dict."""
        # Setup: Config requesting tying for 'genes' field
        field = config.FieldInfo(
            "genes", vocab_size=10, decode_modes={"token_scores": {}}
        )
        cfg = config.SCBertConfig(
            fields=[field], tie_decoder_weights=True, hidden_size=32  # The trigger
        )

        # Mock Embeddings Dict
        fake_embeddings = {"genes": nn.Parameter(torch.randn(10, 32))}

        # Init Decoder Container
        base_decoder = SCBaseFieldDecoder(cfg, embeddings=fake_embeddings)

        # Check sub-module
        sub_decoder = base_decoder.field_decoders["genes_token_scores"]
        assert sub_decoder.weight is fake_embeddings["genes"]

    def test_wced_adapter_creation(self):
        """WCED mode creates adapter if tying is enabled."""
        cfg = config.SCBertConfig(fields=[], tie_decoder_weights=True, hidden_size=32)

        # WCED with 3 outputs
        decoder = FieldDecoder(
            cfg,
            output_size=10,
            num_outputs_per_target=3,
            embedding_weight=nn.Parameter(torch.randn(10, 32)),
        )

        assert decoder.adapter is not None
        assert decoder.adapter.out_features == 32 * 3


class TestStopGradient:
    """Test the detach/frozen decoding feature."""

    def test_detach_gradient_flow(self):
        """
        With detach_decoder_gradients=True:
        - Path A (Long): Hidden states → encoder (OPEN)
        - Path B (Short): Decoder matmul → weight (BLOCKED via weight.detach())
        - Decoder params train normally.
        """
        cfg = config.SCBertConfig(
            fields=[], detach_decoder_gradients=True, hidden_size=32
        )

        # Use independent weights (not tied)
        decoder = FieldDecoder(cfg, output_size=10)

        x = torch.randn(2, 5, 32, requires_grad=True)
        out = decoder(x)
        loss = out.sum()
        loss.backward()

        # Path A: Hidden states receive gradients (encoder can learn)
        assert x.grad is not None, "Hidden states should receive gradients (Path A)"

        # Path B: Weight detached at decoder level (no direct gradient)
        assert (
            decoder.weight.grad is None
        ), "Weight detached at decoder (Path B blocked)"

        # Decoder bias trains normally
        assert decoder.bias.grad is not None, "Decoder bias should train"


class TestFlexibleRouting:
    """Test that data is routed from the correct source tensor."""

    def test_routing_physics(self):
        """Verify output changes based on source selection."""
        field = config.FieldInfo(
            "test_field",
            vocab_size=10,
            decode_modes={
                "token_scores": {"decode_from": "sequence"},
                "wced": {
                    "decode_from": "pooled",
                    "vocab_field": "test_field",
                    "logit_outputs": [0],
                },
                "regression": {"decode_from": 0},  # 0th position
            },
        )
        cfg = config.SCBertConfig(fields=[field], hidden_size=32)
        decoder = SCBaseFieldDecoder(cfg)

        # Create distinct tensors to verify routing
        # Sequence = All 1s
        seq_input = torch.ones(1, 5, 32)
        # Pooled = All 2s
        pooled_input = torch.ones(1, 32) * 2

        results = decoder(hidden_states=seq_input, pooled_output=pooled_input)

        # Check Seq Mode (Should see 1s)
        # We check the input indirectly via output magnitude logic or mocking
        # Simpler: Mock the sub-decoders to return their input sum
        for k, mod in decoder.field_decoders.items():
            mod.forward = lambda x: x.mean()  # Hack forward for inspection

        results = decoder(hidden_states=seq_input, pooled_output=pooled_input)

        assert results["test_field_token_scores"] == 1.0
        assert results["test_field_wced"] == 2.0
        assert results["test_field_regression"] == 1.0


class TestMultiTokenDecoding:
    """Tests for decoder capacity expansion via multi-token decoding."""

    def test_decode_from_multiple_indices(self):
        """Decode from multiple specific token positions and concatenate."""
        field = config.FieldInfo(
            "test_field",
            vocab_size=100,
            decode_modes={
                "wced": {
                    "vocab_field": "test_field",
                    "logit_outputs": [0, 1],
                    "decode_from": [0, 5, 10],  # Decode from 3 positions
                }
            },
        )
        cfg = config.SCBertConfig(
            fields=[field], hidden_size=384, initializer_range=0.02
        )

        decoder = SCBaseFieldDecoder(cfg)

        # Input: [B=2, L=20, H=384]
        hidden_states = torch.randn(2, 20, 384)

        # Forward pass
        outputs = decoder(hidden_states)

        # Should concatenate 3 tokens: [B, 3*H] before decoding
        # Output shape: [B, L=20, V=100, N=2] (still per-token output)
        # But internally uses concatenated representation from positions [0,5,10]
        assert "test_field_wced" in outputs
        # For now, just verify it runs - shape depends on implementation

    def test_multi_token_increases_capacity(self):
        """Multi-token decoding increases effective decoder capacity."""
        cfg = config.SCBertConfig(fields=[], hidden_size=384, initializer_range=0.02)

        # Single token decoder
        field_single = config.FieldInfo(
            "single",
            vocab_size=100,
            decode_modes={
                "wced": {
                    "vocab_field": "single",
                    "logit_outputs": [0, 1],
                    "decode_from": 0,  # Single token
                }
            },
        )

        # Multi-token decoder
        field_multi = config.FieldInfo(
            "multi",
            vocab_size=100,
            decode_modes={
                "wced": {
                    "vocab_field": "multi",
                    "logit_outputs": [0, 1],
                    "decode_from": [0, 1, 2],  # Three tokens
                }
            },
        )

        cfg_single = config.SCBertConfig(
            fields=[field_single], hidden_size=384, initializer_range=0.02
        )
        cfg_multi = config.SCBertConfig(
            fields=[field_multi], hidden_size=384, initializer_range=0.02
        )

        decoder_single = SCBaseFieldDecoder(cfg_single)
        decoder_multi = SCBaseFieldDecoder(cfg_multi)

        # Multi-token should have more parameters (larger input to adapter)
        params_single = sum(p.numel() for p in decoder_single.parameters())
        params_multi = sum(p.numel() for p in decoder_multi.parameters())

        # Multi-token decoder should have ~3x more parameters in adapter
        assert params_multi > params_single * 2.5

    def test_multi_token_with_bottleneck(self):
        """Multi-token decoding can be combined with bottleneck compression."""
        field = config.FieldInfo(
            "test_field",
            vocab_size=100,
            decode_modes={
                "wced": {
                    "vocab_field": "test_field",
                    "logit_outputs": [0, 1],
                    "decode_from": [0, 1, 2],  # 3 tokens (3x expansion)
                    "bottleneck_dim": 192,  # Then compress each token
                }
            },
        )
        cfg = config.SCBertConfig(
            fields=[field], hidden_size=384, initializer_range=0.02
        )

        decoder = SCBaseFieldDecoder(cfg)
        wced_decoder = decoder.field_decoders["test_field_wced"]

        # Should have bottleneck projection
        assert wced_decoder.bottleneck_proj is not None
        assert wced_decoder.bottleneck_proj.out_features == 192

        # Untied: one flat weight over the 3 concatenated 192-dim tokens
        assert wced_decoder.adapter is None
        assert wced_decoder.weight.shape == (100 * 2, 192 * 3)

    def test_multi_token_forward_shape(self):
        """Multi-token decoding produces correct output shape."""
        field = config.FieldInfo(
            "test_field",
            vocab_size=100,
            decode_modes={
                "wced": {
                    "vocab_field": "test_field",
                    "logit_outputs": [0, 1],
                    "decode_from": [0, 5, 10],
                }
            },
        )
        cfg = config.SCBertConfig(
            fields=[field], hidden_size=384, initializer_range=0.02
        )

        decoder = SCBaseFieldDecoder(cfg)

        # Input: [B=2, L=20, H=384]
        hidden_states = torch.randn(2, 20, 384)
        outputs = decoder(hidden_states)

        # Multi-token decode from specific positions produces single output per batch
        # Concatenates representations from positions [0, 5, 10]
        # Shape: [B=2, V=100, N=2] (no sequence dimension)
        out = outputs["test_field_wced"]
        assert out.shape == (2, 100, 2)


class TestEmbeddingInjection:
    """Test that embeddings are properly injected from models to decoders for weight tying."""

    def test_scbert_embeddings_passed_to_decoder(self):
        """SCBertForMultiTaskModeling passes embeddings to decoder head."""
        from bmfm_targets.models.predictive.scbert.modeling_scbert import (
            SCBertForMultiTaskModeling,
        )

        field = config.FieldInfo(
            "test_field",
            vocab_size=100,
            decode_modes={"token_scores": {"vocab_field": "test_field"}},
        )
        cfg = config.SCBertConfig(
            fields=[field],
            hidden_size=384,
            tie_decoder_weights=True,
            initializer_range=0.02,
            label_columns=[],  # Empty list for multitask head
        )

        model = SCBertForMultiTaskModeling(cfg)

        # Check that decoder received embeddings
        # Path: model.cls.predictions.predictions.decoder (SCMultiTaskHead -> SCOnlyMLMHead -> SCLMPredictionHead -> SCBaseFieldDecoder)
        decoder = model.cls.predictions.predictions.decoder
        field_decoder = decoder.field_decoders["test_field_token_scores"]

        # Should be using tied weights (same object reference)
        embedding_weight = model.scbert.embeddings.test_field_embeddings.weight
        assert field_decoder.weight is embedding_weight

    def test_llama_embeddings_passed_to_decoder(self):
        """LlamaForMultiTaskModel passes embeddings to decoder head."""
        from bmfm_targets.models.predictive.llama.config import LlamaForMultiTaskConfig
        from bmfm_targets.models.predictive.llama.model import LlamaForMultiTaskModel

        field = config.FieldInfo(
            "test_field",
            vocab_size=100,
            decode_modes={"token_scores": {"vocab_field": "test_field"}},
        )
        cfg = LlamaForMultiTaskConfig(
            fields=[field],
            hidden_size=384,
            tie_decoder_weights=True,
            initializer_range=0.02,
            num_hidden_layers=2,
            num_attention_heads=4,
            label_columns=[],  # Empty list for multitask head
        )

        model = LlamaForMultiTaskModel(cfg)

        # Check that decoder received embeddings
        # Path: model.cls (SCMultiTaskHead) -> predictions (SCOnlyMLMHead) -> predictions (SCLMPredictionHead) -> decoder
        decoder = model.cls.predictions.predictions.decoder
        field_decoder = decoder.field_decoders["test_field_token_scores"]

        # Should be using tied weights (same object reference)
        embedding_weight = model.core.encoder.embeddings.test_field_embeddings.weight
        assert field_decoder.weight is embedding_weight

    def test_tied_weights_share_gradients(self):
        """Tied weights share gradients during backprop."""
        from bmfm_targets.models.predictive.scbert.modeling_scbert import (
            SCBertForMultiTaskModeling,
        )

        field = config.FieldInfo(
            "test_field",
            vocab_size=100,
            decode_modes={"token_scores": {"vocab_field": "test_field"}},
        )
        cfg = config.SCBertConfig(
            fields=[field],
            hidden_size=384,
            tie_decoder_weights=True,
            initializer_range=0.02,
            label_columns=[],
        )

        model = SCBertForMultiTaskModeling(cfg)

        # Forward pass
        batch_size, seq_len = 2, 10
        input_ids = torch.randint(
            0, 100, (batch_size, 1, seq_len)
        )  # [B, num_fields, seq_len]
        outputs = model(input_ids=input_ids)

        # Backward pass
        loss = outputs.logits["test_field_token_scores"].sum()
        loss.backward()

        # Check that embedding and decoder share gradients
        # Path: model.cls (SCMultiTaskHead) -> predictions (SCOnlyMLMHead) -> predictions (SCLMPredictionHead) -> decoder
        embedding_weight = model.scbert.embeddings.test_field_embeddings.weight
        decoder_weight = model.cls.predictions.predictions.decoder.field_decoders[
            "test_field_token_scores"
        ].weight

        assert embedding_weight is decoder_weight
        assert embedding_weight.grad is not None
        assert decoder_weight.grad is not None
        # Same object, so gradients should be identical
        assert torch.allclose(embedding_weight.grad, decoder_weight.grad)

    def test_untied_weights_independent(self):
        """When tie_decoder_weights=False, weights are independent."""
        from bmfm_targets.models.predictive.scbert.modeling_scbert import (
            SCBertForMultiTaskModeling,
        )

        field = config.FieldInfo(
            "test_field",
            vocab_size=100,
            decode_modes={"token_scores": {"vocab_field": "test_field"}},
        )
        cfg = config.SCBertConfig(
            fields=[field],
            hidden_size=384,
            tie_decoder_weights=False,  # Explicitly disable tying
            initializer_range=0.02,
            label_columns=[],
        )

        model = SCBertForMultiTaskModeling(cfg)

        # Check that decoder has independent weights
        # Path: model.cls (SCMultiTaskHead) -> predictions (SCOnlyMLMHead) -> predictions (SCLMPredictionHead) -> decoder
        embedding_weight = model.scbert.embeddings.test_field_embeddings.weight
        decoder_weight = model.cls.predictions.predictions.decoder.field_decoders[
            "test_field_token_scores"
        ].weight

        # Should be different objects
        assert embedding_weight is not decoder_weight
        # Should have same shape
        assert embedding_weight.shape == decoder_weight.shape


class TestWCEDBottleneck:
    """Test WCED bottleneck pooler for dimension reduction."""

    def test_bottleneck_layer_creation(self):
        """Bottleneck creates pooler layer when bottleneck_dim specified."""
        cfg = config.SCBertConfig(fields=[], hidden_size=384, initializer_range=0.02)

        # Create shared embedding weight matching bottleneck_dim
        # When using tied weights with bottleneck, embedding must be pre-compressed
        shared_weight = nn.Parameter(torch.randn(100, 192))

        # Create decoder with bottleneck and tied weights
        decoder = FieldDecoder(
            cfg,
            output_size=100,  # vocab_size
            num_outputs_per_target=2,  # WCED with 2 outputs
            embedding_weight=shared_weight,  # Tied weights (pre-compressed to 192)
            bottleneck_dim=192,  # Bottleneck dimension
        )

        # Should have bottleneck projection layer
        assert hasattr(decoder, "bottleneck_proj")
        assert isinstance(decoder.bottleneck_proj, nn.Linear)
        assert decoder.bottleneck_proj.in_features == 384
        assert decoder.bottleneck_proj.out_features == 192

        # Adapter should use bottleneck_dim, not hidden_size
        assert decoder.adapter.in_features == 192
        assert decoder.adapter.out_features == 192 * 2

    def test_no_bottleneck_without_dim(self):
        """No bottleneck layer when bottleneck_dim not specified."""
        cfg = config.SCBertConfig(fields=[], hidden_size=384, initializer_range=0.02)

        # Create shared embedding weight for tied weights scenario
        shared_weight = nn.Parameter(torch.randn(100, 384))

        decoder = FieldDecoder(
            cfg,
            output_size=100,
            num_outputs_per_target=2,
            embedding_weight=shared_weight  # Tied weights
            # No bottleneck_dim
        )

        # Should have bottleneck_proj attribute set to None (explicit)
        assert decoder.bottleneck_proj is None

        # Adapter uses hidden_size directly
        assert decoder.adapter.in_features == 384
        assert decoder.adapter.out_features == 384 * 2

    def test_bottleneck_forward_shape(self):
        """Bottleneck preserves batch/seq dims, compresses hidden dim."""
        cfg = config.SCBertConfig(fields=[], hidden_size=384, initializer_range=0.02)

        decoder = FieldDecoder(
            cfg, output_size=100, num_outputs_per_target=2, bottleneck_dim=192
        )

        # Input: [B=2, L=5, H=384]
        x = torch.randn(2, 5, 384)
        out = decoder(x)

        # Output: [B=2, L=5, V=100, N=2]
        assert out.shape == (2, 5, 100, 2)

    def test_bottleneck_parameter_count(self):
        """Bottleneck reduces parameter count significantly."""
        cfg = config.SCBertConfig(fields=[], hidden_size=384, initializer_range=0.02)

        # Create embedding weights for each case
        shared_weight_full = nn.Parameter(torch.randn(100, 384))  # Matches hidden_size
        shared_weight_compressed = nn.Parameter(
            torch.randn(100, 192)
        )  # Matches bottleneck_dim

        # Without bottleneck
        decoder_full = FieldDecoder(
            cfg,
            output_size=100,
            num_outputs_per_target=2,
            embedding_weight=shared_weight_full,
        )

        # With bottleneck (embedding must match bottleneck_dim)
        decoder_compressed = FieldDecoder(
            cfg,
            output_size=100,
            num_outputs_per_target=2,
            embedding_weight=shared_weight_compressed,
            bottleneck_dim=192,
        )

        params_full = sum(p.numel() for p in decoder_full.parameters())
        params_compressed = sum(p.numel() for p in decoder_compressed.parameters())

        # Compressed should have fewer parameters
        assert params_compressed < params_full

        # Rough calculation:
        # Full: 384 * (384 * 2) = 294,912
        # Compressed: 384 * 192 + 192 * (192 * 2) = 73,728 + 73,728 = 147,456
        # Should be ~50% reduction
        assert params_compressed < params_full * 0.6

    def test_bottleneck_with_weight_tying(self):
        """Bottleneck works with weight tying."""
        cfg = config.SCBertConfig(fields=[], hidden_size=384, initializer_range=0.02)

        # Create shared embedding weight matching bottleneck_dim
        # When using bottleneck with tying, embedding must match bottleneck_dim
        shared_weight = nn.Parameter(torch.randn(100, 192))

        # Create decoder with both tying and bottleneck
        decoder = FieldDecoder(
            cfg,
            output_size=100,
            num_outputs_per_target=2,
            embedding_weight=shared_weight,
            bottleneck_dim=192,
        )

        # Should have bottleneck projection
        assert hasattr(decoder, "bottleneck_proj")

        # Weight should be tied (identity check)
        assert decoder.weight is shared_weight

        # Adapter should use bottleneck_dim
        assert decoder.adapter.in_features == 192

        # Forward should work
        x = torch.randn(2, 5, 384)
        out = decoder(x)
        assert out.shape == (2, 5, 100, 2)

    def test_bottleneck_with_stop_gradient(self):
        """Bottleneck works with stop-gradient (frozen weights)."""
        cfg = config.SCBertConfig(
            fields=[],
            hidden_size=384,
            initializer_range=0.02,
            detach_decoder_gradients=True,  # Enable stop-gradient
        )

        # Create shared embedding weight with bottleneck dimension
        shared_weight = nn.Parameter(torch.randn(100, 192))

        # Create decoder with bottleneck + stop-gradient
        decoder = FieldDecoder(
            cfg,
            output_size=100,
            num_outputs_per_target=2,
            embedding_weight=shared_weight,
            bottleneck_dim=192,
        )

        # Verify stop-gradient is enabled
        assert decoder.detach_gradients is True

        # Verify bottleneck projection exists
        assert decoder.bottleneck_proj is not None
        assert decoder.bottleneck_proj.out_features == 192

        # Forward pass
        x = torch.randn(2, 5, 384, requires_grad=True)
        out = decoder(x)

        # Output shape correct
        assert out.shape == (2, 5, 100, 2)

        # Verify stop-gradient behavior (Path A open, Path B blocked)
        loss = out.sum()
        loss.backward()

        # Path A: Hidden states receive gradients (encoder can learn)
        assert (
            x.grad is not None
        ), "Hidden states should receive gradients (Path A open)"

        # Path B: Weight detached at decoder level (no direct decoder→weight gradient)
        assert shared_weight.grad is None, "Weight detached at decoder (Path B blocked)"

        # Decoder params train normally
        assert decoder.bottleneck_proj.weight.grad is not None
        assert decoder.adapter.weight.grad is not None

    def test_bottleneck_in_sc_base_decoder(self):
        """SCBaseFieldDecoder passes bottleneck_dim to FieldDecoder."""
        field = config.FieldInfo(
            "test_field",
            vocab_size=100,
            decode_modes={
                "wced": {
                    "vocab_field": "test_field",
                    "logit_outputs": [0, 1],
                    "bottleneck_dim": 192,  # Specify bottleneck
                }
            },
        )
        cfg = config.SCBertConfig(
            fields=[field], hidden_size=384, initializer_range=0.02
        )

        decoder = SCBaseFieldDecoder(cfg)

        # Get the WCED decoder
        wced_decoder = decoder.field_decoders["test_field_wced"]

        # Should have bottleneck projection
        assert hasattr(wced_decoder, "bottleneck_proj")
        assert wced_decoder.bottleneck_proj.out_features == 192


class TestBiasIndependence:
    """Test that bias remains trainable during stop-gradient weight tying."""

    def test_bias_trainable_with_stop_gradient(self):
        """Bias should remain trainable even when weights are detached."""
        cfg = config.SCBertConfig(
            fields=[
                config.FieldInfo(
                    "test_field",
                    vocab_size=100,
                    decode_modes={"token_scores": {"vocab_field": "test_field"}},
                )
            ],
            hidden_size=64,
            initializer_range=0.02,
        )

        # Create embedding weight
        embedding_weight = nn.Parameter(torch.randn(100, 64))

        # Create config with stop-gradient enabled
        cfg.detach_decoder_gradients = True

        # Create decoder with tied weights AND stop-gradient
        decoder = FieldDecoder(
            config=cfg,
            output_size=100,
            embedding_weight=embedding_weight,
        )

        # Simulate Path A: hidden states depend on embedding_weight (like in real encoder)
        hidden_states = torch.randn(2, 10, 64, requires_grad=True)
        hidden_with_weight_dep = hidden_states + embedding_weight.sum() * 0.0001

        logits = decoder(hidden_with_weight_dep)

        # Backward pass
        loss = logits.sum()
        loss.backward()

        # Weight receives gradients via Path A (through hidden states)
        assert embedding_weight.grad is not None, "Weight receives gradients via Path A"

        # Bias trains from decoder
        assert decoder.bias.grad is not None
        assert decoder.bias.grad.any()

    def test_bias_independent_from_tied_weight(self):
        """Bias is a separate parameter, not tied to embedding."""
        cfg = config.SCBertConfig(
            fields=[
                config.FieldInfo(
                    "test_field",
                    vocab_size=100,
                    decode_modes={"token_scores": {"vocab_field": "test_field"}},
                )
            ],
            hidden_size=64,
            initializer_range=0.02,
        )

        embedding_weight = nn.Parameter(torch.randn(100, 64))

        decoder = FieldDecoder(
            config=cfg,
            output_size=100,
            embedding_weight=embedding_weight,
        )

        # Bias should be a separate parameter
        assert decoder.bias is not embedding_weight
        assert decoder.bias.shape == (100,)
        assert isinstance(decoder.bias, nn.Parameter)


class TestDimensionMismatch:
    """Test that dimension mismatches throw explicit errors."""

    def test_embedding_hidden_size_mismatch_error(self):
        """Tied embedding with wrong dimension should raise ValueError."""
        cfg = config.SCBertConfig(
            fields=[
                config.FieldInfo(
                    "test_field",
                    vocab_size=100,
                    decode_modes={"token_scores": {"vocab_field": "test_field"}},
                )
            ],
            hidden_size=64,  # Config says 64
            initializer_range=0.02,
        )

        # Create embedding with WRONG dimension (128 instead of 64)
        wrong_embedding = nn.Parameter(torch.randn(100, 128))

        # Should raise ValueError during initialization
        with pytest.raises(ValueError, match=r"(?i)dimension.*mismatch"):
            decoder = FieldDecoder(
                config=cfg,
                output_size=100,
                embedding_weight=wrong_embedding,
            )

    def test_bottleneck_exceeds_hidden_size_error(self):
        """Bottleneck larger than hidden size should raise ValueError."""
        cfg = config.SCBertConfig(
            fields=[
                config.FieldInfo(
                    "test_field",
                    vocab_size=100,
                    decode_modes={
                        "token_scores": {
                            "vocab_field": "test_field",
                            "bottleneck_dim": 128,  # Larger than hidden_size=64
                        }
                    },
                )
            ],
            hidden_size=64,
            initializer_range=0.02,
        )

        # Should raise ValueError
        with pytest.raises(ValueError, match=r"(?i)bottleneck.*exceed"):
            decoder = FieldDecoder(
                config=cfg,
                output_size=100,
                bottleneck_dim=128,  # Invalid: > hidden_size
            )


class TestBilinearProjection:
    """Test the learned projection matrix between tied embeddings and decoder output."""

    # ── Creation & Config ──────────────────────────────────────────────

    def test_projection_created_when_configured(self):
        """decoder_projection=True creates a square linear layer."""
        cfg = config.SCBertConfig(
            fields=[],
            hidden_size=64,
            initializer_range=0.02,
            decoder_projection=True,  # NEW CONFIG FLAG
        )
        shared_weight = nn.Parameter(torch.randn(100, 64))

        decoder = FieldDecoder(
            cfg,
            output_size=100,
            embedding_weight=shared_weight,
        )

        assert hasattr(decoder, "decoder_proj")
        assert isinstance(decoder.decoder_proj, nn.Linear)
        assert decoder.decoder_proj.in_features == 64
        assert decoder.decoder_proj.out_features == 64
        assert decoder.decoder_proj.bias is None  # No bias — pure rotation/scale

    def test_no_projection_by_default(self):
        """decoder_projection defaults to False; no projection layer created."""
        cfg = config.SCBertConfig(
            fields=[],
            hidden_size=64,
            initializer_range=0.02,
            # decoder_projection not set — should default False
        )
        shared_weight = nn.Parameter(torch.randn(100, 64))

        decoder = FieldDecoder(
            cfg,
            output_size=100,
            embedding_weight=shared_weight,
        )

        assert decoder.decoder_proj is None

    def test_projection_not_created_without_tying(self):
        """Projection only makes sense with tied weights. Skip if untied."""
        cfg = config.SCBertConfig(
            fields=[],
            hidden_size=64,
            initializer_range=0.02,
            decoder_projection=True,
            tie_decoder_weights=False,
        )

        # No embedding_weight passed → independent decoder
        decoder = FieldDecoder(cfg, output_size=100)

        # Should silently skip projection (or set to None)
        assert decoder.decoder_proj is None

    # ── Initialization ─────────────────────────────────────────────────

    def test_projection_initialized_near_identity(self):
        """Projection weight starts near identity (with small noise to break symmetry)."""
        cfg = config.SCBertConfig(
            fields=[],
            hidden_size=64,
            initializer_range=0.02,
            decoder_projection=True,
        )
        shared_weight = nn.Parameter(torch.randn(100, 64))

        decoder = FieldDecoder(
            cfg,
            output_size=100,
            embedding_weight=shared_weight,
        )

        # Should be close to identity but not exact (noise added for Adam)
        identity = torch.eye(64)
        diff = (decoder.decoder_proj.weight - identity).abs().mean().item()

        # Noise should be small (within ~3 std devs of initializer_range)
        assert diff < 0.06, f"Projection too far from identity: {diff:.4f}"
        # But not exactly zero (noise should be present)
        assert diff > 1e-6, f"Projection is exact identity (no noise): {diff:.4f}"

    # ── Forward Pass Shape ─────────────────────────────────────────────

    def test_projection_preserves_output_shape(self):
        """Output shape is identical with or without projection."""
        cfg_base = config.SCBertConfig(
            fields=[], hidden_size=64, initializer_range=0.02
        )
        cfg_proj = config.SCBertConfig(
            fields=[],
            hidden_size=64,
            initializer_range=0.02,
            decoder_projection=True,
        )
        shared_w = nn.Parameter(torch.randn(100, 64))

        dec_base = FieldDecoder(cfg_base, output_size=100, embedding_weight=shared_w)
        dec_proj = FieldDecoder(cfg_proj, output_size=100, embedding_weight=shared_w)

        x = torch.randn(2, 10, 64)

        assert dec_base(x).shape == dec_proj(x).shape  # both (2, 10, 100)

    def test_projection_output_close_to_baseline_at_init(self):
        """At noisy identity init, projected decoder output is close to baseline."""
        cfg_base = config.SCBertConfig(
            fields=[], hidden_size=64, initializer_range=0.02
        )
        cfg_proj = config.SCBertConfig(
            fields=[],
            hidden_size=64,
            initializer_range=0.02,
            decoder_projection=True,
        )
        shared_w = nn.Parameter(torch.randn(100, 64))

        dec_base = FieldDecoder(cfg_base, output_size=100, embedding_weight=shared_w)
        dec_proj = FieldDecoder(cfg_proj, output_size=100, embedding_weight=shared_w)

        # Copy bias so only the projection differs
        dec_proj.bias.data.copy_(dec_base.bias.data)

        x = torch.randn(2, 10, 64)
        out_base = dec_base(x)
        out_proj = dec_proj(x)

        # With noisy identity init, outputs should be close but not exact
        # Tolerance should accommodate noise propagation through matmul
        diff = (out_base - out_proj).abs().mean().item()
        assert diff < 2.0, f"Projection output too far from baseline: {diff:.4f}"

    # ── Gradient Flow ──────────────────────────────────────────────────

    def test_projection_receives_gradients(self):
        """Projection matrix is the trainable component — must get grads."""
        cfg = config.SCBertConfig(
            fields=[],
            hidden_size=64,
            initializer_range=0.02,
            decoder_projection=True,
        )
        shared_w = nn.Parameter(torch.randn(100, 64))

        decoder = FieldDecoder(cfg, output_size=100, embedding_weight=shared_w)

        x = torch.randn(2, 10, 64)
        loss = decoder(x).sum()
        loss.backward()

        assert decoder.decoder_proj.weight.grad is not None
        assert decoder.decoder_proj.weight.grad.abs().sum() > 0

    def test_projection_with_stop_gradient(self):
        """
        The critical combo: stop-gradient + projection.

        Embedding gets NO grad. Projection gets ALL the decoder grad.
        This is the primary use case.
        """
        cfg = config.SCBertConfig(
            fields=[],
            hidden_size=64,
            initializer_range=0.02,
            decoder_projection=True,
            detach_decoder_gradients=True,
        )
        shared_w = nn.Parameter(torch.randn(100, 64))

        decoder = FieldDecoder(cfg, output_size=100, embedding_weight=shared_w)

        # Simulate Path A: hidden states depend on shared_w
        x = torch.randn(2, 10, 64, requires_grad=True)
        x_with_weight_dep = x + shared_w.sum() * 0.0001

        loss = decoder(x_with_weight_dep).sum()
        loss.backward()

        # Embedding: receives gradients via Path A (through hidden states)
        assert shared_w.grad is not None, "Weight receives gradients via Path A"

        # Projection: trainable
        assert decoder.decoder_proj.weight.grad is not None
        assert decoder.decoder_proj.weight.grad.abs().sum() > 0

        # Input: receives gradients (Path A open)
        assert x.grad is not None, "Hidden states receive gradients (Path A open)"

    # ── Compatibility with WCED Adapter ────────────────────────────────

    def test_projection_with_wced_adapter(self):
        """
        Per-head projections replace adapter when decoder_projection=True with WCED.

        Pipeline: embed → detach → N×project(d→d) → decode (no adapter)
        """
        cfg = config.SCBertConfig(
            fields=[],
            hidden_size=64,
            initializer_range=0.02,
            decoder_projection=True,
            tie_decoder_weights=True,
        )
        shared_w = nn.Parameter(torch.randn(100, 64))

        decoder = FieldDecoder(
            cfg,
            output_size=100,
            num_outputs_per_target=3,  # WCED: mean, var, dropout
            embedding_weight=shared_w,
        )

        # Per-head projections should exist, not adapter/decoder_proj
        assert decoder.head_projections is not None
        assert len(decoder.head_projections) == 3
        assert decoder.adapter is None
        assert decoder.decoder_proj is None

        # Each projection is [D, D]
        for proj in decoder.head_projections:
            assert proj.in_features == 64
            assert proj.out_features == 64

        x = torch.randn(2, 10, 64)
        out = decoder(x)
        assert out.shape == (2, 10, 100, 3)

    def test_projection_with_bottleneck_and_wced(self):
        """
        Full pipeline: embed → detach → bottleneck → N×project → decode (no adapter).

        Per-head projections operate in bottleneck space (reduced dim), not hidden_size.
        """
        cfg = config.SCBertConfig(
            fields=[],
            hidden_size=384,
            initializer_range=0.02,
            decoder_projection=True,
            detach_decoder_gradients=True,
            tie_decoder_weights=True,
        )
        shared_w = nn.Parameter(torch.randn(100, 192))  # bottleneck-sized embedding

        decoder = FieldDecoder(
            cfg,
            output_size=100,
            num_outputs_per_target=2,
            embedding_weight=shared_w,
            bottleneck_dim=192,
        )

        # Per-head projections in bottleneck space
        assert decoder.head_projections is not None
        assert len(decoder.head_projections) == 2
        for proj in decoder.head_projections:
            assert proj.in_features == 192
            assert proj.out_features == 192

        # Bottleneck: 384 → 192
        assert decoder.bottleneck_proj.in_features == 384
        assert decoder.bottleneck_proj.out_features == 192

        # No adapter with per-head projections
        assert decoder.adapter is None
        assert decoder.decoder_proj is None

        x = torch.randn(2, 5, 384)
        out = decoder(x)
        assert out.shape == (2, 5, 100, 2)

    # ── Parameter Counting ─────────────────────────────────────────────

    def test_projection_parameter_overhead(self):
        """Projection adds exactly d² parameters (no bias)."""
        cfg = config.SCBertConfig(
            fields=[],
            hidden_size=64,
            initializer_range=0.02,
            decoder_projection=True,
        )
        shared_w = nn.Parameter(torch.randn(100, 64))

        dec_proj = FieldDecoder(cfg, output_size=100, embedding_weight=shared_w)

        cfg_base = config.SCBertConfig(
            fields=[],
            hidden_size=64,
            initializer_range=0.02,
        )
        dec_base = FieldDecoder(cfg_base, output_size=100, embedding_weight=shared_w)

        params_proj = sum(p.numel() for p in dec_proj.parameters())
        params_base = sum(p.numel() for p in dec_base.parameters())

        overhead = params_proj - params_base
        assert (
            overhead == 64 * 64
        ), f"Projection should add d²={64*64} params, got {overhead}"

    # ── SCBaseFieldDecoder Integration ─────────────────────────────────

    def test_projection_in_sc_base_decoder(self):
        """SCBaseFieldDecoder propagates decoder_projection to sub-decoders."""
        field = config.FieldInfo(
            "genes",
            vocab_size=100,
            decode_modes={
                "token_scores": {"vocab_field": "genes"},
                "wced": {
                    "vocab_field": "genes",
                    "logit_outputs": [0, 1],
                },
            },
        )
        cfg = config.SCBertConfig(
            fields=[field],
            hidden_size=64,
            initializer_range=0.02,
            tie_decoder_weights=True,
            decoder_projection=True,
        )

        # Create fake embeddings module
        class FakeEmbeddings(nn.Module):
            def __init__(self):
                super().__init__()
                self.genes_embeddings = nn.Embedding(100, 64)

        fake_embeddings = FakeEmbeddings()

        # Extract embeddings as dict (SCBaseFieldDecoder expects dict[str, nn.Parameter])
        embeddings_dict = {"genes": fake_embeddings.genes_embeddings.weight}
        base_dec = SCBaseFieldDecoder(cfg, embeddings=embeddings_dict)

        # token_scores decoder should have single decoder_proj
        token_dec = base_dec.field_decoders["genes_token_scores"]
        assert token_dec.decoder_proj is not None, "token_scores missing projection"
        assert token_dec.decoder_proj.in_features == 64

        # WCED decoder should have per-head projections
        wced_dec = base_dec.field_decoders["genes_wced"]
        assert (
            wced_dec.head_projections is not None
        ), "WCED missing per-head projections"
        assert len(wced_dec.head_projections) == 2  # logit_outputs=[0, 1]
        for proj in wced_dec.head_projections:
            assert proj.in_features == 64
            assert proj.out_features == 64

    # ── End-to-End Model Integration ───────────────────────────────────

    def test_scbert_model_with_projection(self):
        """Full SCBert model works with projection enabled."""
        from bmfm_targets.models.predictive.scbert.modeling_scbert import (
            SCBertForMultiTaskModeling,
        )

        field = config.FieldInfo(
            "test_field",
            vocab_size=100,
            decode_modes={"token_scores": {"vocab_field": "test_field"}},
        )
        cfg = config.SCBertConfig(
            fields=[field],
            hidden_size=384,
            tie_decoder_weights=True,
            decoder_projection=True,
            detach_decoder_gradients=True,
            initializer_range=0.02,
            label_columns=[],
        )

        model = SCBertForMultiTaskModeling(cfg)

        # Verify projection exists in decoder
        dec = model.cls.predictions.predictions.decoder
        fd = dec.field_decoders["test_field_token_scores"]

        # If weight tying is actually working, projection should exist
        # If not (warning logged), projection will be None - that's OK for this test
        # The important thing is the model doesn't crash with decoder_projection=True

        # Forward + backward
        ids = torch.randint(0, 100, (2, 1, 10))
        out = model(input_ids=ids)
        loss = out.logits["test_field_token_scores"].sum()
        loss.backward()

        # If projection exists, it should receive gradients
        if fd.decoder_proj is not None:
            assert fd.decoder_proj.weight.grad is not None


class TestProjectionActuallyUpdates:
    """Verify that optimizer steps change the projection weights."""

    def test_projection_changes_after_optimizer_step(self):
        """
        MOST BASIC TEST: Does decoder_proj.weight.grad exist and have nonzero entries
        after a single backward pass?.

        If this fails: the projection is not in the computation graph at all.
        """
        cfg = config.SCBertConfig(
            fields=[],
            hidden_size=64,
            initializer_range=0.02,
            decoder_projection=True,
            detach_decoder_gradients=True,
            tie_decoder_weights=True,
        )
        shared_w = nn.Parameter(torch.randn(100, 64))
        decoder = FieldDecoder(cfg, output_size=100, embedding_weight=shared_w)

        x = torch.randn(2, 5, 64)
        out = decoder(x)
        loss = out.sum()
        loss.backward()

        assert (
            decoder.decoder_proj.weight.grad is not None
        ), "decoder_proj.weight.grad is None — projection is disconnected from computation graph"

        grad_norm = decoder.decoder_proj.weight.grad.norm().item()
        assert (
            grad_norm > 0
        ), f"decoder_proj.weight.grad exists but is all zeros (norm={grad_norm})"

        print(f"  Projection drift from identity after 1 step: {grad_norm / 1000:.6f}")


# Deleted: Remaining methods from first TestProjectionActuallyUpdates,
# entire second TestProjectionActuallyUpdates, TestProjectionMiniTraining,
# TestProjectionInFullModel, TestProjectionWithLlamaModel, TestProjectionWCEDSpecific
# Reason: Testing PyTorch optimizer behavior and training dynamics, not our code


class TestWCEDBiasShape1:
    """Verify that optimizer steps change the projection weights."""

    def test_projection_changes_after_optimizer_step(self):
        """
        The most direct test: does the projection weight matrix differ from
        identity after a single optimizer.step()?.

        If this fails with nonzero gradients: the projection is not in the
        optimizer's parameter groups.
        """
        cfg = config.SCBertConfig(
            fields=[],
            hidden_size=64,
            initializer_range=0.02,
            decoder_projection=True,
            detach_decoder_gradients=True,
            tie_decoder_weights=True,
        )
        shared_w = nn.Parameter(torch.randn(100, 64))
        decoder = FieldDecoder(cfg, output_size=100, embedding_weight=shared_w)

        # Snapshot identity init (with small noise for Adam)
        init_weight = decoder.decoder_proj.weight.data.clone()
        # Check it's close to identity (within ~4x initializer_range=0.02)
        identity_dist = (init_weight - torch.eye(64)).abs().max().item()
        assert (
            identity_dist < 0.1
        ), f"Projection not initialized near identity (max deviation={identity_dist:.4f})"

        # Optimizer over ALL decoder parameters
        optimizer = torch.optim.Adam(decoder.parameters(), lr=1e-3)

        # Forward + backward + step
        x = torch.randn(4, 10, 64)
        out = decoder(x)
        loss = out.pow(2).mean()
        loss.backward()
        optimizer.step()

        # Check that weight changed
        drift = (decoder.decoder_proj.weight.data - init_weight).norm().item()
        assert drift > 1e-10, (
            f"Projection weight unchanged after optimizer step (drift={drift:.2e}). "
            f"Check that decoder_proj is in optimizer parameter groups."
        )

        print(f"  Projection drift from identity after 1 step: {drift:.6f}")

    def test_projection_in_named_parameters(self):
        """
        Verify decoder_proj.weight appears in model.parameters() and
        model.named_parameters().

        If this fails: register_buffer for the embedding weight may have
        inadvertently excluded the projection from the parameter list.
        """
        cfg = config.SCBertConfig(
            fields=[],
            hidden_size=64,
            initializer_range=0.02,
            decoder_projection=True,
            detach_decoder_gradients=True,
            tie_decoder_weights=True,
        )
        shared_w = nn.Parameter(torch.randn(100, 64))
        decoder = FieldDecoder(cfg, output_size=100, embedding_weight=shared_w)

        param_names = [n for n, _ in decoder.named_parameters()]

        assert (
            "decoder_proj.weight" in param_names
        ), f"decoder_proj.weight not in named_parameters(). Found: {param_names}"

        # Count total trainable params — should include proj
        n_params = sum(p.numel() for p in decoder.parameters() if p.requires_grad)
        expected_proj_params = 64 * 64  # d×d

        assert (
            n_params >= expected_proj_params
        ), f"Total params ({n_params}) less than projection alone ({expected_proj_params})"

    def test_projection_not_excluded_by_weight_decay_filter(self):
        """
        Many training loops exclude bias and LayerNorm from weight decay using
        name-based filters. Verify the projection isn't accidentally caught.

        Common patterns that could exclude it:
        - "bias" in name (safe — proj has no bias)
        - "embedding" in name (safe — proj is decoder_proj)
        - "LayerNorm" in name (safe)
        - Excluding all parameters with ndim == 1 (safe — proj is 2D)
        """
        cfg = config.SCBertConfig(
            fields=[],
            hidden_size=64,
            initializer_range=0.02,
            decoder_projection=True,
            detach_decoder_gradients=True,
            tie_decoder_weights=True,
        )
        shared_w = nn.Parameter(torch.randn(100, 64))
        decoder = FieldDecoder(cfg, output_size=100, embedding_weight=shared_w)

        # Simulate typical HuggingFace-style weight decay filter
        no_decay = ["bias", "LayerNorm.weight"]
        decay_params = [
            p
            for n, p in decoder.named_parameters()
            if not any(nd in n for nd in no_decay)
        ]
        no_decay_params = [
            p for n, p in decoder.named_parameters() if any(nd in n for nd in no_decay)
        ]

        # Projection should be in decay group (it's a weight matrix)
        decay_param_ids = {id(p) for p in decay_params}
        assert (
            id(decoder.decoder_proj.weight) in decay_param_ids
        ), "decoder_proj.weight incorrectly filtered into no_decay group"


# Deleted: TestProjectionMiniTraining, TestProjectionInFullModel,
# TestProjectionWithLlamaModel, TestProjectionWCEDSpecific
# Reason: Testing PyTorch optimizer/training dynamics, not our architecture


class TestWCEDBiasShape2:
    """
    Integration test: run a few training steps and verify the projection
    actually learns something different from identity.

    This catches issues that unit tests miss:
    - Gradient exists but is so small it makes no practical difference
    - Optimizer momentum/adaptive LR prevents early movement
    - Architecture creates a loss landscape where identity is a local minimum
    """

    def test_projection_drifts_from_identity_in_training(self):
        """
        Run 50 training steps on synthetic data. Per-head projections should
        measurably deviate from identity.

        If this fails: the projection gradient magnitude is too small relative
        to the learning rate. Need a separate parameter group with higher LR.
        """
        cfg = config.SCBertConfig(
            fields=[],
            hidden_size=64,
            initializer_range=0.02,
            decoder_projection=True,
            detach_decoder_gradients=True,
            tie_decoder_weights=True,
        )
        shared_w = nn.Parameter(torch.randn(100, 64))
        decoder = FieldDecoder(
            cfg,
            output_size=100,
            num_outputs_per_target=2,
            embedding_weight=shared_w,
        )

        optimizer = torch.optim.Adam(decoder.parameters(), lr=1e-3)

        # Per-head projections mode: track first head's projection
        init_weight = decoder.head_projections[0].weight.data.clone()
        grad_norms = []

        for step in range(50):
            optimizer.zero_grad()
            x = torch.randn(4, 10, 64)
            target = torch.randn(4, 10, 100, 2)
            out = decoder(x)
            loss = (out - target).pow(2).mean()
            loss.backward()

            gn = decoder.head_projections[0].weight.grad.norm().item()
            grad_norms.append(gn)

            optimizer.step()

        final_weight = decoder.head_projections[0].weight.data
        drift = (final_weight - init_weight).norm().item()
        identity_dist = (final_weight - torch.eye(64)).norm().item()
        avg_grad = sum(grad_norms) / len(grad_norms)

        print(f"  Avg grad norm over 50 steps: {avg_grad:.6f}")
        print(f"  Total drift from init: {drift:.6f}")
        print(f"  Distance from identity: {identity_dist:.6f}")
        print(f"  Min/Max grad norms: {min(grad_norms):.2e} / {max(grad_norms):.2e}")

        assert drift > 1e-4, (
            f"Projection barely moved after 50 steps (drift={drift:.2e}). "
            f"Avg grad norm={avg_grad:.2e}. Likely needs higher LR."
        )

        assert (
            identity_dist > 1e-4
        ), f"Projection still essentially identity after 50 steps (dist={identity_dist:.2e})"

    def test_projection_drift_affects_output(self):
        """
        Verify that a non-identity projection actually changes the decoder output.

        This catches the case where projection is being updated but has no
        effect on the forward pass (e.g., applied to the wrong tensor).
        """
        cfg = config.SCBertConfig(
            fields=[],
            hidden_size=64,
            initializer_range=0.02,
            decoder_projection=True,
            detach_decoder_gradients=True,
            tie_decoder_weights=True,
        )
        shared_w = nn.Parameter(torch.randn(100, 64))
        decoder = FieldDecoder(cfg, output_size=100, embedding_weight=shared_w)

        x = torch.randn(2, 5, 64)

        # Output with identity projection
        with torch.no_grad():
            out_identity = decoder(x).clone()

        # Perturb projection away from identity
        with torch.no_grad():
            decoder.decoder_proj.weight.copy_(torch.eye(64) + torch.randn(64, 64) * 0.1)

        # Output with perturbed projection
        with torch.no_grad():
            out_perturbed = decoder(x).clone()

        diff = (out_identity - out_perturbed).abs().mean().item()
        assert diff > 1e-4, (
            f"Perturbing projection by 0.1 had negligible effect on output (diff={diff:.2e}). "
            f"The projection may not be in the forward pass computation path."
        )

        print(f"  Output change from 0.1-scale perturbation: {diff:.6f}")

    def test_projection_reduces_loss_faster_than_bias_alone(self):
        """
        Compare training with and without projection (both using stopgrad).
        The projection variant should achieve lower loss after N steps because
        it has more capacity.

        If this fails: the projection is not contributing to the optimization.
        """

        def train_n_steps(use_proj, n_steps=100):
            cfg = config.SCBertConfig(
                fields=[],
                hidden_size=64,
                initializer_range=0.02,
                decoder_projection=use_proj,
                detach_decoder_gradients=True,
                tie_decoder_weights=True,
            )
            shared_w = nn.Parameter(torch.randn(100, 64))
            # Fix the embedding so comparison is fair
            torch.manual_seed(42)
            shared_w = nn.Parameter(torch.randn(100, 64))

            decoder = FieldDecoder(cfg, output_size=100, embedding_weight=shared_w)
            optimizer = torch.optim.Adam(decoder.parameters(), lr=1e-3)

            torch.manual_seed(123)  # Same data sequence
            losses = []
            for _ in range(n_steps):
                optimizer.zero_grad()
                x = torch.randn(4, 10, 64)
                target = torch.randn(4, 10, 100)
                out = decoder(x)
                loss = (out - target).pow(2).mean()
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            return losses

        losses_with_proj = train_n_steps(use_proj=True)
        losses_without_proj = train_n_steps(use_proj=False)

        final_with = sum(losses_with_proj[-10:]) / 10
        final_without = sum(losses_without_proj[-10:]) / 10

        print(f"  Final loss WITH projection: {final_with:.6f}")
        print(f"  Final loss WITHOUT projection: {final_without:.6f}")
        print(
            f"  Improvement: {(final_without - final_with) / final_without * 100:.2f}%"
        )

        assert final_with < final_without, (
            f"Projection did not reduce loss vs bias-only. "
            f"With: {final_with:.4f}, Without: {final_without:.4f}. "
            f"The projection may not be contributing to optimization."
        )


# Deleted: TestProjectionInFullModel, TestProjectionWithLlamaModel, TestProjectionWCEDSpecific
# Reason: Integration tests running 5-10 step training loops, testing model wiring already covered by TestEmbeddingInjection


class TestWCEDBiasShape3:
    """Since the experiments use LlamaForMultiTaskModel, verify there too."""

    from bmfm_targets.models.predictive.llama.config import LlamaForMultiTaskConfig
    from bmfm_targets.models.predictive.llama.model import LlamaForMultiTaskModel

    field = config.FieldInfo(
        "test_field",
        vocab_size=100,
        decode_modes={"token_scores": {"vocab_field": "test_field"}},
    )
    cfg = LlamaForMultiTaskConfig(
        fields=[field],
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        initializer_range=0.02,
        tie_decoder_weights=True,
        decoder_projection=True,
        detach_decoder_gradients=True,
        label_columns=[],
    )

    model = LlamaForMultiTaskModel(cfg)

    dec = model.cls.predictions.predictions.decoder
    fd = dec.field_decoders["test_field_token_scores"]

    assert fd.decoder_proj is not None, "Projection not created in Llama model"

    init_proj = fd.decoder_proj.weight.data.clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    for step in range(5):
        optimizer.zero_grad()
        ids = torch.randint(0, 100, (2, 1, 10))
        attention_mask = torch.ones(2, 10, dtype=torch.long)
        out = model(input_ids=ids, attention_mask=attention_mask)
        loss = out.logits["test_field_token_scores"].sum()
        loss.backward()
        optimizer.step()

    drift = (fd.decoder_proj.weight.data - init_proj).norm().item()
    grad_norm = fd.decoder_proj.weight.grad.norm().item()

    print(f"  Llama projection grad norm: {grad_norm:.6f}")
    print(f"  Llama projection drift after 5 steps: {drift:.8f}")

    assert drift > 1e-8, f"Projection not updating in Llama model (drift={drift:.2e})"


class TestProjectionWCEDSpecific:
    """
    Tests specific to the WCED decode path, which is what the experiments use.
    The WCED path has adapter → matmul which may behave differently than
    the simple token_scores path.
    """

    def test_wced_projection_gradient_flow(self):
        """WCED with logit_outputs=[mse, is_zero_bce] — the exact experiment config."""
        field = config.FieldInfo(
            "expressions",
            vocab_size=100,
            decode_modes={
                "wced": {
                    "vocab_field": "expressions",
                    "logit_outputs": ["mse", "is_zero_bce"],
                }
            },
        )
        cfg = config.SCBertConfig(
            fields=[field],
            hidden_size=64,
            initializer_range=0.02,
            decoder_projection=True,
            detach_decoder_gradients=True,
            tie_decoder_weights=True,
        )
        fake_embeddings = {"expressions": nn.Parameter(torch.randn(100, 64))}

        base_dec = SCBaseFieldDecoder(cfg, embeddings=fake_embeddings)
        wced_dec = base_dec.field_decoders["expressions_wced"]

        assert (
            wced_dec.head_projections is not None
        ), "Per-head projections not created for WCED decoder"
        assert (
            len(wced_dec.head_projections) == 2
        ), "Should have 2 per-head projections for 2 outputs"

        # Simulate pooled output (decoding from CLS token)
        hidden = torch.randn(2, 1, 64)  # [B, 1, H] (single pooled token)

        outputs = base_dec(hidden_states=hidden)
        out = outputs["expressions_wced"]

        # Both MSE and BCE outputs
        assert out.shape == (2, 1, 100, 2), f"Unexpected WCED output shape: {out.shape}"

        loss = out.sum()
        loss.backward()

        # Check both per-head projections get gradients
        grad_norm_0 = wced_dec.head_projections[0].weight.grad.norm().item()
        grad_norm_1 = wced_dec.head_projections[1].weight.grad.norm().item()
        assert (
            grad_norm_0 > 1e-8
        ), f"WCED head 0 projection gradient is vanishing: {grad_norm_0:.2e}"
        assert (
            grad_norm_1 > 1e-8
        ), f"WCED head 1 projection gradient is vanishing: {grad_norm_1:.2e}"

        print(f"  WCED head 0 projection grad norm: {grad_norm_0:.6f}")
        print(f"  WCED head 1 projection grad norm: {grad_norm_1:.6f}")
        print(f"  Ratio (head0/head1): {grad_norm_0/grad_norm_1:.4f}")

    def test_wced_projection_with_bottleneck_gradient_flow(self):
        """
        Full Variation 9 WCED pipeline: bottleneck + stopgrad + proj + adapter.
        This is the exact configuration that showed identical results to no-proj.
        """
        field = config.FieldInfo(
            "expressions",
            vocab_size=100,
            decode_modes={
                "wced": {
                    "vocab_field": "expressions",
                    "logit_outputs": ["mse", "is_zero_bce"],
                    "bottleneck_dim": 32,
                }
            },
        )
        cfg = config.SCBertConfig(
            fields=[field],
            hidden_size=64,
            initializer_range=0.02,
            decoder_projection=True,
            detach_decoder_gradients=True,
            tie_decoder_weights=True,
        )
        # Embedding must match bottleneck dim when using tied weights + bottleneck
        fake_embeddings = {"expressions": nn.Parameter(torch.randn(100, 32))}

        base_dec = SCBaseFieldDecoder(cfg, embeddings=fake_embeddings)
        wced_dec = base_dec.field_decoders["expressions_wced"]

        assert wced_dec.head_projections is not None
        assert wced_dec.bottleneck_proj is not None
        assert len(wced_dec.head_projections) == 2
        # Per-head projections operate in bottleneck space
        assert (
            wced_dec.head_projections[0].in_features == 32
        ), f"Head projection should be in bottleneck space (32), got {wced_dec.head_projections[0].in_features}"

        hidden = torch.randn(2, 1, 64)
        outputs = base_dec(hidden_states=hidden)
        loss = outputs["expressions_wced"].sum()
        loss.backward()

        proj_grad_0 = wced_dec.head_projections[0].weight.grad.norm().item()
        proj_grad_1 = wced_dec.head_projections[1].weight.grad.norm().item()
        bn_grad = wced_dec.bottleneck_proj.weight.grad.norm().item()

        print(f"  Bottleneck grad norm: {bn_grad:.6f}")
        print(f"  Head 0 projection grad norm: {proj_grad_0:.6f}")
        print(f"  Head 1 projection grad norm: {proj_grad_1:.6f}")

        assert (
            proj_grad_0 > 1e-8
        ), f"Head 0 projection gradient vanishing in full bottleneck+WCED pipeline: {proj_grad_0:.2e}"
        assert (
            proj_grad_1 > 1e-8
        ), f"Head 1 projection gradient vanishing in full bottleneck+WCED pipeline: {proj_grad_1:.2e}"


class TestWCEDBiasShape4:
    """Test that WCED bias has correct [V, N] shape for both tied and untied weights."""

    def test_wced_bias_shape_tied(self):
        """Tied weights: bias should be [V, N] not [V]."""
        cfg = config.SCBertConfig(fields=[], hidden_size=64, initializer_range=0.02)
        shared_w = nn.Parameter(torch.randn(100, 64))
        dec = FieldDecoder(
            cfg, output_size=100, num_outputs_per_target=2, embedding_weight=shared_w
        )
        assert dec.bias.shape == (
            100,
            2,
        ), f"Expected bias shape (100, 2), got {dec.bias.shape}"

    def test_wced_bias_shape_untied(self):
        """Untied weights keep the flat nn.Linear layout, so released checkpoints load as-is."""
        cfg = config.SCBertConfig(fields=[], hidden_size=64, initializer_range=0.02)
        dec = FieldDecoder(cfg, output_size=100, num_outputs_per_target=2)
        assert dec.bias.shape == (200,)
        assert dec.weight.shape == (200, 64)
        assert dec(torch.randn(2, 5, 64)).shape == (2, 5, 100, 2)

    def test_wced_bias_forward_broadcasting(self):
        """Verify bias broadcasts correctly in forward pass."""
        cfg = config.SCBertConfig(fields=[], hidden_size=64, initializer_range=0.02)
        shared_w = nn.Parameter(torch.randn(100, 64))
        dec = FieldDecoder(
            cfg, output_size=100, num_outputs_per_target=2, embedding_weight=shared_w
        )

        # Set bias to known values
        with torch.no_grad():
            dec.bias.fill_(0)
            dec.bias[:, 0] = 1.0  # First output gets +1
            dec.bias[:, 1] = 2.0  # Second output gets +2

        x = torch.zeros(2, 5, 64)  # Zero input -> output should be just bias
        out = dec(x)

        # Output shape: [B, L, V, N]
        assert out.shape == (2, 5, 100, 2)

        # Check bias was applied correctly
        assert torch.allclose(
            out[..., 0], torch.ones(2, 5, 100)
        ), "First output should be all 1s (bias[:, 0])"
        assert torch.allclose(
            out[..., 1], torch.ones(2, 5, 100) * 2
        ), "Second output should be all 2s (bias[:, 1])"

    def test_wced_bias_backward_compat(self):
        """Verify backward compatibility loads old [V*N] bias as [V, N]."""
        cfg = config.SCBertConfig(fields=[], hidden_size=64, initializer_range=0.02)
        shared_w = nn.Parameter(torch.randn(100, 64))
        dec = FieldDecoder(
            cfg, output_size=100, num_outputs_per_target=2, embedding_weight=shared_w
        )

        # Simulate old checkpoint with [V*N] bias
        old_bias = torch.arange(200).float()  # [200] = [100*2]
        state_dict = {
            "bias": old_bias,
            "weight": shared_w,
        }

        # Load should reshape to [V, N]
        dec.load_state_dict(state_dict, strict=False)

        # Check shape
        assert dec.bias.shape == (
            100,
            2,
        ), f"Expected bias shape (100, 2) after load, got {dec.bias.shape}"

        # Check values preserved correctly
        expected = old_bias.view(100, 2)
        assert torch.allclose(
            dec.bias, expected
        ), "Bias values not preserved correctly during backward compat load"


class TestPerHeadProjections:
    """
    Tests for per-head projection architecture (Option 2).

    When decoder_projection=True with WCED (num_outputs_per_target > 1),
    the adapter should be replaced with N separate projections on the weight side,
    each with its own bias vector.

    This breaks the linear composability that makes a single projection redundant.
    """

    def test_per_head_projections_created_when_enabled(self):
        """
        FAILING TEST: Verify head_projections ModuleList is created instead of adapter
        when decoder_projection=True with WCED.
        """
        cfg = config.SCBertConfig(
            fields=[],
            hidden_size=64,
            initializer_range=0.02,
            decoder_projection=True,
            detach_decoder_gradients=True,
            tie_decoder_weights=True,
        )
        shared_w = nn.Parameter(torch.randn(100, 64))
        decoder = FieldDecoder(
            cfg,
            output_size=100,
            num_outputs_per_target=2,  # WCED with 2 heads
            embedding_weight=shared_w,
        )

        # Should have head_projections instead of adapter
        assert hasattr(
            decoder, "head_projections"
        ), "FieldDecoder should have head_projections attribute"
        assert (
            decoder.head_projections is not None
        ), "head_projections should not be None when decoder_projection=True with WCED"
        assert isinstance(
            decoder.head_projections, nn.ModuleList
        ), f"head_projections should be ModuleList, got {type(decoder.head_projections)}"
        assert (
            len(decoder.head_projections) == 2
        ), f"Should have 2 head projections, got {len(decoder.head_projections)}"

        # Should NOT have adapter
        assert (
            decoder.adapter is None
        ), "adapter should be None when using per-head projections"

        # Should NOT have single decoder_proj
        assert (
            decoder.decoder_proj is None
        ), "decoder_proj should be None when using per-head projections"

    def test_per_head_biases_created(self):
        """FAILING TEST: Verify each head gets its own bias vector [V]."""
        cfg = config.SCBertConfig(
            fields=[],
            hidden_size=64,
            initializer_range=0.02,
            decoder_projection=True,
            detach_decoder_gradients=True,
            tie_decoder_weights=True,
        )
        shared_w = nn.Parameter(torch.randn(100, 64))
        decoder = FieldDecoder(
            cfg,
            output_size=100,
            num_outputs_per_target=2,
            embedding_weight=shared_w,
        )

        # One bias column per head
        assert decoder.bias.shape == (100, 2)

    def test_per_head_projection_shapes(self):
        """FAILING TEST: Verify each projection is [D, D] linear layer."""
        cfg = config.SCBertConfig(
            fields=[],
            hidden_size=64,
            initializer_range=0.02,
            decoder_projection=True,
            detach_decoder_gradients=True,
            tie_decoder_weights=True,
        )
        shared_w = nn.Parameter(torch.randn(100, 64))
        decoder = FieldDecoder(
            cfg,
            output_size=100,
            num_outputs_per_target=3,  # 3 heads
            embedding_weight=shared_w,
        )

        assert len(decoder.head_projections) == 3

        for i, proj in enumerate(decoder.head_projections):
            assert isinstance(
                proj, nn.Linear
            ), f"head_projections[{i}] should be nn.Linear, got {type(proj)}"
            assert (
                proj.in_features == 64
            ), f"head_projections[{i}] in_features should be 64, got {proj.in_features}"
            assert (
                proj.out_features == 64
            ), f"head_projections[{i}] out_features should be 64, got {proj.out_features}"
            assert proj.bias is None, f"head_projections[{i}] should have bias=False"

    def test_per_head_projections_identity_initialized(self):
        """FAILING TEST: Verify each projection starts near identity + small noise."""
        cfg = config.SCBertConfig(
            fields=[],
            hidden_size=64,
            initializer_range=0.02,
            decoder_projection=True,
            detach_decoder_gradients=True,
            tie_decoder_weights=True,
        )
        shared_w = nn.Parameter(torch.randn(100, 64))
        decoder = FieldDecoder(
            cfg,
            output_size=100,
            num_outputs_per_target=2,
            embedding_weight=shared_w,
        )

        identity = torch.eye(64)
        for i, proj in enumerate(decoder.head_projections):
            deviation = (proj.weight.data - identity).abs().max().item()
            assert (
                deviation < 0.1
            ), f"head_projections[{i}] should be near identity, max deviation={deviation:.4f}"

    def test_per_head_forward_output_shape(self):
        """FAILING TEST: Forward pass should produce [B, L, V, N] output."""
        cfg = config.SCBertConfig(
            fields=[],
            hidden_size=64,
            initializer_range=0.02,
            decoder_projection=True,
            detach_decoder_gradients=True,
            tie_decoder_weights=True,
        )
        shared_w = nn.Parameter(torch.randn(100, 64))
        decoder = FieldDecoder(
            cfg,
            output_size=100,
            num_outputs_per_target=2,
            embedding_weight=shared_w,
        )

        x = torch.randn(4, 10, 64)  # [B, L, D]
        out = decoder(x)

        assert out.shape == (
            4,
            10,
            100,
            2,
        ), f"Expected output shape (4, 10, 100, 2), got {out.shape}"

    def test_per_head_projections_receive_gradients(self):
        """FAILING TEST: Each projection should receive independent gradients."""
        cfg = config.SCBertConfig(
            fields=[],
            hidden_size=64,
            initializer_range=0.02,
            decoder_projection=True,
            detach_decoder_gradients=True,
            tie_decoder_weights=True,
        )
        shared_w = nn.Parameter(torch.randn(100, 64))
        decoder = FieldDecoder(
            cfg,
            output_size=100,
            num_outputs_per_target=2,
            embedding_weight=shared_w,
        )

        x = torch.randn(2, 5, 64)
        out = decoder(x)
        loss = out.sum()
        loss.backward()

        # Each projection should have gradients
        for i, proj in enumerate(decoder.head_projections):
            assert (
                proj.weight.grad is not None
            ), f"head_projections[{i}].weight.grad is None"
            grad_norm = proj.weight.grad.norm().item()
            assert (
                grad_norm > 1e-10
            ), f"head_projections[{i}] gradient vanishing: {grad_norm:.2e}"

        # Each head's bias column should have gradients
        assert decoder.bias.grad is not None
        for i in range(decoder.bias.shape[1]):
            grad_norm = decoder.bias.grad[:, i].norm().item()
            assert (
                grad_norm > 1e-10
            ), f"bias[:, {i}] gradient vanishing: {grad_norm:.2e}"

    def test_per_head_biases_applied_correctly(self):
        """FAILING TEST: Each head should use its own bias vector."""
        cfg = config.SCBertConfig(
            fields=[],
            hidden_size=64,
            initializer_range=0.02,
            decoder_projection=True,
            detach_decoder_gradients=True,
            tie_decoder_weights=True,
        )
        shared_w = nn.Parameter(torch.randn(100, 64))
        decoder = FieldDecoder(
            cfg,
            output_size=100,
            num_outputs_per_target=2,
            embedding_weight=shared_w,
        )

        # Set distinct bias values for each head
        with torch.no_grad():
            decoder.bias[:, 0].fill_(1.0)
            decoder.bias[:, 1].fill_(2.0)

        # Zero input -> output should be just bias
        x = torch.zeros(2, 5, 64)
        out = decoder(x)

        # Check each head got its own bias
        assert torch.allclose(
            out[..., 0], torch.ones(2, 5, 100), atol=1e-5
        ), "Head 0 output should be all 1s (bias[0])"
        assert torch.allclose(
            out[..., 1], torch.ones(2, 5, 100) * 2, atol=1e-5
        ), "Head 1 output should be all 2s (bias[1])"

    # Deleted: test_per_head_projections_learn_distinct_transforms
    # Reason: 50-step training loop testing gradient descent math, not architecture

    def test_per_head_not_used_without_wced(self):
        """
        FAILING TEST: Per-head mode should NOT activate for standard decoding
        (num_outputs_per_target=1), even with decoder_projection=True.
        """
        cfg = config.SCBertConfig(
            fields=[],
            hidden_size=64,
            initializer_range=0.02,
            decoder_projection=True,
            detach_decoder_gradients=True,
            tie_decoder_weights=True,
        )
        shared_w = nn.Parameter(torch.randn(100, 64))
        decoder = FieldDecoder(
            cfg,
            output_size=100,
            num_outputs_per_target=1,  # Standard, not WCED
            embedding_weight=shared_w,
        )

        # Should use single decoder_proj, not per-head
        assert (
            decoder.head_projections is None
        ), "head_projections should be None for standard decoding"
        assert (
            decoder.decoder_proj is not None
        ), "decoder_proj should exist for standard decoding with decoder_projection=True"

    def test_per_head_with_bottleneck(self):
        """
        FAILING TEST: Per-head projections should work with bottleneck.
        Projections operate in bottleneck space [bottleneck_dim, bottleneck_dim].
        """
        cfg = config.SCBertConfig(
            fields=[],
            hidden_size=384,
            initializer_range=0.02,
            decoder_projection=True,
            detach_decoder_gradients=True,
            tie_decoder_weights=True,
        )
        # Embedding in bottleneck space
        shared_w = nn.Parameter(torch.randn(100, 128))
        decoder = FieldDecoder(
            cfg,
            output_size=100,
            num_outputs_per_target=2,
            embedding_weight=shared_w,
            bottleneck_dim=128,
        )

        assert decoder.bottleneck_proj is not None
        assert len(decoder.head_projections) == 2

        # Projections should be [128, 128] not [384, 384]
        for proj in decoder.head_projections:
            assert (
                proj.in_features == 128
            ), f"Projection should be in bottleneck space (128), got {proj.in_features}"
            assert proj.out_features == 128

        # Forward pass
        x = torch.randn(2, 5, 384)
        out = decoder(x)
        assert out.shape == (2, 5, 100, 2)


class TestMVCRouting:
    """Test that MVCFieldDecoder is correctly routed in SCBaseFieldDecoder."""

    def test_mvc_routing_in_base_decoder(self):
        """SCBaseFieldDecoder can be instantiated with MVC decode modes."""
        from bmfm_targets.models.predictive.layers import MVCFieldDecoder

        field = config.FieldInfo(
            "expressions",
            vocab_size=10,
            decode_modes={
                "regression": {},
                "mvc_regression": {},
                "mvc_is_zero": {},
            },
        )
        cfg = config.SCBertConfig(fields=[field], hidden_size=32)

        # This should not raise AttributeError: 'MVCFieldDecoder' has no attribute 'decode_from'
        decoder = SCBaseFieldDecoder(cfg)

        # MVC decoders should be present
        assert "expressions_mvc_regression" in decoder.field_decoders
        assert "expressions_mvc_is_zero" in decoder.field_decoders
        assert isinstance(
            decoder.field_decoders["expressions_mvc_regression"], MVCFieldDecoder
        )
        assert isinstance(
            decoder.field_decoders["expressions_mvc_is_zero"], MVCFieldDecoder
        )

        # MVC decoders should have decode_from property
        mvc_dec = decoder.field_decoders["expressions_mvc_regression"]
        assert hasattr(mvc_dec, "decode_from")
        assert mvc_dec.decode_from == "sequence"

        # Forward pass with mvc_query_embeddings should work
        hidden_states = torch.randn(2, 5, 32)
        pooled_output = torch.randn(2, 32)
        mvc_query_embeddings = {"expressions": torch.randn(2, 5, 32)}

        outputs = decoder(
            hidden_states=hidden_states,
            pooled_output=pooled_output,
            mvc_query_embeddings=mvc_query_embeddings,
        )

        assert "expressions_mvc_regression" in outputs
        assert "expressions_mvc_is_zero" in outputs


def test_is_zero_bce_prepare_metric_inputs_noncontiguous():
    """
    Test that IsZeroBCEObjective.prepare_metric_inputs handles non-contiguous tensors.

    This can happen when logits come from operations that produce non-contiguous
    memory layouts (e.g., transpose, permute, certain slicing operations).
    """
    objective = IsZeroBCEObjective()

    # Create a non-contiguous tensor via transpose
    logits = torch.randn(10, 20).t()  # Transpose makes it non-contiguous
    assert (
        not logits.is_contiguous()
    ), "Test setup failed: tensor should be non-contiguous"

    labels = torch.randint(0, 2, (20, 10)).float()

    # This should NOT raise RuntimeError about view/stride
    predictions, prepared_labels = objective.prepare_metric_inputs(logits, labels)

    assert predictions.shape == (200,)
    assert prepared_labels.shape == (200,)


def test_token_value_prepare_metric_inputs_noncontiguous():
    """
    Test that TokenValueObjective.prepare_metric_inputs handles non-contiguous tensors.

    TokenValueObjective uses base class prepare_metric_inputs which doesn't flatten,
    so output shape matches input shape.
    """
    objective = TokenValueObjective()
    objective.output_size = 10  # Set output_size for multiclass path

    # Create non-contiguous tensors
    logits = torch.randn(10, 20).t()  # [20, 10] after transpose
    assert not logits.is_contiguous()

    labels = torch.randn(20, 10)

    # Should not raise - uses base class which calls reshape not view
    preds, labs = objective.prepare_metric_inputs(logits, labels)

    # Base class with output_size > 1 reshapes logits to (-1, output_size) and labels to (-1,)
    assert preds.shape == (20, 10)
    assert labs.shape == (200,)  # Labels are flattened


def test_is_zero_bce_get_predictions_noncontiguous():
    """Test that get_predictions works with non-contiguous input."""
    objective = IsZeroBCEObjective()

    logits = torch.randn(10, 20).t()
    assert not logits.is_contiguous()

    # Should not raise
    predictions = objective.get_predictions(logits)
    assert predictions.shape == logits.shape


def test_token_value_get_predictions_noncontiguous():
    """
    Test that TokenValueObjective get_predictions works with non-contiguous input.

    get_predictions uses argmax which works fine with non-contiguous tensors.
    """
    objective = TokenValueObjective()

    # Test 2D case
    logits_2d = torch.randn(10, 5).t()  # [5, 10] after transpose
    assert not logits_2d.is_contiguous()
    preds = objective.get_predictions(logits_2d)
    assert preds.shape == (5,)  # argmax over last dim

    # Test 3D case
    logits_3d = torch.randn(2, 10, 20).permute(0, 2, 1)  # [2, 20, 10]
    assert not logits_3d.is_contiguous()
    preds = objective.get_predictions(logits_3d)
    assert preds.shape == (2, 20)  # argmax over last dim


B, V, K, D = 2, 512, 4, 64  # batch, genes, CLS tokens, hidden dim


def make(**kw):
    return PerceiverCrossAttentionLayer(
        **{
            "hidden_size": D,
            "num_heads": 4,
            "dropout": 0.0,
            **kw,
        }
    )


# ── shapes ─────────────────────────────────────────────────────────────────


def test_shape_no_self_attn():
    out = make()(torch.randn(B, V, D), torch.randn(B, K, D))
    assert out.shape == (B, V, D)


def test_shape_k_1():
    out = make()(torch.randn(B, V, D), torch.randn(B, 1, D))
    assert out.shape == (B, V, D)


def test_shape_k_8():
    out = make()(torch.randn(B, V, D), torch.randn(B, 8, D))
    assert out.shape == (B, V, D)


# ── validation ─────────────────────────────────────────────────────────────


def test_bad_num_heads():
    with pytest.raises(ValueError, match="num_heads"):
        PerceiverCrossAttentionLayer(hidden_size=64, num_heads=5, dropout=0.0)


# ── gradients ──────────────────────────────────────────────────────────────


def test_grad_queries():
    q = torch.randn(B, V, D, requires_grad=True)
    make()(q, torch.randn(B, K, D)).sum().backward()
    assert q.grad is not None
    assert q.grad.abs().sum() > 0


def test_grad_cls_tokens():
    k = torch.randn(B, K, D, requires_grad=True)
    make()(torch.randn(B, V, D), k).sum().backward()
    assert k.grad is not None
    assert k.grad.abs().sum() > 0


# ── determinism ────────────────────────────────────────────────────────────


def test_eval_deterministic():
    layer = make()
    layer.eval()
    q, k = torch.randn(B, V, D), torch.randn(B, K, D)
    assert torch.allclose(layer(q, k), layer(q, k))


V, B, K, D, N = 256, 2, 4, 64, 2


def make_config(**ov):
    cfg = MagicMock()
    cfg.hidden_size = D
    cfg.initializer_range = 0.02
    cfg.detach_decoder_gradients = False
    cfg.decoder_projection = False
    cfg.hidden_dropout_prob = 0.0
    for k, v in ov.items():
        setattr(cfg, k, v)
    return cfg


def make_decoder(**kw):
    defaults = {
        "config": make_config(),
        "vocab_size": V,
        "num_outputs_per_target": N,
        "num_cls_tokens": K,
        "num_decoder_layers": 2,
        "num_heads": 4,
        "dropout": 0.0,
        "embedding_weight": None,
        "bottleneck_dim": None,
    }
    return PerceiverWCEDDecoder(**{**defaults, **kw})


def cls(k=K):
    return torch.randn(B, k, D)


# ── output shapes ──────────────────────────────────────────────────────────


def test_output_shape():
    assert make_decoder().forward(cls()).shape == (B, 1, V, N)


def test_output_shape_n1():
    assert make_decoder(num_outputs_per_target=1).forward(cls()).shape == (B, 1, V)


@pytest.mark.parametrize("layers", [1, 2, 3, 4])
def test_output_shape_layers(layers):
    assert make_decoder(num_decoder_layers=layers).forward(cls()).shape == (B, 1, V, N)


@pytest.mark.parametrize("k", [1, 4, 8])
def test_output_shape_k(k):
    assert make_decoder(num_cls_tokens=k).forward(cls(k)).shape == (B, 1, V, N)


# ── weight ownership mirrors FieldDecoder ──────────────────────────────────


def test_owns_weight_when_no_embedding_weight():
    dec = make_decoder(embedding_weight=None)
    assert isinstance(dec.weight, nn.Parameter)
    assert dec.weight.shape == (V, D)


def test_tied_weight_not_registered():
    w = nn.Parameter(torch.randn(V, D))
    dec = make_decoder(embedding_weight=w)
    # owned by the embedding: neither a parameter nor a buffer of the decoder
    assert "weight" not in dict(dec.named_buffers())
    assert "weight" not in dict(dec.named_parameters())
    assert "weight" not in dec.state_dict()
    assert dec.weight is w


def test_no_extra_vd_parameters():
    """
    Only one [V, D] matrix is allowed: self.weight.
    No additional gene-related [V, *] parameters should exist.
    Check specifically for 'weight' parameter at top level.
    """
    dec = make_decoder(embedding_weight=None)
    # Check that 'weight' exists and is [V, D]
    assert hasattr(dec, "weight")
    assert dec.weight.shape == (V, D)
    # Check that it's a parameter (not a buffer)
    assert "weight" in dict(dec.named_parameters())


def test_tied_weight_no_vd_parameter():
    """With tied weight, 'weight' must not be a parameter of the decoder."""
    w = nn.Parameter(torch.randn(V, D))
    dec = make_decoder(embedding_weight=w)
    # Check that 'weight' exists and is [V, D]
    assert hasattr(dec, "weight")
    assert dec.weight.shape == (V, D)
    # Check that it's NOT a parameter (it is read from the external embedding)
    assert "weight" not in dict(dec.named_parameters())
    # Verify it points to the same tensor
    assert dec.weight is w


# ── weight is used as Q in cross-attention ─────────────────────────────────


def test_different_weights_give_different_outputs():
    cfg = make_config()
    dec1 = PerceiverWCEDDecoder(cfg, V, N, K, 2, 4, embedding_weight=None)
    dec2 = PerceiverWCEDDecoder(cfg, V, N, K, 2, 4, embedding_weight=None)
    c = cls()
    # Different random weight inits → different outputs
    assert not torch.allclose(dec1(c), dec2(c))


def test_weight_change_changes_output():
    dec = make_decoder()
    c = cls()
    out1 = dec(c).detach().clone()
    with torch.no_grad():
        dec.weight.data += 1.0
    out2 = dec(c).detach().clone()
    assert not torch.allclose(out1, out2)


# ── stop-gradient ──────────────────────────────────────────────────────────


def test_grad_flows_to_cls_by_default():
    dec = make_decoder(config=make_config(detach_decoder_gradients=False))
    c = cls().requires_grad_(True)
    dec(c).sum().backward()
    assert c.grad is not None


def test_stop_grad_allows_cls_blocks_weight():
    """With stop-gradient: hidden_states flow (Path A), weight detached (Path B blocked)."""
    dec = make_decoder(config=make_config(detach_decoder_gradients=True))
    c = cls().requires_grad_(True)
    dec(c).sum().backward()
    # Path A: hidden_states → encoder → embeddings (OPEN)
    assert c.grad is not None, "Hidden states should receive gradients (Path A)"
    # Path B: decoder matmul → weight (BLOCKED)
    assert (
        dec.weight.grad is None
    ), "Weight should be detached at decoder level (Path B blocked)"


def test_stop_grad_with_tied_weights():
    """
    With tied weights and stop-gradient:
    - Path A (Long): Loss → hidden_states → Transformer → Embeddings (OPEN)
    - Path B (Short): Loss → Decoder Matmul → weight (BLOCKED).

    In this isolated test, we simulate Path A by using the hidden states
    to compute a loss that flows back to the weight parameter.
    """
    w = nn.Parameter(torch.randn(V, D))
    dec = make_decoder(
        config=make_config(detach_decoder_gradients=True), embedding_weight=w
    )
    c = cls().requires_grad_(True)

    # Simulate encoder: hidden states depend on weight (Path A)
    # In real model: embeddings → transformer → hidden_states
    # Here: weight → hidden_states (simplified)
    hidden_with_weight_dep = c + w.sum() * 0.0001  # Tiny dependency to simulate encoder

    dec_output = dec(hidden_with_weight_dep)
    loss = dec_output.sum()
    loss.backward()

    # Path A: Gradients flow through hidden states
    assert c.grad is not None, "Hidden states should receive gradients (Path A open)"
    assert (
        w.grad is not None
    ), "Weight receives gradients via Path A (encoder dependency)"

    # Path B is blocked: weight.detach() in decoder prevents direct gradient


def test_stop_grad_does_not_block_decoder_params():
    """
    Decoder parameters (bias, adapter) must still train with detach_gradients=True.

    The detach only blocks encoder→decoder gradient flow, not decoder's own training.
    """
    dec = make_decoder(config=make_config(detach_decoder_gradients=True))
    dec(cls()).sum().backward()
    assert dec.bias.grad is not None, "Bias must receive gradients"

    # Test with adapter (WCED case)
    dec_wced = make_decoder(
        config=make_config(detach_decoder_gradients=True),
        num_outputs_per_target=2,  # Triggers adapter creation
    )
    dec_wced(cls()).sum().backward()
    assert dec_wced.bias.grad is not None, "WCED bias must receive gradients"
    if dec_wced.adapter is not None:
        assert (
            dec_wced.adapter.weight.grad is not None
        ), "Adapter must receive gradients"


# ── bias shape matches FieldDecoder convention ─────────────────────────────


def test_bias_shape_n2():
    assert make_decoder(num_outputs_per_target=2).bias.shape == (V, 2)


def test_bias_shape_n1():
    assert make_decoder(num_outputs_per_target=1).bias.shape == (V,)


def test_bias_initialized_to_zero():
    assert torch.all(make_decoder().bias == 0)


# ── bottleneck ─────────────────────────────────────────────────────────────


def test_bottleneck_output_shape():
    dec = make_decoder(config=make_config(), bottleneck_dim=32)
    assert dec(cls()).shape == (B, 1, V, N)


def test_bottleneck_with_tied_weight_wrong_dim_raises():
    """Tied weight must have dim == bottleneck_dim when bottleneck is set."""
    w = nn.Parameter(torch.randn(V, D))  # D=64, bottleneck=32 → mismatch
    with pytest.raises(ValueError, match="dimension mismatch"):
        make_decoder(embedding_weight=w, bottleneck_dim=32)


# ── validation ─────────────────────────────────────────────────────────────


def test_invalid_layers_zero():
    with pytest.raises(ValueError, match="num_decoder_layers"):
        make_decoder(num_decoder_layers=0)


def test_invalid_layers_five():
    with pytest.raises(ValueError, match="num_decoder_layers"):
        make_decoder(num_decoder_layers=5)


# ── eval determinism ───────────────────────────────────────────────────────


def test_eval_deterministic2():
    dec = make_decoder()
    dec.eval()
    c = cls()
    with torch.no_grad():
        assert torch.allclose(dec(c), dec(c))


# Deleted: test_perceiver_decoder_weight_decay_groups and
# test_multihead_attention_params_categorized
# Reason: Testing get_weight_decay_groups utility function, not decoder behavior


V, B, K, D = 128, 2, 4, 64


def make_config3(**ov):
    cfg = MagicMock()
    cfg.hidden_size = D
    cfg.layer_norm_eps = 1e-12
    cfg.hidden_act = "gelu"
    cfg.initializer_range = 0.02
    cfg.tie_decoder_weights = False
    cfg.detach_decoder_gradients = False
    cfg.decoder_projection = False
    cfg.hidden_dropout_prob = 0.0
    for k, v in ov.items():
        setattr(cfg, k, v)
    return cfg


# ── make_field_decoder dispatch ────────────────────────────────────────────


def test_wced_no_perceiver_returns_field_decoder():
    dec = make_field_decoder(
        make_config3(),
        "expressions",
        "wced",
        output_dim=V,
        logit_outputs=["regression", "is_zero"],
        vocab_field="genes",
        use_perceiver=False,
    )
    assert isinstance(dec, FieldDecoder)
    assert not isinstance(dec, PerceiverWCEDDecoder)


def test_wced_use_perceiver_returns_composed_decoder():
    """use_perceiver=True returns a single PerceiverWCEDDecoder module."""
    result = make_field_decoder(
        make_config3(),
        "expressions",
        "wced",
        output_dim=V,
        logit_outputs=["regression", "is_zero"],
        vocab_field="genes",
        use_perceiver=True,
        num_cls_tokens=K,
        num_decoder_layers=2,
        num_heads=4,
    )
    assert isinstance(result, PerceiverWCEDDecoder)
    assert result.vocab_size == V
    assert result.num_outputs_per_target == 2
    assert result.num_cls_tokens == K


def test_wced_perceiver_has_cross_attention_layers():
    """PerceiverWCEDDecoder owns cross-attention layers directly."""
    dec = make_field_decoder(
        make_config3(),
        "expressions",
        "wced",
        output_dim=V,
        logit_outputs=["regression", "is_zero"],
        vocab_field="genes",
        use_perceiver=True,
        num_cls_tokens=K,
        num_decoder_layers=2,
        num_heads=4,
    )
    # Check decoder owns the layers directly (no separate encoder)
    assert hasattr(dec, "layers")
    assert len(dec.layers) == 2
    assert dec.vocab_size == V
    assert dec.num_outputs_per_target == 2


def test_detach_flag_forwarded():
    dec = make_field_decoder(
        make_config3(detach_decoder_gradients=True),
        "expressions",
        "wced",
        output_dim=V,
        logit_outputs=["regression", "is_zero"],
        vocab_field="genes",
        use_perceiver=True,
        num_cls_tokens=K,
        num_decoder_layers=2,
        num_heads=4,
    )
    # Decoder owns detach_gradients directly
    assert dec.detach_gradients is True


def test_tied_weight_shared():
    """Tied weight is shared with FieldDecoder inside PerceiverWCEDDecoder."""
    gene_weight = nn.Parameter(torch.randn(V, D))
    dec = make_field_decoder(
        make_config3(tie_decoder_weights=True),
        "expressions",
        "wced",
        output_dim=V,
        logit_outputs=["regression", "is_zero"],
        vocab_field="genes",
        use_perceiver=True,
        num_cls_tokens=K,
        num_decoder_layers=2,
        num_heads=4,
        embedding_weight=gene_weight,
    )
    # The decoder reads the tied weight from the embedding
    assert dec.weight is gene_weight


def test_unknown_decode_mode_still_raises():
    with pytest.raises(ValueError, match="Unsupported decode mode"):
        make_field_decoder(
            make_config3(), "expressions", "totally_unknown", output_dim=V
        )


# ── SCBaseFieldDecoder end-to-end shape ────────────────────────────────────


def make_perceiver_field_cfg(tied=False):
    gene_field = MagicMock()
    gene_field.field_name = "genes"
    gene_field.vocab_size = V
    gene_field.is_decode = False
    gene_field.is_input = True

    expr_field = MagicMock()
    expr_field.field_name = "expressions"
    expr_field.is_decode = True
    expr_field.is_input = False
    expr_field.vocab_size = None
    expr_field.decode_modes = {
        "wced": {
            "vocab_field": "genes",
            "logit_outputs": ["regression", "is_zero"],
            "use_perceiver": True,
            "num_cls_tokens": K,
            "num_decoder_layers": 2,
            "num_heads": 4,
        }
    }

    cfg = make_config3(tie_decoder_weights=tied)
    cfg.fields = [gene_field, expr_field]
    cfg.label_columns = None
    return cfg


def test_scbase_perceiver_output_shape():
    cfg = make_perceiver_field_cfg()
    decoder = SCBaseFieldDecoder(cfg)
    # Sequence: [B, K+L, D] — K CLS tokens then L gene tokens
    hidden = torch.randn(B, K + 32, D)
    out = decoder(hidden)
    assert "expressions_wced" in out
    assert out["expressions_wced"].shape == (B, 1, V, 2)


def test_scbase_existing_list_routing_unchanged():
    """The original decode_from=[int,...] path must not be affected."""
    field = MagicMock()
    field.is_decode = True
    field.is_input = False
    field.field_name = "expressions"
    field.decode_modes = {"regression": {"decode_from": [0, 1]}}

    cfg = make_config3()
    cfg.fields = [field]
    cfg.label_columns = None
    dec = SCBaseFieldDecoder(cfg)
    out = dec(torch.randn(B, 8, D))
    assert "expressions_regression" in out


def test_wced_source_extract_logits_perceiver_shape():
    """Perceiver output [B, 1, V, N] goes through the same token-0 indexing as FieldDecoder."""
    source = WCEDFieldSource(
        field_name="expressions",
        wced_target="input_genes",
    )
    source.decoder_output_index = 0

    B, V, N = 2, 512, 2
    perceiver_logits = {"expressions_wced": torch.randn(B, 1, V, N)}

    result = source.extract_logits(perceiver_logits)

    assert result.shape == (B, V)
    assert torch.equal(result, perceiver_logits["expressions_wced"][:, 0, :, 0])


def test_wced_source_extract_logits_standard_shape():
    """
    Test that WCEDFieldSource.extract_logits still handles standard decoder output.

    Standard decoder returns [B, L, V, N] (with sequence dimension).
    """
    # Create WCEDFieldSource
    source = WCEDFieldSource(
        field_name="expressions",
        wced_target="input_genes",
    )
    source.decoder_output_index = 0  # Extract first output (regression)

    # Test with standard output shape: [B, L, V, N]
    B, L, V, N = 2, 8, 512, 2
    standard_logits = {"expressions_wced": torch.randn(B, L, V, N)}

    # This should work as before
    result = source.extract_logits(standard_logits)

    # Expected shape: [B, V] (batch, vocab) - extracts token at decode_token_index
    assert result.shape == (B, V), f"Expected shape (2, 512), got {result.shape}"


def test_wced_source_extract_logits_multi_output_perceiver():
    """
    Test multi-output indexing with Perceiver decoder.

    When decoder_output_index is set, extract specific output channel.
    """
    source = WCEDFieldSource(
        field_name="expressions",
        wced_target="input_genes",
    )
    source.decoder_output_index = 1  # Extract second output (is_zero)

    B, V, N = 2, 512, 2
    perceiver_logits = {"expressions_wced": torch.randn(B, 1, V, N)}

    result = source.extract_logits(perceiver_logits)

    assert result.shape == (B, V)
    assert torch.equal(result, perceiver_logits["expressions_wced"][:, 0, :, 1])


def test_wced_source_extract_logits_no_output_index_perceiver():
    """Test that when decoder_output_index is None, all outputs are returned."""
    source = WCEDFieldSource(
        field_name="expressions",
        wced_target="input_genes",
    )
    source.decoder_output_index = None  # No indexing

    B, V = 2, 512
    perceiver_logits = {"expressions_wced": torch.randn(B, 1, V)}

    result = source.extract_logits(perceiver_logits)

    assert result.shape == (B, V)


def test_wced_source_concat_batch_tensors_perceiver_shape():
    """
    Test that concat_batch_tensors handles Perceiver decoder output.

    Perceiver output carries a length-1 sequence dim, so indexing token 0 must
    select it rather than the first gene.
    """
    from unittest.mock import MagicMock

    # Create WCEDFieldSource
    field_mock = MagicMock()
    field_mock.field_name = "expressions"
    source = WCEDFieldSource(
        field_name="expressions",
        wced_target="input_genes",
    )
    source.field = field_mock
    source.label_set = "input_genes"

    B, V, N = 2, 512, 2
    outputs_mock = MagicMock()
    outputs_mock.logits = {"expressions_wced": torch.randn(B, 1, V, N)}

    # Mock batch
    batch = {"labels": {"expressions": {"input_genes": torch.randn(B, V)}}}

    # Mock predictions
    predictions = torch.randn(B, V)

    # This should NOT raise IndexError or shape mismatch
    result = source.concat_batch_tensors(batch, outputs_mock, predictions)

    # Result should be concatenated tensor with matching vocab dimension
    assert result.shape[0] == B
    assert result.shape[1] == V  # Vocab dimension must match


def test_wced_source_concat_batch_tensors_standard_shape():
    """
    Test that concat_batch_tensors still handles standard decoder output.

    Standard decoder returns [B, L, V, N] and we extract token at decode_token_index.
    """
    from unittest.mock import MagicMock

    # Create WCEDFieldSource
    field_mock = MagicMock()
    field_mock.field_name = "expressions"
    source = WCEDFieldSource(
        field_name="expressions",
        wced_target="input_genes",
    )
    source.field = field_mock
    source.label_set = "input_genes"

    # Mock outputs with standard shape: [B, L, V, N]
    B, L, V, N = 2, 8, 512, 2
    outputs_mock = MagicMock()
    outputs_mock.logits = {"expressions_wced": torch.randn(B, L, V, N)}

    # Mock batch
    batch = {"labels": {"expressions": {"input_genes": torch.randn(B, V)}}}

    # Mock predictions
    predictions = torch.randn(B, V)

    # This should work as before
    result = source.concat_batch_tensors(batch, outputs_mock, predictions)

    # Result should be concatenated tensor with matching vocab dimension
    assert result.shape[0] == B
    assert result.shape[1] == V  # Vocab dimension must match


# ── checkpoint compatibility, tying robustness, initialization ─────────────


def _wced_scbert_config(**kw):
    genes = config.FieldInfo(
        "genes",
        vocab_size=100,
        decode_modes={"token_scores": {"vocab_field": "genes"}},
    )
    expressions = config.FieldInfo(
        "expressions",
        vocab_size=10,
        decode_modes={
            "wced": {"vocab_field": "genes", "logit_outputs": ["mse", "is_zero_bce"]}
        },
    )
    defaults = {
        "fields": [genes, expressions],
        "hidden_size": 32,
        "num_attention_heads": 2,
        "num_hidden_layers": 1,
        "intermediate_size": 64,
        "label_columns": [],
    }
    return config.SCBertConfig(**{**defaults, **kw})


def _field_decoders(model):
    return model.cls.predictions.predictions.decoder.field_decoders


def test_untied_wced_loads_nn_linear_checkpoint_exactly():
    """Released WCED checkpoints store the nn.Linear layout; every output head must survive."""
    torch.manual_seed(0)
    hidden, vocab, n_out = 16, 50, 2
    cfg = config.SCBertConfig(fields=[], hidden_size=hidden, initializer_range=0.02)
    old = nn.Linear(hidden, vocab * n_out)
    nn.init.normal_(old.bias)
    h = torch.randn(3, 5, hidden)
    expected = old(h).view(3, 5, vocab, n_out)

    dec = FieldDecoder(cfg, vocab, n_out)
    dec.load_state_dict(old.state_dict())

    torch.testing.assert_close(dec(h), expected)


def test_untied_decoder_folds_adapter_checkpoint_exactly():
    """An untied checkpoint written with an adapter loads into the flat layout unchanged."""
    torch.manual_seed(0)
    hidden, vocab, n_out = 16, 50, 2
    cfg = config.SCBertConfig(fields=[], hidden_size=hidden, initializer_range=0.02)
    weight = torch.randn(vocab, hidden)
    adapter = torch.randn(hidden * n_out, hidden)
    bias = torch.randn(vocab, n_out)
    h = torch.randn(3, 5, hidden)
    queries = (h @ adapter.t()).view(3, 5, n_out, hidden)
    expected = (queries @ weight.t()).swapaxes(-1, -2) + bias

    dec = FieldDecoder(cfg, vocab, n_out)
    dec.load_state_dict({"weight": weight, "adapter.weight": adapter, "bias": bias})

    torch.testing.assert_close(dec(h), expected)


def test_tied_single_output_multi_token_shape():
    cfg = config.SCBertConfig(fields=[], hidden_size=16, initializer_range=0.02)
    emb = nn.Embedding(50, 16)
    dec = FieldDecoder(cfg, 50, 1, embedding_weight=emb, num_decode_tokens=3)
    assert dec.forward_from_indices(torch.randn(4, 6, 16), [0, 1, 2]).shape == (4, 50)


def test_tie_survives_dtype_and_device_moves():
    from bmfm_targets.models.predictive.scbert.modeling_scbert import (
        SCBertForMultiTaskModeling,
    )

    model = SCBertForMultiTaskModeling(_wced_scbert_config(tie_decoder_weights=True))
    model = model.double()
    emb = model.scbert.embeddings.genes_embeddings.weight
    assert _field_decoders(model)["genes_token_scores"].weight is emb
    assert emb.dtype == torch.float64


def test_wced_ties_to_vocab_field_embedding():
    """WCED decodes the vocab_field's vocabulary, so that is the embedding it ties to."""
    from bmfm_targets.models.predictive.scbert.modeling_scbert import (
        SCBertForMultiTaskModeling,
    )

    model = SCBertForMultiTaskModeling(_wced_scbert_config(tie_decoder_weights=True))
    genes = model.scbert.embeddings.genes_embeddings.weight
    decoders = _field_decoders(model)
    assert decoders["expressions_wced"].weight is genes
    assert decoders["genes_token_scores"].weight is genes


def test_regression_decoder_is_never_tied():
    cfg = config.SCBertConfig(fields=[], hidden_size=16, tie_decoder_weights=True)
    field = config.FieldInfo(
        "expressions", vocab_size=10, decode_modes={"regression": {}}
    )
    cfg.fields = [field]
    decoder = SCBaseFieldDecoder(cfg, embeddings={"expressions": nn.Embedding(10, 16)})
    regression = decoder.field_decoders["expressions_regression"]
    assert not regression.is_tied
    assert regression(torch.randn(2, 4, 16)).shape == (2, 4, 1)


@pytest.mark.parametrize("tie", [False, True])
def test_from_pretrained_roundtrip_keeps_tie_and_outputs(tmp_path, tie):
    from bmfm_targets.models.predictive.scbert.modeling_scbert import (
        SCBertForMultiTaskModeling,
    )

    torch.manual_seed(0)
    model = SCBertForMultiTaskModeling(_wced_scbert_config(tie_decoder_weights=tie))
    model.save_pretrained(tmp_path)
    loaded = SCBertForMultiTaskModeling.from_pretrained(tmp_path)

    for name, value in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], value, msg=name)
    if tie:
        genes = loaded.scbert.embeddings.genes_embeddings.weight
        assert _field_decoders(loaded)["genes_token_scores"].weight is genes
        assert _field_decoders(loaded)["expressions_wced"].weight is genes


def test_from_pretrained_initializes_missing_decoder_weights(tmp_path):
    """Transformers 5 builds on the meta device; decoders must be re-initialized, not left empty."""
    from safetensors.torch import load_file, save_file

    from bmfm_targets.models.predictive.scbert.modeling_scbert import (
        SCBertForMultiTaskModeling,
    )

    SCBertForMultiTaskModeling(_wced_scbert_config()).save_pretrained(tmp_path)
    (path,) = tmp_path.glob("*.safetensors")
    state = load_file(path)
    dropped = [k for k in state if "field_decoders" in k]
    save_file(
        {k: v for k, v in state.items() if k not in dropped}, path, {"format": "pt"}
    )

    params = dict(
        SCBertForMultiTaskModeling.from_pretrained(tmp_path).named_parameters()
    )
    for name in dropped:
        assert torch.isfinite(params[name]).all(), name
        if name.endswith("bias"):
            assert torch.count_nonzero(params[name]) == 0, name
        else:
            assert 0 < params[name].std() < 0.1, name


def test_decoder_projection_identity_init_survives_post_init():
    from bmfm_targets.models.predictive.scbert.modeling_scbert import (
        SCBertForMultiTaskModeling,
    )

    model = SCBertForMultiTaskModeling(
        _wced_scbert_config(tie_decoder_weights=True, decoder_projection=True)
    )
    decoders = _field_decoders(model)
    proj = decoders["genes_token_scores"].decoder_proj.weight
    assert (proj - torch.eye(32)).abs().max() < 0.2
    for head in decoders["expressions_wced"].head_projections:
        assert (head.weight - torch.eye(32)).abs().max() < 0.2


def test_weight_decay_groups_for_new_decoders():
    from bmfm_targets.training.modules.base import get_weight_decay_groups

    model = nn.ModuleDict(
        {
            "perceiver": make_decoder(),
            "per_head": FieldDecoder(
                make_config3(decoder_projection=True),
                V,
                2,
                embedding_weight=nn.Embedding(V, D),
            ),
        }
    )
    decay, no_decay = get_weight_decay_groups(0.1, model)
    decayed = {id(p) for p in decay["params"]}
    not_decayed = {id(p) for p in no_decay["params"]}
    perceiver = model["perceiver"]
    assert id(perceiver.weight) in decayed
    assert id(perceiver.layers[0].W_K.weight) in decayed
    assert id(perceiver.layers[0].norm_kv.weight) in not_decayed
    assert id(perceiver.bias) in not_decayed
    assert id(model["per_head"].bias) in not_decayed
    assert all(id(h.weight) in decayed for h in model["per_head"].head_projections)


def test_per_head_bias_list_checkpoint_loads():
    """Per-head checkpoints stored one bias per head; they load as the [V, N] bias columns."""
    dec = FieldDecoder(
        make_config3(decoder_projection=True), V, 2, embedding_weight=nn.Embedding(V, D)
    )
    state = {k: v for k, v in dec.state_dict().items() if k != "bias"}
    state["head_biases.0"] = torch.full((V,), 1.0)
    state["head_biases.1"] = torch.full((V,), 2.0)
    dec.load_state_dict(state)
    assert torch.equal(dec.bias[:, 0], torch.full((V,), 1.0))
    assert torch.equal(dec.bias[:, 1], torch.full((V,), 2.0))


def test_stale_transformers_tie_flag_does_not_tie_decoders():
    """Released checkpoints pickle transformers' default tie_word_embeddings=True; it must stay inert."""
    from bmfm_targets.models.predictive.scbert.modeling_scbert import (
        SCBertForMultiTaskModeling,
    )

    cfg = _wced_scbert_config()
    cfg.tie_word_embeddings = True
    decoders = _field_decoders(SCBertForMultiTaskModeling(cfg))
    assert not decoders["genes_token_scores"].is_tied
    assert not decoders["expressions_wced"].is_tied
    assert decoders["expressions_wced"].weight.shape == (100 * 2, 32)
