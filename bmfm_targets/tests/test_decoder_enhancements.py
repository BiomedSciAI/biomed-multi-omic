"""
Tests for the optional decoder features: weight tying, stop-gradient, decoder
projection, decode_from routing, bottleneck, the Perceiver WCED decoder, SwiGLU head,
and the checkpoint/initialization behaviour that keeps the defaults unchanged.

Every routing option is pushed through WCEDFieldSource.extract_logits, the indexing
the WCED loss and metrics use, not just checked for shape.
"""
import logging
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from bmfm_targets.config import model_config as config
from bmfm_targets.config import tokenization_config
from bmfm_targets.models.predictive.layers import (
    FieldDecoder,
    PerceiverWCEDDecoder,
    SCBaseFieldDecoder,
    SCPredictionHeadTransform,
    get_embeddings_from_outputs,
)
from bmfm_targets.training.losses.objectives import (
    IsZeroBCEObjective,
    TokenValueObjective,
)
from bmfm_targets.training.losses.sources import WCEDFieldSource

B, L, V, D = 2, 12, 50, 32  # batch, sequence length, vocab, hidden


def make_config(fields=(), **kw):
    return config.SCBertConfig(
        fields=list(fields),
        hidden_size=D,
        num_attention_heads=4,
        num_hidden_layers=1,
        intermediate_size=64,
        label_columns=[],
        **kw,
    )


def wced_fields(**mode):
    genes = tokenization_config.FieldInfo(
        "genes", vocab_size=V, decode_modes={"token_scores": {}}
    )
    expressions = tokenization_config.FieldInfo(
        "expressions",
        vocab_size=10,
        decode_modes={
            "wced": {
                "vocab_field": "genes",
                "logit_outputs": ["mse", "is_zero_bce"],
                **mode,
            }
        },
    )
    return [genes, expressions]


def wced_decoder(tie=False, **mode):
    cfg = make_config(wced_fields(**mode), tie_decoder_weights=tie)
    embeddings = {"genes": nn.Embedding(V, D)} if tie else None
    return SCBaseFieldDecoder(cfg, embeddings=embeddings), embeddings


def wced_loss_logits(logits, output_index=0):
    """What the WCED loss sees: WCEDFieldSource's own indexing."""
    source = WCEDFieldSource(field_name="expressions", wced_target="input_genes")
    source.decoder_output_index = output_index
    return source.extract_logits(logits)


def scbert_multitask(**kw):
    from bmfm_targets.models.predictive.scbert.modeling_scbert import (
        SCBertForMultiTaskModeling,
    )

    return SCBertForMultiTaskModeling(make_config(wced_fields(), **kw))


def field_decoders(model):
    return model.cls.predictions.predictions.decoder.field_decoders


# ── decode_from routing ─────────────────────────────────────────────────────


@pytest.mark.parametrize("tie", [False, True])
@pytest.mark.parametrize("decode_from", ["sequence", 0, 3, [0, 1], [0, 2, 5]])
def test_wced_routing_reaches_the_loss(tie, decode_from):
    decoder, _ = wced_decoder(tie=tie, decode_from=decode_from)
    logits = decoder(torch.randn(B, L, D))
    length = L if decode_from == "sequence" else 1
    assert logits["expressions_wced"].shape == (B, length, V, 2)
    for output_index in (0, 1):
        assert wced_loss_logits(logits, output_index).shape == (B, V)


def test_decode_from_zero_matches_sequence_at_token_zero():
    """The memory-saving `decode_from: 0` must give the loss exactly what `sequence` did."""
    torch.manual_seed(0)
    sequence, _ = wced_decoder()
    single, _ = wced_decoder(decode_from=0)
    single.load_state_dict(sequence.state_dict())
    h = torch.randn(B, L, D)
    for n in (0, 1):
        torch.testing.assert_close(
            wced_loss_logits(single(h), n), wced_loss_logits(sequence(h), n)
        )


def test_list_decode_from_with_bottleneck_compresses_each_token():
    decoder, _ = wced_decoder(decode_from=[0, 2, 5], bottleneck_dim=16)
    wced = decoder.field_decoders["expressions_wced"]
    assert wced.weight.shape == (V * 2, 16 * 3)
    h = torch.randn(B, L, D)
    tokens = wced.bottleneck_proj(h[:, [0, 2, 5]]).reshape(B, 1, -1)
    expected = (tokens @ wced.weight.t() + wced.bias).view(B, 1, V, 2)
    torch.testing.assert_close(decoder(h)["expressions_wced"], expected)


def test_per_head_projection_rejects_a_list_decode_from():
    cfg = make_config(
        wced_fields(decode_from=[0, 1]),
        tie_decoder_weights=True,
        decoder_projection=True,
    )
    with pytest.raises(ValueError, match="int decode_from"):
        SCBaseFieldDecoder(cfg, embeddings={"genes": nn.Embedding(V, D)})


def test_pooled_and_list_routing_for_regression():
    field = tokenization_config.FieldInfo(
        "expressions",
        vocab_size=10,
        decode_modes={"regression": {"decode_from": [0, 1]}, "is_zero": {}},
    )
    out = SCBaseFieldDecoder(make_config([field]))(torch.randn(B, L, D))
    assert out["expressions_regression"].shape == (B, 1, 1)
    assert out["expressions_is_zero"].shape == (B, L, 1)


# ── Perceiver WCED decoder ──────────────────────────────────────────────────

K = 4
PERCEIVER = {"use_perceiver": True, "num_cls_tokens": K, "num_heads": 4}


@pytest.mark.parametrize("tie", [False, True])
def test_perceiver_reaches_the_loss_and_reads_only_its_cls_tokens(tie):
    torch.manual_seed(0)
    decoder, _ = wced_decoder(tie=tie, **PERCEIVER)
    assert isinstance(decoder.field_decoders["expressions_wced"], PerceiverWCEDDecoder)
    h = torch.randn(B, L, D)
    out = decoder(h)["expressions_wced"]
    assert out.shape == (B, 1, V, 2)
    assert wced_loss_logits({"expressions_wced": out}, 1).shape == (B, V)

    # random, not constant, perturbations: the LayerNorm on the CLS tokens removes offsets
    later = h.clone()
    later[:, K:] = torch.randn(B, L - K, D)
    torch.testing.assert_close(decoder(later)["expressions_wced"], out)
    last_cls = h.clone()
    last_cls[:, K - 1] = torch.randn(B, D)
    assert (decoder(last_cls)["expressions_wced"] - out).abs().max() > 1e-4


@pytest.mark.parametrize("decode_from", [0, [0, 1], "pooled"])
def test_perceiver_rejects_decode_from(decode_from):
    with pytest.raises(ValueError, match="do not also set decode_from"):
        wced_decoder(decode_from=decode_from, **PERCEIVER)


def test_perceiver_rejects_a_sequence_shorter_than_its_cls_tokens():
    decoder, _ = wced_decoder(**PERCEIVER)
    with pytest.raises(ValueError, match="leading CLS positions"):
        decoder(torch.randn(B, K - 1, D))


def test_perceiver_single_output_and_argument_checks():
    cfg = make_config()
    assert PerceiverWCEDDecoder(cfg, V, 1, num_heads=4)(torch.randn(B, L, D)).shape == (
        B,
        1,
        V,
    )
    with pytest.raises(ValueError, match="must divide"):
        PerceiverWCEDDecoder(cfg, V, 2, num_heads=5)
    with pytest.raises(ValueError, match="between 1 and 4"):
        PerceiverWCEDDecoder(cfg, V, 2, num_decoder_layers=5)


# ── weight tying ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("arch", ["scbert", "llama"])
def test_multitask_models_tie_token_scores_and_wced_to_genes(arch):
    if arch == "llama":
        from bmfm_targets.models.predictive.llama.config import (
            LlamaForMultiTaskConfig,
        )
        from bmfm_targets.models.predictive.llama.model import LlamaForMultiTaskModel

        cfg = LlamaForMultiTaskConfig(
            fields=wced_fields(),
            label_columns=[],
            hidden_size=D,
            num_attention_heads=4,
            num_hidden_layers=1,
            intermediate_size=64,
            attention="torch",
            tie_decoder_weights=True,
        )
        model = LlamaForMultiTaskModel(cfg)
        genes = model.core.encoder.embeddings.genes_embeddings.weight
    else:
        model = scbert_multitask(tie_decoder_weights=True)
        genes = model.scbert.embeddings.genes_embeddings.weight
    decoders = field_decoders(model)
    assert decoders["genes_token_scores"].weight is genes
    assert decoders["expressions_wced"].weight is genes
    assert not any(p is genes for n, p in decoders.named_parameters())


def test_regression_decoder_is_never_tied():
    field = tokenization_config.FieldInfo(
        "expressions", vocab_size=10, decode_modes={"regression": {}}
    )
    decoder = SCBaseFieldDecoder(
        make_config([field], tie_decoder_weights=True),
        embeddings={"expressions": nn.Embedding(10, D)},
    )
    assert not decoder.field_decoders["expressions_regression"].is_tied


def test_requested_tie_that_cannot_happen_warns(caplog):
    with caplog.at_level(logging.WARNING):
        cfg = make_config(wced_fields(), tie_decoder_weights=True)
        decoder = SCBaseFieldDecoder(cfg, embeddings=None)  # e.g. an MLM-only model
    assert not decoder.field_decoders["expressions_wced"].is_tied
    assert "is NOT tied" in caplog.text


def test_stale_transformers_tie_flag_does_not_tie_decoders():
    """Released checkpoints pickle transformers' default tie_word_embeddings=True."""
    from bmfm_targets.models.predictive.scbert.modeling_scbert import (
        SCBertForMultiTaskModeling,
    )

    cfg = make_config(wced_fields())
    cfg.tie_word_embeddings = True
    decoders = field_decoders(SCBertForMultiTaskModeling(cfg))
    assert not decoders["genes_token_scores"].is_tied
    assert decoders["expressions_wced"].weight.shape == (V * 2, D)


def test_tie_survives_dtype_moves():
    model = scbert_multitask(tie_decoder_weights=True).double()
    genes = model.scbert.embeddings.genes_embeddings.weight
    assert field_decoders(model)["expressions_wced"].weight is genes
    assert genes.dtype == torch.float64


def test_tied_width_must_match_bottleneck():
    with pytest.raises(ValueError, match="cannot be combined with bottleneck_dim"):
        wced_decoder(tie=True, bottleneck_dim=16)


@pytest.mark.parametrize("perceiver", [False, True])
def test_stop_gradient_blocks_only_the_direct_embedding_path(perceiver):
    mode = PERCEIVER if perceiver else {}
    cfg = make_config(
        wced_fields(**mode), tie_decoder_weights=True, detach_decoder_gradients=True
    )
    embeddings = {"genes": nn.Embedding(V, D)}
    decoder = SCBaseFieldDecoder(cfg, embeddings=embeddings)
    h = torch.randn(B, L, D, requires_grad=True)
    decoder(h)["expressions_wced"].sum().backward()
    assert embeddings["genes"].weight.grad is None
    assert h.grad.abs().sum() > 0


# ── decoder projection ──────────────────────────────────────────────────────


def test_decoder_projection_starts_near_identity_and_learns():
    model = scbert_multitask(tie_decoder_weights=True, decoder_projection=True)
    decoders = field_decoders(model)
    projections = [
        decoders["genes_token_scores"].decoder_proj,
        *decoders["expressions_wced"].head_projections,
    ]
    for proj in projections:
        assert (proj.weight - torch.eye(D)).abs().max() < 0.2
    before = [p.weight.detach().clone() for p in projections]

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    ids = torch.stack([torch.randint(5, V, (B, L)), torch.randint(5, 10, (B, L))], 1)
    model(input_ids=ids, attention_mask=torch.ones(B, L)).logits[
        "expressions_wced"
    ].sum().backward()
    optimizer.step()
    wced_heads = decoders["expressions_wced"].head_projections
    assert all(not torch.equal(p.weight, w) for p, w in zip(wced_heads, before[1:]))


def test_weight_decay_groups_for_new_decoders():
    from bmfm_targets.training.modules.base import get_weight_decay_groups

    emb = nn.Embedding(V, D)
    cfg = make_config(decoder_projection=True)
    model = nn.ModuleDict(
        {
            "emb": emb,
            "perceiver": PerceiverWCEDDecoder(cfg, V, 2, num_heads=4),
            "untied": FieldDecoder(cfg, V, 2),
            "per_head": FieldDecoder(cfg, V, 2, embedding_weight=emb),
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
    assert id(model["untied"].weight) in decayed
    # decay would pull a near-identity projection toward zero
    assert all(id(h.weight) in not_decayed for h in model["per_head"].head_projections)


# ── defaults unchanged: init, checkpoints ───────────────────────────────────


def test_untied_decoder_initializes_exactly_like_the_nn_linear_it_replaced():
    """Llama has no _init_weights, so its decoders keep this construction-time init."""
    torch.manual_seed(0)
    reference = nn.Linear(D, V * 2)
    after_reference = torch.rand(3)
    torch.manual_seed(0)
    decoder = FieldDecoder(make_config(), V, 2)
    assert torch.equal(decoder.weight, reference.weight)
    assert torch.equal(torch.rand(3), after_reference)  # same RNG draws consumed
    assert torch.count_nonzero(decoder.bias) == 0


def test_untied_wced_loads_nn_linear_checkpoint_exactly():
    """Released WCED checkpoints store the nn.Linear layout; every output head must survive."""
    old = nn.Linear(D, V * 2)
    nn.init.normal_(old.bias)
    h = torch.randn(3, 5, D)
    decoder = FieldDecoder(make_config(), V, 2)
    decoder.load_state_dict(old.state_dict())
    torch.testing.assert_close(decoder(h), old(h).view(3, 5, V, 2))


def test_untied_decoder_folds_adapter_checkpoint_exactly():
    """An untied pre-release checkpoint written with an adapter loads into the flat layout."""
    # float64: the fold is exact, float32 only adds reassociation error
    weight, adapter, bias = (
        torch.randn(*s, dtype=torch.float64) for s in ((V, D), (D * 2, D), (V, 2))
    )
    h = torch.randn(3, 5, D, dtype=torch.float64)
    queries = (h @ adapter.t()).view(3, 5, 2, D)
    expected = (queries @ weight.t()).swapaxes(-1, -2) + bias
    decoder = FieldDecoder(make_config(), V, 2).double()
    decoder.load_state_dict({"weight": weight, "adapter.weight": adapter, "bias": bias})
    torch.testing.assert_close(decoder(h), expected)


def test_per_head_bias_list_checkpoint_loads():
    """Pre-release per-head checkpoints stored one bias per head: the [V, N] bias columns."""
    decoder = FieldDecoder(
        make_config(decoder_projection=True), V, 2, embedding_weight=nn.Embedding(V, D)
    )
    state = {k: v for k, v in decoder.state_dict().items() if k != "bias"}
    state["head_biases.0"], state["head_biases.1"] = torch.ones(V), torch.full(
        (V,), 2.0
    )
    decoder.load_state_dict(state)
    assert torch.equal(
        decoder.bias, torch.stack([state["head_biases.0"], state["head_biases.1"]], -1)
    )


@pytest.mark.parametrize("tie", [False, True])
def test_from_pretrained_roundtrip_keeps_tie_and_outputs(tmp_path, tie):
    from bmfm_targets.models.predictive.scbert.modeling_scbert import (
        SCBertForMultiTaskModeling,
    )

    torch.manual_seed(0)
    model = scbert_multitask(tie_decoder_weights=tie)
    model.save_pretrained(tmp_path)
    loaded = SCBertForMultiTaskModeling.from_pretrained(tmp_path)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], value, msg=name)
    if tie:
        genes = loaded.scbert.embeddings.genes_embeddings.weight
        assert field_decoders(loaded)["expressions_wced"].weight is genes


def test_from_pretrained_initializes_missing_decoder_weights(tmp_path):
    """Transformers 5 builds on the meta device; missing decoders must be initialized."""
    from safetensors.torch import load_file, save_file

    from bmfm_targets.models.predictive.scbert.modeling_scbert import (
        SCBertForMultiTaskModeling,
    )

    scbert_multitask().save_pretrained(tmp_path)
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


# ── SwiGLU head, embedding extraction, non-contiguous metric inputs ─────────


def test_swiglu_head_transform():
    swiglu = SCPredictionHeadTransform(make_config(prediction_head_type="swiglu"))
    standard = SCPredictionHeadTransform(make_config())
    assert {"w_gate", "w_val", "w_out"} <= set(dict(swiglu.named_children()))
    assert hasattr(standard, "dense")
    assert not hasattr(standard, "w_gate")
    assert swiglu(torch.randn(B, L, D)).shape == (B, L, D)


def test_embeddings_from_a_bare_last_hidden_state_tensor():
    """LlamaForMaskedLM returns hidden_states as one tensor; [-1] on it is a sample."""
    h = torch.randn(3, 5, D)
    outputs = SimpleNamespace(hidden_states=h, embeddings=None)
    mask = torch.ones(3, 5)
    torch.testing.assert_close(
        get_embeddings_from_outputs(outputs, mask, "first_token"), h[:, 0]
    )
    torch.testing.assert_close(get_embeddings_from_outputs(outputs, mask, 2), h[:, 2])
    assert get_embeddings_from_outputs(outputs, mask, [0, "mean_pooling"]).shape == (
        3,
        2 * D,
    )


def test_metric_inputs_accept_non_contiguous_logits():
    logits = torch.randn(10, 20).t()
    assert not logits.is_contiguous()
    predictions, labels = IsZeroBCEObjective().prepare_metric_inputs(
        logits, torch.randint(0, 2, (20, 10)).float()
    )
    assert predictions.shape == labels.shape == (200,)

    objective = TokenValueObjective()
    objective.output_size = 10
    predictions, labels = objective.prepare_metric_inputs(logits, torch.randn(20, 10))
    assert predictions.shape == (20, 10)
    assert labels.shape == (200,)
