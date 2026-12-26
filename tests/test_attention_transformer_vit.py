import math

import pytest
import torch
import torch.nn as nn

from modules.attention import MultiHeadAttention, scaled_dot_product_attention
from modules.transformer import TransformerEncoder, TransformerEncoderBlock
from modules.vit import PatchEmbedding


def test_scaled_dot_product_attention_supports_leading_dims_masks_and_gradients():
    torch.manual_seed(7)
    query = torch.randn(2, 3, 4, 5, requires_grad=True)
    key = torch.randn(2, 3, 6, 5, requires_grad=True)
    value = torch.randn(2, 3, 6, 2, requires_grad=True)
    mask = torch.tensor(
        [[[True, True, False, True, False, True]]], dtype=torch.bool
    ).expand(2, 3, 4, 6)

    output, weights = scaled_dot_product_attention(query, key, value, mask)

    scores = query @ key.transpose(-2, -1) / math.sqrt(5)
    expected_weights = scores.masked_fill(~mask, torch.finfo(scores.dtype).min).softmax(-1)
    assert output.shape == (2, 3, 4, 2)
    assert weights.shape == (2, 3, 4, 6)
    torch.testing.assert_close(weights, expected_weights)
    assert torch.count_nonzero(weights.masked_select(~mask)) == 0
    torch.testing.assert_close(weights.sum(-1), torch.ones(2, 3, 4))

    output.square().sum().backward()
    for tensor in (query, key, value):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_scaled_dot_product_attention_zeroes_output_when_every_key_is_masked():
    query = torch.randn(1, 2, 4)
    key = torch.randn(1, 3, 4)
    value = torch.randn(1, 3, 5)
    mask = torch.tensor([[[False, False, False], [True, False, True]]])

    output, weights = scaled_dot_product_attention(query, key, value, mask)

    assert torch.equal(weights[:, 0], torch.zeros(1, 3))
    assert torch.equal(output[:, 0], torch.zeros(1, 5))
    assert torch.isfinite(weights).all()
    assert weights[:, 1].sum().item() == pytest.approx(1.0)


def test_multihead_attention_projection_layout_and_cross_attention():
    torch.manual_seed(11)
    attention = MultiHeadAttention(d_model=8, num_heads=2)
    query = torch.randn(2, 3, 8)
    key = torch.randn(2, 5, 8)
    value = torch.randn(2, 5, 8)
    mask = torch.tensor([[True, True, False, True, False], [True] * 5]).unsqueeze(1)

    output = attention(query, key, value, mask)

    assert output.shape == (2, 3, 8)
    assert attention.d_model == 8
    assert attention.num_heads == 2
    assert attention.d_k == 4
    assert set(dict(attention.named_children())) == {"w_q", "w_k", "w_v", "w_o"}
    assert sum(parameter.numel() for parameter in attention.parameters()) == 4 * 8**2 + 4 * 8
    assert all(projection.bias is not None for projection in (attention.w_q, attention.w_k, attention.w_v, attention.w_o))
    output.sum().backward()
    assert all(parameter.grad is not None for parameter in attention.parameters())


def test_single_head_attention_matches_its_projected_scaled_attention():
    torch.manual_seed(13)
    attention = MultiHeadAttention(d_model=4, num_heads=1)
    query, key, value = (torch.randn(2, length, 4) for length in (3, 5, 5))
    mask = torch.tensor([[True, True, False, True, False], [True, False, True, True, True]]).unsqueeze(1)
    q, k, v = attention.w_q(query), attention.w_k(key), attention.w_v(value)
    attended, _ = scaled_dot_product_attention(
        q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), mask.unsqueeze(1)
    )

    torch.testing.assert_close(
        attention(query, key, value, mask), attention.w_o(attended.squeeze(1))
    )


def test_multihead_attention_ignores_masked_padding_keys():
    torch.manual_seed(17)
    attention = MultiHeadAttention(d_model=8, num_heads=2).eval()
    tokens = torch.randn(1, 3, 8)
    extra_padding = torch.randn(1, 2, 8)
    short_result = attention(tokens, tokens, tokens, torch.ones(1, 1, 3, dtype=torch.bool))
    padded = torch.cat((tokens, extra_padding), dim=1)
    padded_result = attention(
        padded, padded, padded, torch.tensor([[[True, True, True, False, False]]])
    )

    torch.testing.assert_close(short_result, padded_result[:, :3])


def test_multihead_attention_rejects_nondivisible_model_width():
    with pytest.raises(ValueError):
        MultiHeadAttention(d_model=7, num_heads=2)


def test_encoder_block_uses_prenorm_residual_and_expected_ffn():
    torch.manual_seed(19)
    block = TransformerEncoderBlock(d_model=4, num_heads=2, d_ff=7, dropout=0.0).eval()
    x = torch.randn(2, 3, 4, requires_grad=True)
    mask = torch.tensor([[[True, True, False]]]).expand(2, 3, 3)

    actual = block(x, mask)
    normed = block.norm1(x)
    expected = x + block.dropout1(block.self_attn(normed, normed, normed, mask=mask))
    normed = block.norm2(expected)
    ffn = block.linear1(normed)
    ffn = block.gelu(ffn)
    ffn = block.dropout2(ffn)
    ffn = block.linear2(ffn)
    expected = expected + block.dropout3(ffn)

    torch.testing.assert_close(actual, expected)
    assert actual.shape == x.shape
    assert isinstance(block.norm1, nn.LayerNorm)
    assert isinstance(block.norm2, nn.LayerNorm)
    assert isinstance(block.gelu, nn.GELU)
    assert [module.p for module in (block.dropout1, block.dropout2, block.dropout3)] == [0.0] * 3

    actual.square().sum().backward()
    assert x.grad is not None
    assert all(parameter.grad is not None for parameter in block.parameters())


def test_encoder_block_is_identity_when_sublayer_projections_are_zero():
    block = TransformerEncoderBlock(d_model=4, num_heads=2, d_ff=6, dropout=0.0).eval()
    with torch.no_grad():
        for module in (block.self_attn, block.linear1, block.linear2):
            for parameter in module.parameters():
                parameter.zero_()
    x = torch.randn(2, 3, 4)

    torch.testing.assert_close(block(x), x)


def test_transformer_encoder_builds_layers_expands_mask_and_ignores_padding_keys():
    torch.manual_seed(23)
    encoder = TransformerEncoder(
        vocab_size=20, d_model=8, num_heads=2, d_ff=12, num_layers=2,
        max_len=6, dropout=0.0, pad_idx=0,
    ).eval()
    input_ids = torch.tensor([[1, 2, 3, 0, 0], [4, 5, 0, 0, 0]])
    mask_2d = input_ids.ne(0)
    mask_3d = mask_2d.unsqueeze(1)

    output_2d = encoder(input_ids, mask_2d)
    output_3d = encoder(input_ids, mask_3d)
    assert output_2d.shape == (2, 5, 8)
    assert len(encoder.layers) == 2
    torch.testing.assert_close(output_2d, output_3d)

    changed_padding = input_ids.clone()
    changed_padding[~mask_2d] = 19
    changed_output = encoder(changed_padding, mask_2d)
    torch.testing.assert_close(output_2d[mask_2d], changed_output[mask_2d])


def test_encoder_mask_changes_outputs_and_all_components_receive_gradients():
    torch.manual_seed(29)
    encoder = TransformerEncoder(
        vocab_size=12, d_model=8, num_heads=2, d_ff=10, num_layers=1,
        max_len=4, dropout=0.0,
    ).eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    full_mask = torch.ones_like(ids, dtype=torch.bool)
    partial_mask = torch.tensor([[True, True, False, False]])
    full = encoder(ids, full_mask)
    partial = encoder(ids, partial_mask)
    assert not torch.allclose(full, partial)

    full.sum().backward()
    assert all(parameter.grad is not None for parameter in encoder.parameters())


def test_patch_embedding_projects_nonoverlapping_patches_to_sequence():
    torch.manual_seed(31)
    embedding = PatchEmbedding(in_channels=3, patch_size=2, d_model=5)
    images = torch.randn(2, 3, 4, 6, requires_grad=True)

    actual = embedding(images)

    expected = embedding.proj(images).flatten(2).transpose(1, 2)
    torch.testing.assert_close(actual, expected)
    assert actual.shape == (2, 6, 5)
    assert embedding.in_channels == 3
    assert embedding.patch_size == 2
    assert embedding.d_model == 5
    actual.sum().backward()
    assert images.grad is not None
    assert all(parameter.grad is not None for parameter in embedding.parameters())


@pytest.mark.parametrize("height,width,remainder", [(5, 6, "height=5"), (4, 7, "width=7")])
def test_patch_embedding_reports_nondivisible_image_dimensions(height, width, remainder):
    embedding = PatchEmbedding(in_channels=3, patch_size=2, d_model=4)
    with pytest.raises(ValueError) as error:
        embedding(torch.randn(1, 3, height, width))
    assert remainder in str(error.value)
    assert "remainder" in str(error.value)
