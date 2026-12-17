import torch
import pytest

from models.transformer.attention import GroupedQueryAttention
def test_attention_shape():
    gqa = GroupedQueryAttention(128, 4, 2, 0)
    gqa.eval()  
    x = torch.rand(2, 20, 128)
    
    attn_mask = torch.ones(2, 20)
    
    output = gqa(x, attn_mask)
    
    assert output.shape == (2, 20, 128)
    assert output.dtype == torch.float32    
    assert torch.isfinite(output).all()

def test_attention_masking():
    gqa = GroupedQueryAttention(128, 4, 2, 0)
    
    x = torch.rand(2, 20, 128)
    
    attn_mask = torch.ones(2, 20)
    attn_mask[0, 10:] = 0
    
    output = gqa(x, attn_mask)

    # What we want to test here is that the output for the masked positions is not influenced by the input at those positions.
    x_changed = x.clone()
    x_changed[0, 10:] = torch.rand_like(x_changed[0, 10:]) * 100
    
    assert output.shape == (2, 20, 128)
    
    assert output.dtype == torch.float32    
    
    torch.testing.assert_close(output[0, :10], gqa(x_changed, attn_mask)[0, :10])

def test_attention_attn_mask_zero():
    gqa = GroupedQueryAttention(128, 4, 2, 0)
    
    x = torch.rand(2, 20, 128)
    
    attn_mask = torch.zeros(2, 20)

    # check for raise eror when attention mask is all zeros
    with pytest.raises(ValueError, match="Every sequence must contain at least one non-padding token."):
        gqa(x, attn_mask)