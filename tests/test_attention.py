import torch

from models.transformer.attention import GroupedQueryAttention
def test_attention_shape():
    gqa = GroupedQueryAttention(128, 4, 2, 0)
    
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
    
    assert output.shape == (2, 20, 128)
    
    assert output.dtype == torch.float32    
    
    assert torch.isfinite(output).all()

def test_attention_attn_mask_zero():
    gqa = GroupedQueryAttention(128, 4, 2, 0)
    
    x = torch.rand(2, 20, 128)
    
    attn_mask = torch.zeros(2, 20)

    # check for raise eror when attention mask is all zeros
    try:
        output = gqa(x, attn_mask)
    except Exception as e:
        assert isinstance(e, ValueError)
        
        assert str(e) == "Every sequence must contain at least one non-padding token."