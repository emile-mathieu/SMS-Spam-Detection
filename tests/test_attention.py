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