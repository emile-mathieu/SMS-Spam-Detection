import torch
from models.transformer.transformer_encoder import TransformerEncoder

def test_transformer_encoder():
    encoder = TransformerEncoder(d_model=128, heads=8, kv_heads=4, num_layers=2)
    
    x = torch.rand(2, 4, 128) 
    attn_mask = torch.ones(2, 4)   
    
    output = encoder(x, attn_mask)
    
    assert output.shape == (2, 4, 128) 
    
    assert output.dtype == torch.float32
    
    assert torch.isfinite(output).all() 