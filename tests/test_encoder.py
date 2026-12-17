import torch

from models.transformer.encoder import EncoderBlock

def test_encoder_block():
    encoder_block = EncoderBlock(128, 8, 4)
    
    x = torch.rand(2, 4, 128)  # Batch size of 2, sequence length of 4
    attn_mask = torch.ones(2, 4)   # Simple attention mask
    
    output = encoder_block(x, attn_mask)
    
    assert output.shape == (2, 4, 128), "Output shape is incorrect"
    
    assert output.dtype == torch.float32, "Output dtype is incorrect"
    
    assert torch.isfinite(output).all(), "Output contains non-finite values"
