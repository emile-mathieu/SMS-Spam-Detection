import torch

from models.transformer.rope import RoPE

def test_rope():
    rope = RoPE(32, 100)
    """
    - B = 2: Batch size
    - H = 4: Number of attention heads
    - L = 20: Sequence length (20 tokens)
    - D = 32: Head dimension (128 / 4 heads)
    So sequence length is 20 and head dimension is 32.
    """
    x = torch.rand(2, 4, 20, 32)
    
    output = rope(x)
    
    assert output.shape == (2, 4, 20, 32)
        
    assert output.dtype == torch.float32
        
    assert torch.isfinite(output).all()
