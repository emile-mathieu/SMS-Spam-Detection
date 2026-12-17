import torch
from models.transformer.feedforward import SwiGLU

def test_swiglu():
    swiglu = SwiGLU(128)
    x = torch.rand(2, 4, 128)
    output = swiglu(x)
    assert output.shape == (2, 4, 128)
    
    assert output.dtype == torch.float32    
    
    assert torch.isfinite(output).all()


