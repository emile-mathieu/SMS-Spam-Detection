import torch
from models.transformer.normalization import RMSNorm
from torch.nn import RMSNorm

def test_RMSNorm():
    rmsnorm = RMSNorm(128, eps=1e-5)
    torch_rmsnorm = RMSNorm(128, eps=1e-5)
    x = torch.rand(2, 4, 128)
    
    output = rmsnorm(x)
    torch_output = torch_rmsnorm(x)

    assert output.shape == (2, 4, 128)
    
    assert output.dtype == torch.float32
    
    assert torch.isfinite(output).all()
    
    assert torch.allclose(output, torch_output), "RMSNorm outputs do not match"