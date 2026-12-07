import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        # Initialize gamma to ones so RMSNorm initially normalizes
        # the input without introducing additional scaling.
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.eps = eps
    
    def forward(self, x):
        squares = torch.square(x)
        means = torch.mean(squares, -1, keepdim=True)
        
        # Need to use torch.sqrt because math.sqrt expects a scalar input
        # Also does not support autograd, so it won't work with tensors that require gradients.
        rms = torch.sqrt(means + self.eps)

        # Gamma has shape (d_model,) and is shared across all tokens and batches.
        # Broadcasting implicitly expands gamma to match (B, L, d_model)
        # without duplicating parameters or modifying its original shape.
        normalized = self.gamma * (x / rms)
        
        return normalized





