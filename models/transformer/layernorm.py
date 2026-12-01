import torch
import torch.nn as nn

class LayerNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        # We initialize gamma to ones and beta to zeros because we want
        # LayerNorm to start by normalizing the input without introducing 
        # any additional scaling or shifting.
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
        self.eps = eps
    
    def forward(self, x):
        means = torch.mean(x, -1, keepdim=True)
        variances = torch.var(x, -1, correction=0, keepdim=True)
        
        # Need to use torch.sqrt because math.sqrt expects a scalar input
        # Also does not support autograd, so it won't work with tensors that require gradients.
        normalized_inputs = (x - means) / torch.sqrt(variances + self.eps)

        # Gamma and beta have shape (d_model,) and are shared across all tokens and batches.
        # Broadcasting implicitly expands them to match (B, L, d_model)
        # without duplicating parameters or modifying their original shapes.
        scale_shift = self.gamma * normalized_inputs + self.beta
        
        return scale_shift





