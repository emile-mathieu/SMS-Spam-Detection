import torch 
import torch.nn as nn
import torch.nn.functional as F

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, multiple_of: int = 64):
        super().__init__()
        
        # Going to calculate d_ff:
        
        # Start with standard 4x size
        ffn_size = d_model * 4
        
        # Apply 2/3 SwiGLU adjustment 
        swiglu_adjustment = int(2 * (ffn_size / 3))
        
        # Round of up nearest multiple 
        d_ff = multiple_of * ((swiglu_adjustment + multiple_of - 1) // multiple_of)

        # How much information should pass through
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        
        # Holds actual transformed features
        self.w_up = nn.Linear(d_model, d_ff, bias=False)

        # Shrink back down
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        x_gate = F.silu(self.w_gate(x))
        x_up = self.w_up(x)
        x_down = self.w_down(x_gate * x_up)

        return x_down


