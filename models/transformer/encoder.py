import torch 
import torch.nn as nn

from .attention import GroupedQueryAttention
from .normalization import RMSNorm
from .feedforward import SwiGLU

class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, heads: int, kv_heads: int):
        super().__init__()
        
        # Why 2 norm inits?
        # Each normalization layer needs its own learnable parameters.
        # Cant be using the same since their values differ
        self.normalization_one = RMSNorm(d_model)
        self.normalization_two = RMSNorm(d_model)
        self.attention = GroupedQueryAttention(d_model, heads, kv_heads, 0.1)
        self.feedforward = SwiGLU(d_model)
    
    def forward(self, x, attn_mask=None):
        normalized_one = self.normalization_one(x)
        attention = self.attention(normalized_one, attn_mask)
        
        residual_connection_one = attention + x

        normalized_two = self.normalization_two(residual_connection_one)

        feedforward = self.feedforward(normalized_two)

        residual_two = feedforward + residual_connection_one
        
        return residual_two
