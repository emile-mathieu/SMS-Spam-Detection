import torch 
import torch.nn as nn

from .encoder import EncoderBlock
from .normalization import RMSNorm

class TransformerEncoder(nn.Module):
    def __init__(self, d_model: int, heads: int, kv_heads: int, num_layers: int):
        super().__init__()
        
        self.layers = nn.ModuleList([
            EncoderBlock(d_model, heads, kv_heads) for _ in range(num_layers)
        ])
        self.final_normalization = RMSNorm(d_model)

    def forward(self, x, attn_mask=None):
        for layer in self.layers:
            x = layer(x, attn_mask)
        
        normalized_output = self.final_normalization(x)
        
        return normalized_output

